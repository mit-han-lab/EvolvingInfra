"""The full top-k of the ratio-1/2 index layers outside the candidate scheme:
DeepGEMM on SM100, torch elsewhere."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from decoupled_engine.kernels.ops.attention.deep_select import (
    is_deep_select_supported,
    topk_page_transform,
)
from decoupled_engine.kernels.ops.attention.dsv4.index_logits import (
    deep_gemm_fp4_paged_mqa_logits,
)
from decoupled_engine.srt.layers.attention.dsv4.indexer import topk_transform_paged_from_metadata

from .scoring import (
    decode_scores,
    dense_prefill_topk,
    get_deep_gemm_decode_data,
    get_deep_gemm_prefill_data,
    prefill_requests,
    select_decode,
    write_prefill,
)
from .types import (
    DecodeInputs,
    PrefillInputs,
)

if TYPE_CHECKING:
    from decoupled_engine.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool


class FullTopKIndexer:
    def __init__(
        self,
        *,
        token_to_kv_pool: DeepSeekV4TokenToKVPool,
        req_to_token: torch.Tensor,
        use_deep_gemm_prefill: bool,
        use_deep_gemm_decode: bool,
    ):
        self.token_to_kv_pool = token_to_kv_pool
        self.req_to_token = req_to_token
        self.use_deep_gemm_prefill = use_deep_gemm_prefill
        self.use_deep_gemm_decode = use_deep_gemm_decode
        self.use_deep_select_decode = (
            not use_deep_gemm_decode and is_deep_select_supported()
        )

    def topk_prefill(self, inputs: PrefillInputs) -> None:
        if self.use_deep_gemm_prefill:
            self._deep_gemm_prefill(inputs)
        else:
            self._torch_prefill(inputs)

    def topk_decode(self, inputs: DecodeInputs) -> None:
        if self.use_deep_gemm_decode:
            self._deep_gemm_decode(inputs)
        else:
            self._torch_decode(inputs)

    def _deep_gemm_prefill(self, inputs: PrefillInputs) -> None:
        inputs.reset_outputs()
        data = get_deep_gemm_prefill_data(inputs)
        if data is None:
            return
        kv = self.token_to_kv_pool.get_low_ratio_index_k_fp4(
            inputs.layer_id, data.k_slots
        )
        dense_prefill_topk(data, kv, out=inputs.out_raw_indices[: data.num_rows])
        data.write_page_indices(inputs)

    def _torch_prefill(self, inputs: PrefillInputs) -> None:
        requests = prefill_requests(
            inputs=inputs,
            token_to_kv_pool=self.token_to_kv_pool,
        )
        for request, chunks in requests:
            for chunk in chunks:
                idx = chunk.scores.topk(request.k, dim=-1, sorted=False).indices
                write_prefill(inputs, request, chunk, idx)

    def _deep_gemm_decode(self, inputs: DecodeInputs) -> None:
        data = get_deep_gemm_decode_data(inputs, self.token_to_kv_pool)
        metadata = inputs.paged_metadata
        if metadata.ragged_2d_plan is not None:
            from decoupled_engine.kernels.ops.attention.dsv4.ragged_2d_indexer import (
                scatter_index_q_to_2d,
            )
            from decoupled_engine.srt.layers.attention.dsv4.indexer import (
                topk_transform_paged_bf16,
                topk_transform_paged_v2,
            )

            plan = metadata.ragged_2d_plan
            q_fp4_2d, q_sf_2d, weights_2d = scatter_index_q_to_2d(
                q_fp4=data.q_fp4,
                q_sf=data.q_sf,
                weights=data.weights,
                req_to_compact=plan.req_to_compact,
                slots=plan.slots,
                stride=plan.stride,
            )
            logits_2d = deep_gemm_fp4_paged_mqa_logits(
                (q_fp4_2d, q_sf_2d),
                data.k_cache,
                weights_2d,
                plan.lens_2d_mqa,
                plan.page_table_req,
                metadata.deep_gemm_metadata,
                metadata.max_compressed_seq_len,
            )
            lens_2d_flat = plan.lens_2d_mask.reshape(-1)
            out_idx_2d = inputs.out_page_indices.new_empty(
                (plan.slots * plan.stride, inputs.out_page_indices.shape[1])
            )
            if logits_2d.dtype == torch.bfloat16:
                topk_transform_paged_bf16(
                    logits_2d,
                    lens_2d_flat,
                    plan.page_table_flat,
                    out_idx_2d,
                    metadata.compressed_page_size,
                )
            else:
                topk_transform_paged_v2(
                    logits_2d,
                    lens_2d_flat,
                    plan.page_table_flat,
                    out_idx_2d,
                    metadata.compressed_page_size,
                    metadata.topk_metadata,
                )
            if inputs.out_page_indices.is_contiguous():
                torch.index_select(
                    out_idx_2d, 0, plan.compact_to_2d, out=inputs.out_page_indices
                )
            else:
                inputs.out_page_indices.copy_(
                    out_idx_2d.index_select(0, plan.compact_to_2d)
                )
            return
        if isinstance(metadata.deep_gemm_metadata, list):
            topk_plans = metadata.topk_metadata_chunks
            assert not metadata.use_topk_v2 or topk_plans is not None
            for chunk_idx, (rows, plan) in enumerate(metadata.row_chunks()):
                q, lens, table = data.paged_logits_args(metadata, rows)
                logits = deep_gemm_fp4_paged_mqa_logits(
                    q,
                    data.k_cache,
                    data.weights[rows],
                    lens,
                    table,
                    plan,
                    metadata.max_compressed_seq_len,
                    indices=(
                        metadata.query_indices[rows]
                        if metadata.query_indices is not None
                        else None
                    ),
                )
                # TODO(dark): add bf16 topk
                topk_transform_paged_from_metadata(
                    logits,
                    metadata,
                    inputs.out_page_indices,
                    rows=rows,
                    topk_metadata=(
                        topk_plans[chunk_idx] if topk_plans is not None else None
                    ),
                )
            return
        q, lens, table = data.paged_logits_args(metadata)
        logits = deep_gemm_fp4_paged_mqa_logits(
            q,
            data.k_cache,
            data.weights,
            lens,
            table,
            metadata.deep_gemm_metadata,
            metadata.max_compressed_seq_len,
            indices=metadata.query_indices,
        )
        # TODO(dark): add bf16 topk
        topk_transform_paged_from_metadata(
            logits, metadata, inputs.out_page_indices, None
        )

    def _torch_decode(self, inputs: DecodeInputs) -> None:
        d = decode_scores(
            inputs=inputs,
            token_to_kv_pool=self.token_to_kv_pool,
            req_to_token=self.req_to_token,
            compute_topk_plan=not self.use_deep_select_decode,
        )
        if d is None:
            return
        if self.use_deep_select_decode:
            metadata = inputs.paged_metadata
            topk_page_transform(
                d.scores,
                inputs.indexer.index_topk,
                page_table=metadata.page_table[: d.bs],
                page_size=metadata.compressed_page_size,
                end=d.lens.to(torch.int32),
                sorted_index=False,
                output_idx=inputs.out_page_indices[: d.bs],
            )
            return
        select_decode(inputs, d, inputs.indexer.index_topk)
