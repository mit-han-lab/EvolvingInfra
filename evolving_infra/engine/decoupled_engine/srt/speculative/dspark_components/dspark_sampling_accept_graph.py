"""CUDA graphs of the temperature-sampling verify accept of static DSpark decode steps
(SGLANG_OPT_DSV41_SAMPLING_ACCEPT_GRAPH).

The static verify graph folds only the greedy accept (DsparkVerifyEpilogue). On an
all-sampled step the rest ran eagerly after the replay: the draft and target softmax,
the rejection kernel, the bonus gather, the accept-site TP broadcast, the engram
history commit, the future relay and the target-hidden KV commit. This module captures
that region once per verify-graph batch size and replays it right after the verify
graph.

The region reads the verify graph's static inputs and outputs (``static_io``) and the
draft sampler's static buffers, which hold this step's values after both replays, so a
replay stages nothing. Its accept outputs land in the epilogue's static accept buffers,
like the greedy fold. Per key the first step runs eagerly (it compiles kernels and warms
allocations), the second captures, later steps replay. The uniform draws come from
torch's default generator, whose graph-safe offsets make a replay draw what the eager
accept draws at the same generator state; with block-wise rejection they come from the
worker's one RejectionNoise, whose device step counter a replay advances like an eager
call. The DSPARK_ACCEPT_SAMPLE broadcast stays in
the region (pynccl inside the graph), so TP ranks agree as in the eager path. With the
deferred context-KV commit, the verify graph already joined this step's projection, so
the region stages the stores from it.

The caller routes only all-sampled steps without top-k / top-p, logit adjustments,
grammar or a simulated sampled bonus; everything else keeps the eager accept.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Hashable
from functools import partial
from typing import Optional

import msgspec
import torch

from decoupled_engine.kernels.ops.speculative.dspark.blockwise_rejection import RejectionNoise
from decoupled_engine.srt.distributed.parallel_state import graph_capture
from decoupled_engine.srt.environ import envs
from decoupled_engine.srt.speculative.dspark_components.dspark_draft import DraftBlockResult
from decoupled_engine.srt.speculative.dspark_components.dspark_verify import (
    BLOCKWISE_TOP_K_MAX,
    AcceptOuts,
    DsparkVerifyEpilogue,
    StaticVerifyIO,
    accept_draft_tokens,
    build_accept_outs,
)
from decoupled_engine.srt.speculative.spec_tp_sync import SpecTpSync, SpecTpSyncSite

logger = logging.getLogger(__name__)


class GraphSamplingInfo(msgspec.Struct, frozen=True):
    """The SamplingBatchInfo fields the sampling accept reads, for an all-sampled
    batch (with optional blockwise top-k truncation)."""

    temperatures: torch.Tensor
    top_ks: Optional[torch.Tensor] = None
    is_all_greedy: bool = False
    is_any_greedy: bool = False
    need_top_k_sampling: bool = False
    need_top_p_sampling: bool = False


class GraphDraftInput(msgspec.Struct, frozen=True):
    """Static top-k bounds read by blockwise_rejection_applies / top_k_thresholds."""

    max_top_k: int = 0
    uniform_top_k_value: Optional[int] = None


def sampling_accept_commit_lens(
    io: StaticVerifyIO,
    *,
    verify_lens: torch.Tensor,
    gate: torch.Tensor,
    gated: bool,
    draft_sampler,
    epilogue: DsparkVerifyEpilogue,
    tp_sync: SpecTpSync,
    fused_argmax: bool,
    block_verification: bool,
    rejection_noise: Optional[RejectionNoise],
    top_ks: Optional[torch.Tensor] = None,
    graph_draft_input: Optional[GraphDraftInput] = None,
    use_cutoff_verify_lens: bool = False,
) -> Optional[torch.Tensor]:
    """The eager sampling accept and finalize into the epilogue's static buffers;
    returns the gated commit lengths when ``gated``."""
    bs, stride = io.candidates.shape
    params = draft_sampler.params
    draft_tokens = io.candidates[:, 1:]
    draft_block = DraftBlockResult(
        draft_tokens=draft_tokens,
        corrected_logits=(
            None if draft_sampler.greedy_draft else draft_sampler.step_logits[:bs]
        ),
        greedy_mask=params.greedy_mask[:bs],
        temperatures=params.temperatures[:bs],
        greedy_draft=draft_sampler.greedy_draft,
        corrected_lse=(
            None
            if draft_sampler.greedy_draft or draft_sampler.step_lse is None
            else draft_sampler.step_lse[:bs]
        ),
        draft_vocab_orig_to_sub=getattr(
            draft_sampler.markov_head, "vocab_subset_orig_to_sub", None
        ),
        draft_vocab_sub_to_orig=getattr(
            draft_sampler.markov_head, "vocab_subset_sub_to_orig", None
        ),
    )
    is_compact = io.compact_extend_start_loc is not None
    correct_len, bonus, cap_trim_lens = accept_draft_tokens(
        candidates=io.candidates,
        target_logits=io.logits,
        draft_block=draft_block,
        # params.temperatures is the batch's, clamped at 1e-5 (resolve_draft_params).
        sampling_info=GraphSamplingInfo(
            temperatures=params.temperatures[:bs],
            top_ks=top_ks,
            need_top_k_sampling=top_ks is not None,
        ),
        draft_input=graph_draft_input,
        gamma=stride - 1,
        verify_num_draft_tokens=stride,
        cutoff_verify_lens=(
            verify_lens
            if is_compact
            else (verify_lens.clamp(min=1) if use_cutoff_verify_lens else None)
        ),
        fused_argmax=fused_argmax,
        block_verification=block_verification,
        rejection_noise=rejection_noise,
        compact_extend_start_loc=io.compact_extend_start_loc,
        compact_row_to_req=io.compact_row_to_req,
        compact_row_within=io.compact_row_within,
    )
    commit_lens = build_accept_outs(
        correct_len=correct_len,
        bonus=bonus,
        cap_trim_lens=cap_trim_lens,
        prefix_lens=io.seq_lens[:bs],
        draft_tokens=draft_tokens.contiguous(),
        gamma=stride - 1,
        verify_num_draft_tokens=stride,
        tp_sync=tp_sync,
        sync_site=SpecTpSyncSite.DSPARK_ACCEPT_SAMPLE,
        simulated_correct_len=epilogue.simulated_correct_len,
        target_logits=io.logits,
        out=epilogue.read_accept(bs),
        block_accept_lens_out=epilogue.read_block_accept_lens(bs),
    ).commit_lens
    if not gated:
        return None
    return torch.minimum(commit_lens, verify_lens.to(torch.int32)) * gate


class DsparkSamplingAcceptGraph:
    """Per-batch-size CUDA graphs of the sampling accept region of static verify."""

    # One key per verify-graph batch size is expected (44 buckets up to bs=128,
    # ~60 up to bs=256, plus uniform/ragged variants under rp_topt); more means
    # addresses move, and the further keys run eagerly. Keep the cap well above
    # typical verify-graph bucket counts so high-concurrency decode ranks do not
    # silently fall back to eager Python sampling.
    # Sized to cover high-batch decode concurrency (up to bs=384/rank on 7P:5D/8P:4D)
    # without falling back to eager sampling-accept on new raw batch sizes.
    MAX_GRAPHS = 384

    def __init__(
        self,
        *,
        epilogue: DsparkVerifyEpilogue,
        resolve_draft_sampler: Callable[[], Optional[object]],
        tp_sync: SpecTpSync,
        fused_argmax: bool,
        block_verification: bool,
        device,
        rejection_noise: Optional[RejectionNoise] = None,
        support_top_k: bool = False,
        overlap_commit_kv: bool = False,
    ) -> None:
        self._epilogue = epilogue
        self._resolve_draft_sampler = resolve_draft_sampler
        self._tp_sync = tp_sync
        self._fused_argmax = fused_argmax
        self._block_verification = block_verification
        self._device = device
        self._rejection_noise = rejection_noise
        self._support_top_k = bool(support_top_k)
        self._overlap_commit_kv = bool(overlap_commit_kv)
        # The region always commits; padded rows are gated by verify_lens.
        self._gate = torch.ones((1,), dtype=torch.int32, device=device)
        self._top_ks_buf = (
            torch.ones((epilogue.max_bs,), dtype=torch.int32, device=device)
            if self._support_top_k
            else None
        )
        self._staged_top_ks_key: Optional[tuple] = None
        self._draft_cache_loc_buf: Optional[torch.Tensor] = None
        self._ragged_candidates_buf: Optional[torch.Tensor] = None
        self._ragged_seq_lens_buf: Optional[torch.Tensor] = None
        self._ragged_req_pool_indices_buf: Optional[torch.Tensor] = None
        self._ragged_out_cache_loc_buf: Optional[torch.Tensor] = None
        self._ragged_positions_buf: Optional[torch.Tensor] = None
        self._compact_out_cache_loc_buf: Optional[torch.Tensor] = None
        self._compact_positions_buf: Optional[torch.Tensor] = None
        self._capture_stream: Optional[torch.cuda.Stream] = None
        self._proj_stream: Optional[torch.cuda.Stream] = None
        self._proj_event: Optional[torch.cuda.Event] = None
        self._graphs: dict[Hashable, torch.cuda.CUDAGraph] = {}
        self._warmed_up: set[Hashable] = set()
        self._pool = None
        self.disabled = False
        self._cap_warned = False
        self.num_replays = 0
        # Set by run(): whether this step's region committed the engram history.
        self.committed_engram = False

    def _select_static_io(
        self,
        *,
        bs: int,
        target_logits: torch.Tensor,
        target_hidden: Optional[torch.Tensor],
        replayed_graph_bs: Optional[int],
    ) -> Optional[tuple[int, StaticVerifyIO]]:
        epilogue = self._epilogue
        candidates = []
        smallest = min((b for b in epilogue.static_io if b >= bs), default=None)
        if smallest is not None:
            candidates.append(smallest)
        if (
            replayed_graph_bs is not None
            and replayed_graph_bs in epilogue.static_io
            and replayed_graph_bs >= bs
            and replayed_graph_bs not in candidates
        ):
            candidates.append(replayed_graph_bs)
        for graph_bs in candidates:
            if replayed_graph_bs is not None and graph_bs > replayed_graph_bs:
                continue
            io = epilogue.static_io[graph_bs]
            if target_logits.data_ptr() != io.logits.data_ptr():
                continue
            if target_hidden is not None and (
                io.hidden is None or target_hidden.data_ptr() != io.hidden.data_ptr()
            ):
                continue
            return graph_bs, io
        return None

    def _stage_top_ks(
        self,
        *,
        bs: int,
        graph_bs: int,
        top_ks: torch.Tensor,
        uniform_top_k: Optional[int],
        pad_val: int,
    ) -> torch.Tensor:
        buf = self._top_ks_buf
        if uniform_top_k is not None:
            key = ("uniform", graph_bs, int(uniform_top_k))
            if self._staged_top_ks_key != key:
                buf[:graph_bs].fill_(int(uniform_top_k))
                self._staged_top_ks_key = key
        else:
            buf[:bs].copy_(top_ks.reshape(-1)[:bs].to(buf.dtype))
            if bs < graph_bs:
                buf[bs:graph_bs].fill_(pad_val)
            self._staged_top_ks_key = None
        return buf[:graph_bs]

    def run(
        self,
        *,
        bs: int,
        target_logits: torch.Tensor,
        target_hidden: Optional[torch.Tensor] = None,
        sampling_info=None,
        draft_input=None,
        replayed_graph_bs: Optional[int] = None,
        draft_cache_loc: Optional[torch.Tensor] = None,
    ) -> Optional[AcceptOuts]:
        """This step's accept through the region, or None when the step must take the
        eager path. Reads only host state every TP rank holds identically."""
        if self.disabled:
            return None
        draft_sampler = self._resolve_draft_sampler()
        if draft_sampler is None or (
            not draft_sampler.greedy_draft and draft_sampler.step_logits is None
        ):
            return None
        epilogue = self._epilogue
        selected = self._select_static_io(
            bs=bs,
            target_logits=target_logits,
            target_hidden=target_hidden,
            replayed_graph_bs=replayed_graph_bs,
        )
        if selected is None:
            return None
        graph_bs, io = selected

        need_top_k = bool(
            sampling_info is not None and sampling_info.need_top_k_sampling
        )
        top_ks_tensor: Optional[torch.Tensor] = None
        graph_draft_input: Optional[GraphDraftInput] = None
        topk_key: Hashable = (False, 0, None)
        if need_top_k:
            if (
                not self._support_top_k
                or self._top_ks_buf is None
                or draft_input is None
                or self._rejection_noise is None
                or self._block_verification
                or int(draft_input.max_top_k) > BLOCKWISE_TOP_K_MAX
            ):
                return None
            max_top_k = int(draft_input.max_top_k)
            uniform_top_k = draft_input.uniform_top_k_value
            pad_val = int(uniform_top_k) if uniform_top_k is not None else max_top_k
            top_ks_tensor = self._stage_top_ks(
                bs=bs,
                graph_bs=graph_bs,
                top_ks=sampling_info.top_ks,
                uniform_top_k=uniform_top_k,
                pad_val=max(pad_val, 1),
            )
            graph_draft_input = GraphDraftInput(
                max_top_k=max_top_k, uniform_top_k_value=uniform_top_k
            )
            fast_bf16_topk = bool(
                envs.SGLANG_OPT_DSV41_FAST_TOPK_THRESHOLDS.get()
                and io.logits.is_cuda
                and io.logits.dtype == torch.bfloat16
                and io.logits.stride(-1) == 1
            )
            topk_key = (
                True,
                0 if fast_bf16_topk else max_top_k,
                None if fast_bf16_topk else uniform_top_k,
            )

        cache_loc_override: Optional[torch.Tensor] = None
        if (
            draft_cache_loc is not None
            and draft_cache_loc.data_ptr() != io.out_cache_loc.data_ptr()
        ):
            if self._draft_cache_loc_buf is None:
                self._draft_cache_loc_buf = torch.zeros(
                    (epilogue.max_bs * epilogue.stride,),
                    dtype=torch.int64,
                    device=self._device,
                )
            n_real = bs * epilogue.stride
            self._draft_cache_loc_buf[:n_real].copy_(
                draft_cache_loc.reshape(-1)[:n_real].to(torch.int64)
            )
            cache_loc_override = self._draft_cache_loc_buf[
                : graph_bs * epilogue.stride
            ]

        overlap_stream = None
        overlap_event = None
        if (
            self._overlap_commit_kv
            and epilogue.deferred_commit is None
            and torch.device(self._device).type == "cuda"
        ):
            if self._proj_stream is None:
                self._proj_stream = torch.cuda.Stream(device=self._device)
                self._proj_event = torch.cuda.Event()
            overlap_stream = self._proj_stream
            overlap_event = self._proj_event

        key = (
            graph_bs,
            io.logits.data_ptr(),
            0 if io.hidden is None else io.hidden.data_ptr(),
            draft_sampler.params.temperatures.data_ptr(),
            0
            if draft_sampler.step_logits is None
            else draft_sampler.step_logits.data_ptr(),
            0
            if draft_sampler.step_lse is None
            else draft_sampler.step_lse.data_ptr(),
            topk_key,
            0 if cache_loc_override is None else cache_loc_override.data_ptr(),
            overlap_stream is not None,
        )
        region = partial(
            epilogue.run_static,
            io,
            accept=partial(
                sampling_accept_commit_lens,
                draft_sampler=draft_sampler,
                epilogue=epilogue,
                tp_sync=self._tp_sync,
                fused_argmax=self._fused_argmax,
                block_verification=self._block_verification,
                rejection_noise=self._rejection_noise,
                top_ks=top_ks_tensor,
                graph_draft_input=graph_draft_input,
            ),
            gate=self._gate,
            kv_projected=epilogue.deferred_commit is not None,
            overlap_proj_stream=overlap_stream,
            overlap_proj_event=overlap_event,
            cache_loc_override=cache_loc_override,
        )
        self.committed_engram = epilogue.engram_history() is not None
        self._run(key, region)
        return epilogue.read_accept(bs)

    def run_ragged(
        self,
        *,
        bs: int,
        verify_ids_2d: torch.Tensor,
        prefix_lens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        positions_2d: torch.Tensor,
        cache_loc: torch.Tensor,
        verify_lens: torch.Tensor,
        target_logits_buf: Optional[torch.Tensor],
        target_hidden_buf: Optional[torch.Tensor],
        sampling_info=None,
        draft_input=None,
        capture_bs: Optional[list[int]] = None,
    ) -> Optional[AcceptOuts]:
        """CUDA-graphed sampling-accept region for zero-lag rp_topt compact verify.
        Stages tiny per-step metadata into persistent fixed-address buffers and
        reads target logits/hidden directly from persistent strided or graph buffers."""
        if (
            self.disabled
            or target_logits_buf is None
            or target_hidden_buf is None
            or bs <= 0
        ):
            return None
        draft_sampler = self._resolve_draft_sampler()
        if draft_sampler is None or (
            not draft_sampler.greedy_draft and draft_sampler.step_logits is None
        ):
            return None
        epilogue = self._epilogue
        if bs > epilogue.max_bs:
            return None
        if capture_bs:
            graph_bs = min((b for b in capture_bs if b >= bs), default=None)
            if graph_bs is None or graph_bs > epilogue.max_bs:
                return None
        else:
            graph_bs = bs
        stride = epilogue.stride
        need_rows = graph_bs * stride
        if (
            target_logits_buf.shape[0] < need_rows
            or target_hidden_buf.shape[0] < need_rows
        ):
            max_fit_bs = (
                min(int(target_logits_buf.shape[0]), int(target_hidden_buf.shape[0]))
                // stride
            )
            if (
                envs.SGLANG_OPT_DSV41_RP_TOPT_FINE_BUCKETS.get()
                and max_fit_bs >= bs
            ):
                graph_bs = min(graph_bs, max_fit_bs)
                need_rows = graph_bs * stride
            elif (
                graph_bs > bs
                and target_logits_buf.shape[0] >= bs * stride
                and target_hidden_buf.shape[0] >= bs * stride
            ):
                graph_bs = bs
                need_rows = bs * stride
            else:
                return None

        need_top_k = bool(
            sampling_info is not None and sampling_info.need_top_k_sampling
        )
        top_ks_tensor: Optional[torch.Tensor] = None
        graph_draft_input: Optional[GraphDraftInput] = None
        topk_key: Hashable = (False, 0, None)
        if need_top_k:
            if (
                not self._support_top_k
                or self._top_ks_buf is None
                or draft_input is None
                or self._rejection_noise is None
                or self._block_verification
                or int(draft_input.max_top_k) > BLOCKWISE_TOP_K_MAX
            ):
                return None
            max_top_k = int(draft_input.max_top_k)
            uniform_top_k = draft_input.uniform_top_k_value
            pad_val = int(uniform_top_k) if uniform_top_k is not None else max_top_k
            top_ks_tensor = self._stage_top_ks(
                bs=bs,
                graph_bs=graph_bs,
                top_ks=sampling_info.top_ks,
                uniform_top_k=uniform_top_k,
                pad_val=max(pad_val, 1),
            )
            graph_draft_input = GraphDraftInput(
                max_top_k=max_top_k, uniform_top_k_value=uniform_top_k
            )
            fast_bf16_topk = bool(
                envs.SGLANG_OPT_DSV41_FAST_TOPK_THRESHOLDS.get()
                and target_logits_buf.is_cuda
                and target_logits_buf.dtype == torch.bfloat16
                and target_logits_buf.stride(-1) == 1
            )
            topk_key = (
                True,
                0 if fast_bf16_topk else max_top_k,
                None if fast_bf16_topk else uniform_top_k,
            )

        if self._ragged_candidates_buf is None:
            max_bs = epilogue.max_bs
            dev = self._device
            self._ragged_candidates_buf = torch.zeros(
                (max_bs, stride), dtype=verify_ids_2d.dtype, device=dev
            )
            self._ragged_seq_lens_buf = torch.zeros(
                (max_bs,), dtype=prefix_lens.dtype, device=dev
            )
            self._ragged_req_pool_indices_buf = torch.zeros(
                (max_bs,), dtype=req_pool_indices.dtype, device=dev
            )
            self._ragged_out_cache_loc_buf = torch.zeros(
                (max_bs * stride,), dtype=torch.int64, device=dev
            )
            self._ragged_positions_buf = torch.zeros(
                (max_bs * stride,), dtype=positions_2d.dtype, device=dev
            )

        n_real = bs * stride
        if envs.SGLANG_OPT_DSV41_FAST_RAGGED_VERIFY_PREP.get() and hasattr(
            torch, "_foreach_copy_"
        ):
            cache_src = cache_loc.reshape(-1)[:n_real]
            if cache_src.dtype != torch.int64:
                cache_src = cache_src.to(torch.int64)
            pos_src = positions_2d.reshape(-1)[:n_real]
            pairs = (
                (self._ragged_candidates_buf[:bs], verify_ids_2d),
                (self._ragged_seq_lens_buf[:bs], prefix_lens[:bs]),
                (self._ragged_req_pool_indices_buf[:bs], req_pool_indices[:bs]),
                (self._ragged_out_cache_loc_buf[:n_real], cache_src),
                (self._ragged_positions_buf[:n_real], pos_src),
            )
            by_dt: dict[tuple[torch.dtype, torch.dtype], tuple[list, list]] = {}
            for dst, src in pairs:
                key_dt = (dst.dtype, src.dtype)
                grp = by_dt.get(key_dt)
                if grp is None:
                    by_dt[key_dt] = ([dst], [src])
                else:
                    grp[0].append(dst)
                    grp[1].append(src)
            for g_dsts, g_srcs in by_dt.values():
                torch._foreach_copy_(g_dsts, g_srcs)
            if bs < graph_bs:
                torch._foreach_zero_(
                    [
                        self._ragged_candidates_buf[bs:graph_bs],
                        self._ragged_seq_lens_buf[bs:graph_bs],
                        self._ragged_req_pool_indices_buf[bs:graph_bs],
                        self._ragged_out_cache_loc_buf[n_real:need_rows],
                        self._ragged_positions_buf[n_real:need_rows],
                    ]
                )
        else:
            self._ragged_candidates_buf[:bs].copy_(verify_ids_2d)
            self._ragged_seq_lens_buf[:bs].copy_(prefix_lens[:bs])
            self._ragged_req_pool_indices_buf[:bs].copy_(req_pool_indices[:bs])
            self._ragged_out_cache_loc_buf[:n_real].copy_(
                cache_loc.reshape(-1)[:n_real].to(torch.int64)
            )
            self._ragged_positions_buf[:n_real].copy_(
                positions_2d.reshape(-1)[:n_real]
            )
            if bs < graph_bs:
                self._ragged_candidates_buf[bs:graph_bs].zero_()
                self._ragged_seq_lens_buf[bs:graph_bs].zero_()
                self._ragged_req_pool_indices_buf[bs:graph_bs].zero_()
                self._ragged_out_cache_loc_buf[n_real:need_rows].zero_()
                self._ragged_positions_buf[n_real:need_rows].zero_()

        epilogue.begin_step(verify_lens, armed=True)
        io = StaticVerifyIO(
            candidates=self._ragged_candidates_buf[:graph_bs],
            logits=target_logits_buf[:need_rows],
            hidden=target_hidden_buf[:need_rows],
            seq_lens=self._ragged_seq_lens_buf[:graph_bs],
            req_pool_indices=self._ragged_req_pool_indices_buf[:graph_bs],
            out_cache_loc=self._ragged_out_cache_loc_buf[:need_rows],
            positions=self._ragged_positions_buf[:need_rows],
        )

        overlap_stream = None
        overlap_event = None
        if (
            self._overlap_commit_kv
            and epilogue.deferred_commit is None
            and torch.device(self._device).type == "cuda"
        ):
            if self._proj_stream is None:
                self._proj_stream = torch.cuda.Stream(device=self._device)
                self._proj_event = torch.cuda.Event()
            overlap_stream = self._proj_stream
            overlap_event = self._proj_event

        key = (
            "ragged",
            graph_bs,
            io.logits.data_ptr(),
            io.hidden.data_ptr(),
            draft_sampler.params.temperatures.data_ptr(),
            0
            if draft_sampler.step_logits is None
            else draft_sampler.step_logits.data_ptr(),
            0
            if draft_sampler.step_lse is None
            else draft_sampler.step_lse.data_ptr(),
            topk_key,
            overlap_stream is not None,
        )
        region = partial(
            epilogue.run_static,
            io,
            accept=partial(
                sampling_accept_commit_lens,
                draft_sampler=draft_sampler,
                epilogue=epilogue,
                tp_sync=self._tp_sync,
                fused_argmax=self._fused_argmax,
                block_verification=self._block_verification,
                rejection_noise=self._rejection_noise,
                top_ks=top_ks_tensor,
                graph_draft_input=graph_draft_input,
                use_cutoff_verify_lens=True,
            ),
            gate=self._gate,
            kv_projected=epilogue.deferred_commit is not None,
            overlap_proj_stream=overlap_stream,
            overlap_proj_event=overlap_event,
            cache_loc_override=None,
        )
        self.committed_engram = epilogue.engram_history() is not None
        self._run(key, region)
        return epilogue.read_accept(bs)

    def run_ragged_compact(
        self,
        *,
        bs: int,
        graph_bs: int,
        num_tokens: int,
        verify_ids_2d: torch.Tensor,
        prefix_lens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        compact_positions: torch.Tensor,
        compact_cache_loc: torch.Tensor,
        verify_lens: torch.Tensor,
        target_logits_buf: Optional[torch.Tensor],
        target_hidden_buf: Optional[torch.Tensor],
        sampling_info=None,
        draft_input=None,
    ) -> Optional[AcceptOuts]:
        """Zero-scatter CUDA-graphed sampling-accept + SWA KV commit directly over
        compact [M, V] / [M, H] target-verify buffers (SGLANG_OPT_DSV41_COMPACT_RAGGED_ACCEPT)."""
        if (
            self.disabled
            or target_logits_buf is None
            or target_hidden_buf is None
            or compact_positions is None
            or compact_cache_loc is None
            or self._rejection_noise is None
            or self._block_verification
            or bs <= 0
            or num_tokens <= 0
        ):
            return None
        draft_sampler = self._resolve_draft_sampler()
        if draft_sampler is None or (
            not draft_sampler.greedy_draft and draft_sampler.step_logits is None
        ):
            return None
        epilogue = self._epilogue
        if bs > epilogue.max_bs or epilogue.deferred_commit is not None:
            return None
        graph_bs = max(bs, min(int(graph_bs), epilogue.max_bs))
        if (
            target_logits_buf.shape[0] < num_tokens
            or target_hidden_buf.shape[0] < num_tokens
            or compact_positions.shape[0] < num_tokens
            or compact_cache_loc.shape[0] < num_tokens
        ):
            return None

        need_top_k = bool(
            sampling_info is not None and sampling_info.need_top_k_sampling
        )
        top_ks_tensor: Optional[torch.Tensor] = None
        graph_draft_input: Optional[GraphDraftInput] = None
        topk_key: Hashable = (False, 0, None)
        if need_top_k:
            if (
                not self._support_top_k
                or self._top_ks_buf is None
                or draft_input is None
                or int(draft_input.max_top_k) > BLOCKWISE_TOP_K_MAX
            ):
                return None
            max_top_k = int(draft_input.max_top_k)
            uniform_top_k = draft_input.uniform_top_k_value
            pad_val = int(uniform_top_k) if uniform_top_k is not None else max_top_k
            top_ks_tensor = self._stage_top_ks(
                bs=bs,
                graph_bs=graph_bs,
                top_ks=sampling_info.top_ks,
                uniform_top_k=uniform_top_k,
                pad_val=max(pad_val, 1),
            )
            graph_draft_input = GraphDraftInput(
                max_top_k=max_top_k, uniform_top_k_value=uniform_top_k
            )
            fast_bf16_topk = bool(
                envs.SGLANG_OPT_DSV41_FAST_TOPK_THRESHOLDS.get()
                and target_logits_buf.is_cuda
                and target_logits_buf.dtype == torch.bfloat16
                and target_logits_buf.stride(-1) == 1
            )
            topk_key = (
                True,
                0 if fast_bf16_topk else max_top_k,
                None if fast_bf16_topk else uniform_top_k,
            )

        stride = epilogue.stride
        max_bs = epilogue.max_bs
        dev = self._device
        if self._ragged_candidates_buf is None:
            self._ragged_candidates_buf = torch.zeros(
                (max_bs, stride), dtype=verify_ids_2d.dtype, device=dev
            )
            self._ragged_seq_lens_buf = torch.zeros(
                (max_bs,), dtype=prefix_lens.dtype, device=dev
            )
            self._ragged_req_pool_indices_buf = torch.zeros(
                (max_bs,), dtype=req_pool_indices.dtype, device=dev
            )
            self._ragged_out_cache_loc_buf = torch.zeros(
                (max_bs * stride,), dtype=torch.int64, device=dev
            )
            self._ragged_positions_buf = torch.zeros(
                (max_bs * stride,), dtype=compact_positions.dtype, device=dev
            )
        if (
            self._compact_out_cache_loc_buf is None
            or self._compact_out_cache_loc_buf.shape[0] < num_tokens
        ):
            cap_m = max(max_bs * stride, num_tokens)
            self._compact_out_cache_loc_buf = torch.zeros(
                (cap_m,), dtype=torch.int64, device=dev
            )
            self._compact_positions_buf = torch.zeros(
                (cap_m,), dtype=compact_positions.dtype, device=dev
            )

        cache_src = compact_cache_loc.reshape(-1)[:num_tokens]
        if cache_src.dtype != torch.int64:
            cache_src = cache_src.to(torch.int64)
        pos_src = compact_positions.reshape(-1)[:num_tokens]
        if envs.SGLANG_OPT_DSV41_FAST_RAGGED_VERIFY_PREP.get() and hasattr(
            torch, "_foreach_copy_"
        ):
            pairs = (
                (self._ragged_candidates_buf[:bs], verify_ids_2d),
                (self._ragged_seq_lens_buf[:bs], prefix_lens[:bs]),
                (self._ragged_req_pool_indices_buf[:bs], req_pool_indices[:bs]),
                (self._compact_out_cache_loc_buf[:num_tokens], cache_src),
                (self._compact_positions_buf[:num_tokens], pos_src),
            )
            by_dt: dict[tuple[torch.dtype, torch.dtype], tuple[list, list]] = {}
            for dst, src in pairs:
                key_dt = (dst.dtype, src.dtype)
                grp = by_dt.get(key_dt)
                if grp is None:
                    by_dt[key_dt] = ([dst], [src])
                else:
                    grp[0].append(dst)
                    grp[1].append(src)
            for g_dsts, g_srcs in by_dt.values():
                torch._foreach_copy_(g_dsts, g_srcs)
            if bs < graph_bs:
                torch._foreach_zero_(
                    [
                        self._ragged_candidates_buf[bs:graph_bs],
                        self._ragged_seq_lens_buf[bs:graph_bs],
                        self._ragged_req_pool_indices_buf[bs:graph_bs],
                    ]
                )
        else:
            self._ragged_candidates_buf[:bs].copy_(verify_ids_2d)
            self._ragged_seq_lens_buf[:bs].copy_(prefix_lens[:bs])
            self._ragged_req_pool_indices_buf[:bs].copy_(req_pool_indices[:bs])
            self._compact_out_cache_loc_buf[:num_tokens].copy_(cache_src)
            self._compact_positions_buf[:num_tokens].copy_(pos_src)
            if bs < graph_bs:
                self._ragged_candidates_buf[bs:graph_bs].zero_()
                self._ragged_seq_lens_buf[bs:graph_bs].zero_()
                self._ragged_req_pool_indices_buf[bs:graph_bs].zero_()

        epilogue.begin_step(verify_lens, armed=True)

        overlap_stream = None
        overlap_event = None
        if (
            self._overlap_commit_kv
            and torch.device(self._device).type == "cuda"
        ):
            if self._proj_stream is None:
                self._proj_stream = torch.cuda.Stream(device=self._device)
                self._proj_event = torch.cuda.Event()
            overlap_stream = self._proj_stream
            overlap_event = self._proj_event

        from decoupled_engine.kernels.ops.speculative.dspark.commit_swa import (
            build_compact_row_map,
        )

        candidates_view = self._ragged_candidates_buf[:graph_bs]
        logits_view = target_logits_buf[:num_tokens]
        hidden_view = target_hidden_buf[:num_tokens]
        seq_lens_view = self._ragged_seq_lens_buf[:graph_bs]
        req_pool_view = self._ragged_req_pool_indices_buf[:graph_bs]
        cache_loc_view = self._compact_out_cache_loc_buf[:num_tokens]
        positions_view = self._compact_positions_buf[:num_tokens]

        accept_fn = partial(
            sampling_accept_commit_lens,
            draft_sampler=draft_sampler,
            epilogue=epilogue,
            tp_sync=self._tp_sync,
            fused_argmax=self._fused_argmax,
            block_verification=self._block_verification,
            rejection_noise=self._rejection_noise,
            top_ks=top_ks_tensor,
            graph_draft_input=graph_draft_input,
            use_cutoff_verify_lens=True,
        )

        def region():
            extend_start_loc, row_to_req, row_within = build_compact_row_map(
                epilogue.verify_lens_buf[:graph_bs], num_tokens
            )
            io = StaticVerifyIO(
                candidates=candidates_view,
                logits=logits_view,
                hidden=hidden_view,
                seq_lens=seq_lens_view,
                req_pool_indices=req_pool_view,
                out_cache_loc=cache_loc_view,
                positions=positions_view,
                compact_extend_start_loc=extend_start_loc,
                compact_row_to_req=row_to_req,
                compact_row_within=row_within,
            )
            return epilogue.run_static(
                io,
                accept=accept_fn,
                gate=self._gate,
                kv_projected=False,
                overlap_proj_stream=overlap_stream,
                overlap_proj_event=overlap_event,
                cache_loc_override=None,
            )

        key = (
            "ragged_compact",
            graph_bs,
            num_tokens,
            logits_view.data_ptr(),
            hidden_view.data_ptr(),
            cache_loc_view.data_ptr(),
            positions_view.data_ptr(),
            draft_sampler.params.temperatures.data_ptr(),
            0
            if draft_sampler.step_logits is None
            else draft_sampler.step_logits.data_ptr(),
            0
            if draft_sampler.step_lse is None
            else draft_sampler.step_lse.data_ptr(),
            topk_key,
            overlap_stream is not None,
        )
        self.committed_engram = epilogue.engram_history() is not None
        self._run(key, region)
        return epilogue.read_accept(bs)

    def _run(self, key: Hashable, region: Callable[[], object]) -> None:
        graph = self._graphs.get(key)
        if graph is None:
            if key not in self._warmed_up:
                if len(self._warmed_up) < self.MAX_GRAPHS:
                    self._warmed_up.add(key)
                elif not self._cap_warned:
                    self._cap_warned = True
                    logger.warning(
                        "DSpark sampling-accept graph cap MAX_GRAPHS=%d reached; "
                        "further keys (e.g. %s) will run eagerly.",
                        self.MAX_GRAPHS,
                        key,
                    )
                region()
                return
            graph = self._capture(key, region)
            if graph is None:
                return
        graph.replay()
        self.num_replays += 1

    def _capture(
        self, key: Hashable, region: Callable[[], object]
    ) -> Optional[torch.cuda.CUDAGraph]:
        if self._pool is None:
            self._pool = torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()
        try:
            if self._tp_sync.enabled(SpecTpSyncSite.DSPARK_ACCEPT_SAMPLE):
                # graph_capture() enables pynccl, which the in-graph accept broadcast needs.
                with (
                    graph_capture() as ctx,
                    torch.cuda.graph(
                        graph,
                        pool=self._pool,
                        stream=ctx.stream,
                        capture_error_mode="thread_local",
                    ),
                ):
                    region()
            else:
                if self._capture_stream is None:
                    self._capture_stream = torch.cuda.Stream(device=self._device)
                with torch.cuda.graph(
                    graph,
                    pool=self._pool,
                    stream=self._capture_stream,
                    capture_error_mode="thread_local",
                ):
                    region()
        except Exception:
            logger.warning(
                "DSpark sampling-accept graph capture failed for %s; sampling steps "
                "take the eager accept from now on.",
                key,
                exc_info=True,
            )
            self.disabled = True
            # A failed capture recorded the ops without running them.
            region()
            return None
        logger.info("Captured the DSpark sampling-accept region for %s.", key)
        self._graphs[key] = graph
        return graph
