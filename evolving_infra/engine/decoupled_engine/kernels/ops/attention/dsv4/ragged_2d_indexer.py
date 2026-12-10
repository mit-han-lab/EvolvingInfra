# Copyright 2026 The evolving-infra Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""2D-padded FP4 paged MQA indexer helpers for compact ragged verification.

Maps compact ragged verify query rows ``[num_tokens]`` into a fixed 2D
``[slots, stride]`` layout (with ``lens_2d == 0`` on unused pad slots) so
``deep_gemm.fp8_fp4_paged_mqa_logits`` runs the per-request grouped 2D kernel
``sm100_paged_mqa_logits<stride>`` (reading each request's compressed KV cache
once instead of once per query token under ``<1u>``).
"""

from __future__ import annotations

from typing import Tuple

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only test environments
    triton = None
    tl = None
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _build_ragged_2d_maps_kernel(
        EXTEND_LENS,
        EXTEND_STARTS,
        COMPACT_SEQ_LENS,
        REQ_TO_COMPACT,
        COMPACT_TO_2D,
        LENS_2D_MQA,
        LENS_2D_MASK,
        SLOTS,
        NUM_TOKENS,
        STRIDE: tl.constexpr,
    ):
        b = tl.program_id(0)
        if b >= SLOTS:
            return
        vlen = tl.load(EXTEND_LENS + b).to(tl.int32)
        start = tl.load(EXTEND_STARTS + b).to(tl.int32)
        # DeepGEMM get_paged_mqa_logits_metadata schedules each 2D request row
        # using lens_2d[b, STRIDE - 1] (assuming monotone non-decreasing causal
        # lengths across the STRIDE columns). For partially-filled real requests
        # (0 < vlen < STRIDE), pad trailing columns in LENS_2D_MQA with the
        # request's last valid compressed length so DeepGEMM still schedules
        # all KV pages for the request; completely empty pad slots (vlen <= 0)
        # keep 0 so DeepGEMM skips them. LENS_2D_MASK keeps 0 on every padded
        # column so top-k and amax8_varlen skip padded rows.
        has_valid = (vlen > 0) & (start >= 0) & (start < NUM_TOKENS)
        last_j = tl.minimum(vlen, STRIDE) - 1
        last_t = tl.minimum(start + tl.maximum(last_j, 0), tl.maximum(NUM_TOKENS - 1, 0))
        last_sl = tl.where(
            has_valid,
            tl.load(COMPACT_SEQ_LENS + last_t, mask=has_valid, other=0).to(tl.int32),
            0,
        )
        for j in tl.static_range(STRIDE):
            idx2d = b * STRIDE + j
            t = start + j
            valid = (j < vlen) & (t >= 0) & (t < NUM_TOKENS)
            if valid:
                sl = tl.load(COMPACT_SEQ_LENS + t).to(tl.int32)
                tl.store(REQ_TO_COMPACT + idx2d, t)
                tl.store(LENS_2D_MQA + idx2d, sl)
                tl.store(LENS_2D_MASK + idx2d, sl)
                tl.store(COMPACT_TO_2D + t, idx2d.to(tl.int64))
            else:
                tl.store(REQ_TO_COMPACT + idx2d, -1)
                tl.store(LENS_2D_MQA + idx2d, last_sl)
                tl.store(LENS_2D_MASK + idx2d, 0)

    @triton.jit
    def _scatter_index_q_to_2d_kernel(
        Q_FP4,
        Q_SF,
        WEIGHTS,
        REQ_TO_COMPACT,
        Q_FP4_2D,
        Q_SF_2D,
        WEIGHTS_2D,
        N2D,
        HEADS: tl.constexpr,
        HDIM: tl.constexpr,
    ):
        row2d = tl.program_id(0)
        if row2d >= N2D:
            return
        src = tl.load(REQ_TO_COMPACT + row2d).to(tl.int64)
        h = tl.arange(0, HEADS)
        d = tl.arange(0, HDIM)
        q_off = h[:, None] * HDIM + d[None, :]
        if src >= 0:
            q = tl.load(Q_FP4 + src * (HEADS * HDIM) + q_off)
            sf = tl.load(Q_SF + src * HEADS + h)
            w = tl.load(WEIGHTS + src * HEADS + h)
        else:
            q = tl.zeros((HEADS, HDIM), dtype=Q_FP4.dtype.element_ty)
            sf = tl.zeros((HEADS,), dtype=Q_SF.dtype.element_ty)
            w = tl.zeros((HEADS,), dtype=WEIGHTS.dtype.element_ty)
        r64 = row2d.to(tl.int64)
        tl.store(Q_FP4_2D + r64 * (HEADS * HDIM) + q_off, q)
        tl.store(Q_SF_2D + r64 * HEADS + h, sf)
        tl.store(WEIGHTS_2D + r64 * HEADS + h, w)


def build_ragged_2d_maps(
    *,
    extend_seq_lens: torch.Tensor,
    extend_start_loc: torch.Tensor,
    compact_seq_lens: torch.Tensor,
    stride: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build 1D<->2D mapping tensors for ragged verify 2D-padded MQA logits.

    Args:
        extend_seq_lens: ``[slots]`` int32 per-request verify token counts.
        extend_start_loc: ``[slots]`` int32 starting compact row per request.
        compact_seq_lens: ``[num_tokens]`` int32 compressed causal sequence lengths.
        stride: fixed 2D group width (``verify_num_draft_tokens``, e.g. 6).

    Returns:
        ``(req_to_compact [slots * stride] int32,
          compact_to_2d [num_tokens] int64,
          lens_2d_mqa [slots, stride] int32,
          lens_2d_mask [slots, stride] int32)``.

        ``lens_2d_mqa`` is monotone non-decreasing per active request (trailing
        padded columns carry the request's last valid compressed length so
        DeepGEMM ``get_paged_mqa_logits_metadata`` schedules all KV pages for
        the request, while completely empty pad slots remain 0). ``lens_2d_mask``
        is 0 on every padded column so top-k and block-amax skip padded rows.
    """
    slots = int(extend_seq_lens.shape[0])
    num_tokens = int(compact_seq_lens.shape[0])
    device = compact_seq_lens.device
    s = int(stride)
    assert s > 1, f"ragged 2D indexer requires stride > 1, got {s}"

    req_to_compact = torch.empty((slots * s,), dtype=torch.int32, device=device)
    compact_to_2d = torch.zeros((num_tokens,), dtype=torch.int64, device=device)
    lens_2d_mqa = torch.empty((slots, s), dtype=torch.int32, device=device)
    lens_2d_mask = torch.empty((slots, s), dtype=torch.int32, device=device)

    if _HAS_TRITON and compact_seq_lens.is_cuda and slots > 0:
        _build_ragged_2d_maps_kernel[(slots,)](
            extend_seq_lens.contiguous(),
            extend_start_loc.contiguous(),
            compact_seq_lens.to(torch.int32).contiguous(),
            req_to_compact,
            compact_to_2d,
            lens_2d_mqa,
            lens_2d_mask,
            slots,
            num_tokens,
            STRIDE=s,
        )
        return req_to_compact, compact_to_2d, lens_2d_mqa, lens_2d_mask

    # Exact PyTorch reference (CPU unit tests or non-CUDA devices).
    req_to_compact.fill_(-1)
    lens_2d_mqa.zero_()
    lens_2d_mask.zero_()
    vl = extend_seq_lens.to(torch.int64)
    st = extend_start_loc.to(torch.int64)
    c_lens = compact_seq_lens.to(torch.int32)
    j = torch.arange(s, device=device, dtype=torch.int64).unsqueeze(0)  # [1, s]
    t = st.unsqueeze(1) + j  # [slots, s]
    valid = (j < vl.unsqueeze(1)) & (t >= 0) & (t < num_tokens)
    t_safe = t.clamp(min=0, max=max(num_tokens - 1, 0))
    if num_tokens > 0:
        req_to_compact_2d = torch.where(valid, t.to(torch.int32), torch.full_like(t, -1, dtype=torch.int32))
        req_to_compact.copy_(req_to_compact_2d.reshape(-1))
        valid_lens = torch.where(valid, c_lens[t_safe], torch.zeros_like(lens_2d_mask))
        lens_2d_mask.copy_(valid_lens)
        has_valid = (vl > 0) & (st >= 0) & (st < num_tokens)
        last_j = vl.clamp(max=s) - 1
        last_t = (st + last_j.clamp(min=0)).clamp(min=0, max=num_tokens - 1)
        last_sl = torch.where(has_valid, c_lens[last_t], torch.zeros_like(c_lens[last_t]))
        lens_2d_mqa.copy_(torch.where(valid, c_lens[t_safe], last_sl.unsqueeze(1).expand(slots, s)))
        idx2d = torch.arange(slots * s, device=device, dtype=torch.int64).view(slots, s)
        compact_to_2d[t[valid]] = idx2d[valid]
    return req_to_compact, compact_to_2d, lens_2d_mqa, lens_2d_mask


def scatter_index_q_to_2d(
    *,
    q_fp4: torch.Tensor,
    q_sf: torch.Tensor,
    weights: torch.Tensor,
    req_to_compact: torch.Tensor,
    slots: int,
    stride: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scatter compact ``[num_tokens, 1, heads, hdim]`` FP4 index queries,
    ``[num_tokens, 1, heads]`` scales, and ``[num_tokens, heads]`` weights into
    2D ``[slots, stride, heads, hdim]``, ``[slots, stride, heads]``, and
    ``[slots * stride, heads]`` tensors (zeroing padded slots where
    ``req_to_compact < 0``)."""
    n2d = int(slots) * int(stride)
    heads = int(q_fp4.shape[2])
    hdim = int(q_fp4.shape[3])
    device = q_fp4.device

    q_fp4_2d = torch.empty((slots, stride, heads, hdim), dtype=q_fp4.dtype, device=device)
    q_sf_2d = torch.empty((slots, stride, heads), dtype=q_sf.dtype, device=device)
    weights_2d = torch.empty((n2d, heads), dtype=weights.dtype, device=device)

    is_pow2_heads = heads > 0 and (heads & (heads - 1)) == 0
    is_pow2_hdim = hdim > 0 and (hdim & (hdim - 1)) == 0
    if (
        _HAS_TRITON
        and q_fp4.is_cuda
        and n2d > 0
        and is_pow2_heads
        and is_pow2_hdim
        and q_fp4.is_contiguous()
        and q_sf.is_contiguous()
        and weights.is_contiguous()
    ):
        _scatter_index_q_to_2d_kernel[(n2d,)](
            q_fp4,
            q_sf,
            weights,
            req_to_compact.contiguous(),
            q_fp4_2d,
            q_sf_2d,
            weights_2d,
            n2d,
            HEADS=heads,
            HDIM=hdim,
        )
        return q_fp4_2d, q_sf_2d, weights_2d

    # Exact PyTorch fallback.
    valid = req_to_compact >= 0
    idx = req_to_compact.clamp(min=0).to(torch.int64)
    q_flat = q_fp4.squeeze(1)  # [num_tokens, heads, hdim]
    sf_flat = q_sf.squeeze(1)  # [num_tokens, heads]
    q_gathered = q_flat.index_select(0, idx)
    sf_gathered = sf_flat.index_select(0, idx)
    w_gathered = weights.index_select(0, idx)
    q_fp4_2d.copy_(
        torch.where(valid[:, None, None], q_gathered, torch.zeros_like(q_gathered)).view(
            slots, stride, heads, hdim
        )
    )
    q_sf_2d.copy_(
        torch.where(valid[:, None], sf_gathered, torch.zeros_like(sf_gathered)).view(
            slots, stride, heads
        )
    )
    weights_2d.copy_(torch.where(valid[:, None], w_gathered, torch.zeros_like(w_gathered)))
    return q_fp4_2d, q_sf_2d, weights_2d
