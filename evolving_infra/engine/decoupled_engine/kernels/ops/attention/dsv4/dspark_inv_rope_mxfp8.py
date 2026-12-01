# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: Apache-2.0
"""Fused inverse RoPE + MXFP8 quantization for DSpark attention wo_a on Blackwell.

Replaces standalone ``fused_rope_inplace(..., inverse=True)`` followed by BF16
``wo_a`` BMM and a separate MXFP8 quantize before ``wo_b``: reads the attention
output ``[T, H, 512]`` once, applies inverse RoPE in registers to the trailing
64-dim rotary slice (rounded to BF16 to match the standalone path), quantizes
each 32-element group to MXFP8 with UE8M0 scales in DeepGEMM's TMA-aligned
MN-major packed int32 layout, and returns ``(o_fp8, o_s)`` ready for
``deep_gemm.fp8_einsum("bhr,hdr->bhd", ..., recipe=(1, 1, 32), out=(y, y_sf))``.
"""

from __future__ import annotations

from typing import Tuple

import torch
import triton
import triton.language as tl

from decoupled_engine.kernels.ops.quantization.mxfp8_epilogue import ue8m0_scale


@triton.jit
def _inv_rope_mxfp8_wo_a_quant_kernel(
    o_ptr,
    freqs_ri_ptr,
    positions_ptr,
    out_q_ptr,
    out_s_ptr,
    so0,
    so1,
    sf0,
    srows,
    H_PER_G: tl.constexpr,
    PACKED_K: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    o_head = o_ptr + t * so0 + h * so1

    # Load all 512 elements of this head (16 MXFP8 groups of 32).
    idx512 = tl.arange(0, 512)
    v = tl.load(o_head + idx512).to(tl.float32)

    # Apply inverse complex RoPE to the last 64 dims (32 pairs), rounded to BF16.
    pos = tl.load(positions_ptr + t).to(tl.int64)
    p = tl.arange(0, 32)
    re = tl.load(o_head + 448 + 2 * p).to(tl.float32)
    im = tl.load(o_head + 448 + 2 * p + 1).to(tl.float32)
    cos = tl.load(freqs_ri_ptr + pos * sf0 + 2 * p).to(tl.float32)
    sin = tl.load(freqs_ri_ptr + pos * sf0 + 2 * p + 1).to(tl.float32)
    rot_re = (re * cos + im * sin).to(tl.bfloat16).to(tl.float32)
    rot_im = (im * cos - re * sin).to(tl.bfloat16).to(tl.float32)
    rot64 = tl.interleave(rot_re, rot_im)

    # Quantize all 16 groups from v (groups 0..13 are exact nope groups).
    v16 = tl.reshape(v, (16, 32))
    amax16 = tl.max(tl.abs(v16), 1)
    sf16, inv16 = ue8m0_scale(amax16)
    q16 = tl.minimum(tl.maximum(v16 * inv16[:, None], -448.0), 448.0).to(tl.float8e4nv)

    # Quantize the 2 rotary groups (groups 14..15).
    r2 = tl.reshape(rot64, (2, 32))
    amax2 = tl.max(tl.abs(r2), 1)
    sf2, inv2 = ue8m0_scale(amax2)
    q2 = tl.minimum(tl.maximum(r2 * inv2[:, None], -448.0), 448.0).to(tl.float8e4nv)

    # Store quantized FP8 payload [T, H, 512] (identical address to [T, G, H_PER_G * 512]).
    q_head = out_q_ptr + (t * (tl.num_programs(1)) + h) * 512
    q16_flat = tl.reshape(q16, (512,))
    tl.store(q_head + idx512, q16_flat, mask=idx512 < 448)
    tl.store(q_head + 448 + tl.arange(0, 64), tl.reshape(q2, (64,)))

    # Merge the 2 rotary scale bytes into positions 14 and 15, then pack 4x uint8 -> int32.
    idx2 = tl.arange(0, 2)
    sf_r0 = tl.sum(tl.where(idx2 == 0, sf2, 0), 0)
    sf_r1 = tl.sum(tl.where(idx2 == 1, sf2, 0), 0)
    g16 = tl.arange(0, 16)
    sf_final = tl.where(g16 == 14, sf_r0, tl.where(g16 == 15, sf_r1, sf16))
    sf4 = tl.reshape(sf_final, (4, 4))
    packed = tl.sum(sf4 << (tl.arange(0, 4) * 8)[None, :], 1)

    grp = h // H_PER_G
    head_in_g = h % H_PER_G
    w = tl.arange(0, 4)
    tl.store(
        out_s_ptr + (grp * PACKED_K + head_in_g * 4 + w) * srows + t,
        packed,
    )


def inv_rope_mxfp8_wo_a_quant(
    o: torch.Tensor,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    n_local_groups: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused inverse RoPE + MXFP8 (group_size=32, UE8M0) quant for DSpark wo_a.

    Args:
        o: ``[T, H, 512]`` BF16 attention output with unit last stride.
        freqs_cis: ``[max_seq, 32]`` complex64 rotary table.
        positions: ``[T]`` token positions.
        n_local_groups: number of local wo_a groups ``G`` (divides ``H``).

    Returns:
        ``(o_fp8, o_s)`` where ``o_fp8`` is ``[T, G, (H // G) * 512]`` FP8 and
        ``o_s`` is ``[T, G, (H // G) * 4]`` int32 with DeepGEMM TMA-aligned strides.
    """
    t, h, head_dim = o.shape
    assert head_dim == 512, f"expected head_dim=512, got {head_dim}"
    assert h % n_local_groups == 0
    assert o.dtype == torch.bfloat16 and o.stride(2) == 1
    h_per_g = h // n_local_groups
    d = h_per_g * head_dim
    packed_k = h_per_g * 4  # (d // 32) // 4
    aligned_t = ((t + 3) // 4) * 4

    freqs_ri = torch.view_as_real(freqs_cis).reshape(freqs_cis.shape[0], -1)
    assert freqs_ri.shape[1] == 64 and freqs_ri.stride(1) == 1

    o_fp8 = torch.empty((t, n_local_groups, d), dtype=torch.float8_e4m3fn, device=o.device)
    s_storage = torch.zeros(
        (n_local_groups, packed_k, aligned_t), dtype=torch.int32, device=o.device
    )
    if t > 0:
        _inv_rope_mxfp8_wo_a_quant_kernel[(t, h)](
            o,
            freqs_ri,
            positions,
            o_fp8,
            s_storage,
            o.stride(0),
            o.stride(1),
            freqs_ri.stride(0),
            aligned_t,
            H_PER_G=h_per_g,
            PACKED_K=packed_k,
            num_warps=4,
        )
    o_s = s_storage.transpose(-1, -2)[:, :t, :].transpose(0, 1)
    return o_fp8, o_s
