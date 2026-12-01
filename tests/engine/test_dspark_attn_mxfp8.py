# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Tests for opt-in DSparkAttention MXFP8/DeepGEMM fast path (SGLANG_OPT_DSV41_DSPARK_ATTN_MXFP8)."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")
pytest.importorskip("triton")

from decoupled_engine.srt.environ import envs  # noqa: E402
from decoupled_engine.srt.models.deepseek_v4_dspark import (  # noqa: E402
    DSparkAttention,
    apply_rotary_emb,
)


def test_dspark_attn_mxfp8_flag_default_off():
    assert envs.SGLANG_OPT_DSV41_DSPARK_ATTN_MXFP8.default is False


def test_dspark_attention_accepts_flags_default_false():
    assert DSparkAttention.accepts_mxfp8_swizzled_input() is False
    assert DSparkAttention.accepts_deepgemm_mxfp8_input() is False
    attn = DSparkAttention.__new__(DSparkAttention)
    attn._fused_wqkv_scale_swizzled = None
    attn._fused_wqkv_scale_deepgemm = None
    assert attn.accepts_mxfp8_swizzled_input() is False
    assert attn.accepts_deepgemm_mxfp8_input() is False
    attn._fused_wqkv_scale_swizzled = object()
    attn._fused_wqkv_scale_deepgemm = object()
    assert attn.accepts_mxfp8_swizzled_input() is True
    assert attn.accepts_deepgemm_mxfp8_input() is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_inv_rope_mxfp8_wo_a_quant_matches_reference_cuda():
    from decoupled_engine.kernels.ops.attention.dsv4.dspark_inv_rope_mxfp8 import (
        inv_rope_mxfp8_wo_a_quant,
    )

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(42)
    t, h, g, head_dim = 17, 16, 4, 512
    o = torch.randn((t, h, head_dim), dtype=torch.bfloat16, device=device, generator=gen)
    angles = torch.randn((64, 32), dtype=torch.float32, device=device, generator=gen)
    freqs_cis = torch.polar(torch.ones_like(angles), angles)
    positions = torch.randint(0, 64, (t,), dtype=torch.int64, device=device, generator=gen)

    o_fp8, o_s = inv_rope_mxfp8_wo_a_quant(o, freqs_cis, positions, g)
    h_per_g = h // g
    d = h_per_g * head_dim
    assert o_fp8.shape == (t, g, d)
    assert o_fp8.dtype == torch.float8_e4m3fn
    assert o_s.shape == (t, g, d // 128)
    assert o_s.dtype == torch.int32

    # Reference: apply_rotary_emb inverse in BF16, then dequantize o_fp8 with o_s and compare.
    ref = o.clone()
    apply_rotary_emb(ref[..., -64:], freqs_cis[positions], inverse=True)
    ref_g = ref.view(t, g, d).float()

    # Unpack UE8M0 bytes from o_s [t, g, d // 128] -> [t, g, d // 32].
    s_u32 = o_s.contiguous().to(torch.int64)
    sf_bytes = torch.stack([(s_u32 >> (8 * i)) & 0xFF for i in range(4)], dim=-1).view(
        t, g, d // 32
    )
    scales = torch.where(
        sf_bytes == 0,
        torch.zeros_like(sf_bytes, dtype=torch.float32),
        torch.pow(2.0, (sf_bytes - 127).float()),
    )
    dequant = o_fp8.float().view(t, g, d // 32, 32) * scales.unsqueeze(-1)
    dequant = dequant.view(t, g, d)
    cos_sim = torch.nn.functional.cosine_similarity(
        ref_g.flatten(), dequant.flatten(), dim=0
    ).item()
    assert cos_sim > 0.998, f"cosine similarity too low: {cos_sim}"
