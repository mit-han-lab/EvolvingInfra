# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Tests for opt-in DSparkAttention MXFP8/DeepGEMM fast path (SGLANG_OPT_DSV41_DSPARK_ATTN_MXFP8)."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.environ import envs  # noqa: E402
from decoupled_engine.srt.models.deepseek_v4_dspark import (  # noqa: E402
    DSparkAttention,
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


def test_extract_mxfp8_scale_u8_supports_native_and_block_fp8():
    # Native 1x32 MXFP8: scales are already [N, K//32] uint8.
    native_scale = torch.full((64, 4), 127, dtype=torch.uint8)
    native_layer = SimpleNamespace(
        weight=torch.empty((64, 128), dtype=torch.float8_e4m3fn),
        weight_scale_inv=native_scale,
    )
    native_method = SimpleNamespace(use_mxfp8=True, block_fp8_as_mxfp8=False)
    out_native = DSparkAttention._extract_mxfp8_scale_u8(native_layer, native_method)
    assert out_native is not None
    assert out_native.shape == (64, 4)
    assert out_native.dtype == torch.uint8
    assert torch.equal(out_native, native_scale)

    # Block [32, 32] ue8m0 FP8 (DeepSeek-V4.1-Flash): expands [N//32, K//32] -> [N, K//32].
    block_scale = torch.tensor([[1.0, 2.0, 0.5, 4.0], [2.0, 1.0, 4.0, 0.5]], dtype=torch.float32)
    block_layer = SimpleNamespace(
        weight=torch.empty((64, 128), dtype=torch.float8_e4m3fn),
        weight_scale_inv=block_scale,
        block_fp8_mxfp8_ready=True,
    )
    block_method = SimpleNamespace(
        use_mxfp8=False,
        block_fp8_as_mxfp8=True,
        weight_block_size=[32, 32],
    )
    out_block = DSparkAttention._extract_mxfp8_scale_u8(block_layer, block_method)
    assert out_block is not None
    assert out_block.shape == (64, 4)
    assert out_block.dtype == torch.uint8
    # Row 0..31 gets [127, 128, 126, 129]; row 32..63 gets [128, 127, 129, 126].
    assert out_block[0].tolist() == [127, 128, 126, 129]
    assert out_block[31].tolist() == [127, 128, 126, 129]
    assert out_block[32].tolist() == [128, 127, 129, 126]

    # Unsupported method returns None cleanly.
    unsupported = SimpleNamespace(use_mxfp8=False, block_fp8_as_mxfp8=False)
    assert DSparkAttention._extract_mxfp8_scale_u8(block_layer, unsupported) is None
