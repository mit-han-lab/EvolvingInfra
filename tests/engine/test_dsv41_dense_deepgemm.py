# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Tests for opt-in DeepGEMM dense MXFP8 routing (SGLANG_OPT_DSV41_DENSE_DEEPGEMM)."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.environ import envs  # noqa: E402
from decoupled_engine.srt.layers.quantization import fp8 as fp8_mod  # noqa: E402
from decoupled_engine.srt.layers.quantization.fp8_utils import (  # noqa: E402
    Mxfp8DenseGemmBackend,
)


def test_dense_deepgemm_flag_default_off():
    assert envs.SGLANG_OPT_DSV41_DENSE_DEEPGEMM.default is False


def test_fp8_linear_routes_bf16_to_deepgemm_within_max_rows(monkeypatch):
    calls = []

    def fake_dg(x, w, ws, input_scale=None, bias=None, weight_scale_swizzled=None):
        calls.append(("dg", tuple(x.shape), input_scale))
        return torch.zeros((x.shape[0], w.shape[0]), dtype=x.dtype)

    def fake_fi(input, weight, weight_scale, input_scale=None, bias=None, **kw):
        calls.append(("fi", tuple(input.shape), input_scale))
        return torch.zeros((input.shape[0], weight.shape[0]), dtype=input.dtype)

    monkeypatch.setattr(fp8_mod, "deepgemm_w8a8_mxfp8_linear_with_fallback", fake_dg)

    method = fp8_mod.Fp8LinearMethod.__new__(fp8_mod.Fp8LinearMethod)
    method.use_mxfp8 = False
    method.block_fp8_as_mxfp8 = True
    method.mxfp8_dense_backend = Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL
    method.mxfp8_prefill_autotune_min_tokens = None
    method.w8a8_mxfp8_linear = fake_fi
    method.block_quant = True
    method.use_marlin = False

    layer = SimpleNamespace(
        weight=torch.empty((128, 128), dtype=torch.float8_e4m3fn),
        weight_scale_inv_swizzled=torch.empty((128, 4), dtype=torch.uint8),
        weight_scale_inv_deepgemm=torch.empty((128, 1), dtype=torch.int32),
        block_fp8_mxfp8_ready=True,
        deepgemm_mxfp8_input=True,
        deepgemm_mxfp8_max_rows=768,
    )

    # Small BF16 decode/verify batch (M <= 768) routes to DeepGEMM.
    x_small = torch.zeros((384, 128), dtype=torch.bfloat16)
    method.apply(layer, x_small)
    assert calls[-1] == ("dg", (384, 128), None)

    # Large prefill batch (M > 768) stays on FlashInfer.
    x_large = torch.zeros((1024, 128), dtype=torch.bfloat16)
    method.apply(layer, x_large)
    assert calls[-1] == ("fi", (1024, 128), None)

    # When max_rows == 0 (default), stays on FlashInfer.
    layer.deepgemm_mxfp8_max_rows = 0
    method.apply(layer, x_small)
    assert calls[-1] == ("fi", (384, 128), None)


def test_high_m_deepgemm_flag_default_off():
    assert envs.SGLANG_OPT_DSV41_HIGH_M_DEEPGEMM.default is False


def test_wq_b_deepgemm_rows_high_m_extension(monkeypatch):
    from decoupled_engine.srt.models.deepseek_v4 import wq_b_deepgemm_rows

    monkeypatch.setenv("SGLANG_OPT_DSV41_HIGH_M_DEEPGEMM", "0")
    assert wq_b_deepgemm_rows(768, 32768) is True
    assert wq_b_deepgemm_rows(768, 36864) is True
    assert wq_b_deepgemm_rows(832, 32768) is False
    assert wq_b_deepgemm_rows(1280, 36864) is False
    assert wq_b_deepgemm_rows(8192, 32768) is False

    monkeypatch.setenv("SGLANG_OPT_DSV41_HIGH_M_DEEPGEMM", "1")
    for width in (32768, 36864):
        assert wq_b_deepgemm_rows(768, width) is True
        assert wq_b_deepgemm_rows(832, width) is True
        assert wq_b_deepgemm_rows(1280, width) is True
        assert wq_b_deepgemm_rows(1536, width) is True
        assert wq_b_deepgemm_rows(2048, width) is True
        assert wq_b_deepgemm_rows(2688, width) is True
        assert wq_b_deepgemm_rows(3072, width) is True
        # Prefill row counts remain on FlashInfer.
        assert wq_b_deepgemm_rows(3073, width) is False
        assert wq_b_deepgemm_rows(8192, width) is False
    # Non-wq_b widths remain False.
    assert wq_b_deepgemm_rows(1024, 16384) is False


def test_fused_mxfp8_rows_high_m_extension(monkeypatch):
    from decoupled_engine.srt.models import deepseek_v4_mhc as mhc

    fake_fwd = SimpleNamespace(sp_active=False, is_extend_in_batch=False)
    monkeypatch.setattr(mhc, "get_forward", lambda: fake_fwd)
    monkeypatch.setattr(mhc, "is_in_prefill_graph_scope", lambda: False)

    monkeypatch.setenv("SGLANG_OPT_DSV41_HIGH_M_DEEPGEMM", "0")
    assert mhc.fused_mxfp8_rows(2048) is True
    assert mhc.fused_mxfp8_rows(2049) is False
    assert mhc.fused_mxfp8_rows(2688) is False

    monkeypatch.setenv("SGLANG_OPT_DSV41_HIGH_M_DEEPGEMM", "1")
    assert mhc.fused_mxfp8_rows(2048) is True
    assert mhc.fused_mxfp8_rows(2688) is True
    assert mhc.fused_mxfp8_rows(4096) is True
    assert mhc.fused_mxfp8_rows(4097) is False
