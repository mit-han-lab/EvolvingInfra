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
