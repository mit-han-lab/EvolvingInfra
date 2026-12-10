from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytest.importorskip("decoupled_engine")

import torch

from decoupled_engine.srt.models import dspark


class _FakeWeight(torch.Tensor):
    @staticmethod
    def __new__(cls, data: torch.Tensor):
        return torch.Tensor._make_subclass(cls, data)

    @property
    def is_cuda(self) -> bool:
        return True


def _make_lm_head(n: int = 128, k: int = 256, dtype: torch.dtype = torch.bfloat16):
    weight = _FakeWeight(torch.randn((n, k), dtype=dtype))
    return SimpleNamespace(weight=weight, quant_method=None)


def test_default_flag_keeps_bf16_matmul(monkeypatch):
    monkeypatch.delenv("SGLANG_OPT_DSV41_DSPARK_MXFP8_LM_HEAD", raising=False)
    lm_head = SimpleNamespace(
        weight=torch.randn((128, 256), dtype=torch.bfloat16), quant_method=None
    )
    hidden = torch.randn((4, 256), dtype=torch.bfloat16)
    out = dspark.project_through_lm_head(hidden, lm_head)
    assert torch.equal(out, torch.matmul(hidden, lm_head.weight.T))
    assert not hasattr(lm_head, "_dspark_mxfp8_lm_head_cache")


def test_mxfp8_draft_lm_head_caches_weight_and_routes_deepgemm(monkeypatch):
    monkeypatch.setenv("SGLANG_OPT_DSV41_DSPARK_MXFP8_LM_HEAD", "1")
    lm_head = _make_lm_head(128, 256)
    hidden = torch.randn((5, 256), dtype=torch.bfloat16)

    quant_calls = []
    mm_calls = []

    def fake_quant(x, group_size, **kwargs):
        quant_calls.append((tuple(x.shape), group_size, kwargs))
        return x, torch.ones((x.shape[0], x.shape[1] // 128), dtype=torch.int32)

    def fake_mm(xq, wq, xs, ws, output_dtype=torch.bfloat16):
        mm_calls.append((tuple(xq.shape), tuple(wq.shape), output_dtype))
        return torch.matmul(xq.to(output_dtype), wq.to(output_dtype).T)

    with (
        patch.object(torch.version, "cuda", "13.0"),
        patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        patch(
            "decoupled_engine.srt.runtime_context.get_platform",
            return_value=SimpleNamespace(is_blackwell=True),
        ),
        patch(
            "decoupled_engine.srt.models.dspark.get_parallel",
            return_value=SimpleNamespace(tp_rank=0),
        ),
        patch(
            "decoupled_engine.srt.layers.deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM",
            True,
        ),
        patch(
            "decoupled_engine.srt.layers.deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0",
            True,
        ),
        patch(
            "decoupled_engine.kernels.ops.quantization.fp8_kernel.sglang_per_token_group_quant_fp8",
            side_effect=fake_quant,
        ),
        patch(
            "decoupled_engine.kernels.ops.gemm.fp8_kernel.w8a8_mxfp8_matmul_deepgemm",
            side_effect=fake_mm,
        ),
    ):
        assert dspark.prepare_dspark_mxfp8_lm_head(lm_head) is True
        # Weight quantized once during prepare.
        assert len(quant_calls) == 1
        assert quant_calls[0][0] == (128, 256)

        out1 = dspark.project_through_lm_head(hidden, lm_head)
        out2 = dspark.project_through_lm_head(hidden, lm_head)
        # Only activations quantized per call; weight cache reused.
        assert len(quant_calls) == 3
        assert len(mm_calls) == 2
        assert out1.shape == (5, 128) and out1.dtype == torch.bfloat16
        assert torch.equal(out1, out2)


def test_mxfp8_draft_lm_head_falls_back_on_unaligned_shape(monkeypatch):
    monkeypatch.setenv("SGLANG_OPT_DSV41_DSPARK_MXFP8_LM_HEAD", "1")
    lm_head = _make_lm_head(100, 256)  # N % 64 != 0
    with patch.object(torch.version, "cuda", "13.0"):
        assert dspark._can_use_mxfp8_draft_lm_head(lm_head.weight) is False
