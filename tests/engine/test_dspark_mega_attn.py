# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Tests for opt-in DSparkAttention MegaAttention + fp8_einsum fast path
(SGLANG_OPT_DSV41_DSPARK_MEGA_ATTN)."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.environ import envs  # noqa: E402
from decoupled_engine.srt.models import deepseek_v4_dspark as dspark_mod  # noqa: E402
from decoupled_engine.srt.models import deepseek_v4_mhc as mhc  # noqa: E402
from decoupled_engine.srt.models.deepseek_v4_dspark import (  # noqa: E402
    DSparkAttention,
)


def test_dspark_mega_attn_flag_default_off():
    assert envs.SGLANG_OPT_DSV41_DSPARK_MEGA_ATTN.default is False


def test_dspark_mega_path_skips_rope_and_routes_fp8_einsum_to_wo_b():
    attn = DSparkAttention.__new__(DSparkAttention)
    attn.use_mega_attention = True
    attn.mega_wo_a = (torch.empty((8, 64, 512), dtype=torch.float8_e4m3fn), torch.ones((8, 64, 16), dtype=torch.int32))
    attn.mega_wq_b_permuted = True
    attn.mega_cos_sin_cache = torch.zeros((16, 64))
    attn.n_local_heads = 64
    attn.n_local_groups = 8
    attn.head_dim = 512
    attn.o_lora_rank = 64
    attn.rope_head_dim = 64
    attn.q_lora_rank = 1280
    attn.q_head_norm = True
    attn.attn_tp_size = 1
    attn.alt_streams = None
    attn._multi_stream_bs_limit = 128
    attn._fused_wqkv_weight = None
    attn._opt_attn_mxfp8 = False
    attn._use_fast_kernel = True
    attn.attn = object()

    seen = {}

    class _FakeWqB:
        def __call__(self, x):
            return torch.zeros((x.shape[0], 64 * 512), dtype=torch.bfloat16), None

    class _FakeWoB:
        deepgemm_mxfp8_input = True

        def __call__(self, x, skip_all_reduce=False):
            seen["wo_b_in_is_tuple"] = isinstance(x, tuple)
            rows = x[0].shape[0] if isinstance(x, tuple) else x.shape[0]
            return torch.zeros((rows, 5120), dtype=torch.bfloat16), None

    attn.wq_a = lambda x: (torch.zeros((x.shape[0], 1280), dtype=torch.bfloat16), None)
    attn.q_norm = lambda x: x
    attn.wq_b = _FakeWqB()
    attn.wo_b = _FakeWoB()
    attn.kv_proj_only = lambda x: torch.zeros((x.shape[0], 512), dtype=torch.bfloat16)
    attn._store_block_kv = lambda **kw: None
    attn._local_attn_sink = lambda: torch.zeros((64,))

    class _FakeBackend:
        mega_attn = True

        def forward(self, **kw):
            seen["cos_sin_cache"] = kw.get("cos_sin_cache")
            rows = kw["q"].shape[0]
            return (
                torch.zeros((rows, 8, 512), dtype=torch.float8_e4m3fn),
                torch.ones((rows, 8, 16), dtype=torch.int32),
            )

    fb = SimpleNamespace(forward_mode=SimpleNamespace(is_idle=lambda: False))
    x = torch.zeros((4, 5120), dtype=torch.bfloat16)
    pos = torch.arange(4, dtype=torch.int64)

    def _fake_einsum(o_fp8, o_s, w, ws, recipe, out=None):
        seen["einsum_called"] = True
        return out if out is not None else torch.zeros((o_fp8.shape[0], 8, 64), dtype=torch.bfloat16)

    with (
        patch.object(dspark_mod, "_resolve_dspark_pool", return_value=SimpleNamespace(uniform_fp8=False)),
        patch(
            "decoupled_engine.srt.model_executor.forward_context.get_attn_backend",
            return_value=_FakeBackend(),
        ),
        patch.object(dspark_mod, "_fp8_wo_a_einsum", side_effect=_fake_einsum),
        patch.object(mhc, "fused_mxfp8_rows", return_value=True),
        patch.object(
            mhc,
            "empty_deepgemm_mxfp8_pair",
            side_effect=lambda r, c, dev: (
                torch.zeros((r, c), dtype=torch.float8_e4m3fn),
                torch.zeros((r, c // 32), dtype=torch.int32),
            ),
        ),
    ):
        out = attn.forward(pos, x, fb)

    assert out.shape == (4, 5120)
    assert seen["cos_sin_cache"] is attn.mega_cos_sin_cache
    assert seen["einsum_called"] is True
    assert seen["wo_b_in_is_tuple"] is True
