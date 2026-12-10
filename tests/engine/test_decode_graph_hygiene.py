# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Tests for SGLANG_OPT_DSV41_DECODE_GRAPH_HYGIENE (skip empty MegaMoE fork and
redundant mHC stats-stream fork when stats are already precomputed)."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.environ import envs  # noqa: E402
from decoupled_engine.srt.layers.moe import mega_moe as mm  # noqa: E402
from decoupled_engine.srt.models import deepseek_v4_boundary as bnd  # noqa: E402
from decoupled_engine.srt.models import deepseek_v4_mhc as mhc  # noqa: E402


def test_decode_graph_hygiene_flag_default_off():
    assert envs.SGLANG_OPT_DSV41_DECODE_GRAPH_HYGIENE.default is False


def test_mega_moe_skips_empty_alt_stream_fork_when_fused_shared(monkeypatch):
    monkeypatch.setenv("SGLANG_OPT_DSV41_DECODE_GRAPH_HYGIENE", "1")
    alt_stream = MagicMock()
    moe = SimpleNamespace(
        mega_shared_l1_weights=object(),
        alt_stream=alt_stream,
        num_fused_shared_experts=1,
    )
    hidden = torch.zeros((4, 16))
    with (
        patch.object(mm, "_use_amd_flydsl_mega_moe", return_value=False),
        patch.object(mm, "get_is_capture_mode", return_value=True),
        patch.object(mm, "_run_mega_routed", return_value=hidden.clone()),
    ):
        mm.forward_mega_moe(moe, hidden, SimpleNamespace())
    alt_stream.wait_stream.assert_not_called()


def test_hc_read_skips_stats_stream_fork_when_precomputed(monkeypatch):
    monkeypatch.setenv("SGLANG_OPT_DSV41_DECODE_GRAPH_HYGIENE", "1")
    fake_stream = object()
    layer = SimpleNamespace(
        boundary_pre_from_prev=True,
        hc_stats_stream=fake_stream,
        hc_cfg=object(),
        attn_hc=object(),
        self_attn=SimpleNamespace(accepts_mxfp8_swizzled_input=lambda: False),
    )
    spec = SimpleNamespace(layer=layer, attention=True, completing_fusions=())
    call = bnd.HcReadCall(spec, batch=object(), call=object())
    precomputed_stats = ("pre", "post", "comb")
    residual = mhc.HcState(torch.zeros((4, 4, 16)), stats=precomputed_stats)

    forked = []
    with (
        patch.object(mhc, "use_stats_stream", return_value=True),
        patch.object(mhc, "fork_stats_stream", side_effect=lambda s: forked.append(s)),
        patch.object(mhc, "combine", return_value=torch.zeros((4, 16))),
    ):
        _, read_state = call.read(residual, norm=None)
    assert forked == [None]
    assert read_state.stats_stream is None
    assert read_state.stats == precomputed_stats
