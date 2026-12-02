# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Tests for opt-in DP-attention DSpark sampling-accept CUDA graph
(SGLANG_OPT_DSV41_DP_SAMPLING_ACCEPT_GRAPH)."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.environ import envs  # noqa: E402
from decoupled_engine.srt.speculative.dspark_components.dspark_sampling_accept_graph import (  # noqa: E402
    DsparkSamplingAcceptGraph,
)
from decoupled_engine.srt.speculative.dspark_components.dspark_verify import (  # noqa: E402
    DsparkVerifyEpilogue,
    StaticVerifyIO,
)


class _NoOpTpSync:
    def enabled(self, site):
        del site
        return False

    def sync(self, site, tensor):
        del site
        return tensor


def test_dp_sampling_accept_graph_flag_default_off():
    assert envs.SGLANG_OPT_DSV41_DP_SAMPLING_ACCEPT_GRAPH.default is False


def test_capture_io_only_skips_greedy_accept_and_records_static_io():
    epilogue = DsparkVerifyEpilogue(
        max_bs=8,
        verify_num_draft_tokens=6,
        device=torch.device("cpu"),
        tp_sync=_NoOpTpSync(),
        capture_io_only=True,
    )
    out = SimpleNamespace(
        next_token_logits=torch.zeros((24, 32)),
        hidden_states=torch.zeros((24, 16)),
    )
    fb = SimpleNamespace(
        batch_size=4,
        input_ids=torch.zeros((24,), dtype=torch.int64),
        seq_lens=torch.ones((4,), dtype=torch.int64),
        req_pool_indices=torch.arange(4, dtype=torch.int64),
        out_cache_loc=torch.arange(24, dtype=torch.int64),
        positions=torch.arange(24, dtype=torch.int64),
    )
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.is_current_stream_capturing", return_value=True),
        patch.object(epilogue, "run_static", side_effect=AssertionError("must not run")),
    ):
        epilogue._static_epilogue(out, fb)
    assert 4 in epilogue.static_io
    assert epilogue.static_io[4].logits is out.next_token_logits


def test_sampling_accept_graph_selects_prefix_bucket_and_stages_top_k():
    epilogue = DsparkVerifyEpilogue(
        max_bs=8,
        verify_num_draft_tokens=6,
        device=torch.device("cpu"),
        tp_sync=_NoOpTpSync(),
        capture_io_only=True,
    )
    shared_logits = torch.zeros((48, 32))
    shared_hidden = torch.zeros((48, 16))
    for gbs in (4, 8):
        epilogue.static_io[gbs] = StaticVerifyIO(
            candidates=torch.zeros((gbs, 6), dtype=torch.int64),
            logits=shared_logits[: gbs * 6],
            hidden=shared_hidden[: gbs * 6],
            seq_lens=torch.ones((gbs,), dtype=torch.int64),
            req_pool_indices=torch.arange(gbs, dtype=torch.int64),
            out_cache_loc=torch.arange(gbs * 6, dtype=torch.int64),
            positions=torch.arange(gbs * 6, dtype=torch.int64),
        )
    graph = DsparkSamplingAcceptGraph(
        epilogue=epilogue,
        resolve_draft_sampler=lambda: None,
        tp_sync=_NoOpTpSync(),
        fused_argmax=False,
        block_verification=False,
        device=torch.device("cpu"),
        rejection_noise=object(),
        support_top_k=True,
        overlap_commit_kv=False,
    )
    # Local bs=3, DP-padded replayed_graph_bs=8 -> selects prefix bucket 4
    # because shared_logits/shared_hidden share base pointers across buckets.
    selected = graph._select_static_io(
        bs=3,
        target_logits=shared_logits[:18],
        target_hidden=shared_hidden[:18],
        replayed_graph_bs=8,
    )
    assert selected is not None
    assert selected[0] == 4
    staged = graph._stage_top_ks(
        bs=3,
        graph_bs=4,
        top_ks=torch.tensor([1024, 1024, 1024], dtype=torch.int32),
        uniform_top_k=1024,
        pad_val=1024,
    )
    assert staged.tolist() == [1024, 1024, 1024, 1024]
    # Repeated uniform call (bs >= 2) must hit the integer cache key without tensor comparison.
    staged2 = graph._stage_top_ks(
        bs=3,
        graph_bs=4,
        top_ks=torch.tensor([1024, 1024, 1024], dtype=torch.int32),
        uniform_top_k=1024,
        pad_val=1024,
    )
    assert staged2.tolist() == [1024, 1024, 1024, 1024]
    # Repeated non-uniform calls with multi-element tensors must refresh cleanly without raising.
    staged3 = graph._stage_top_ks(
        bs=3,
        graph_bs=4,
        top_ks=torch.tensor([64, 128, 1024], dtype=torch.int32),
        uniform_top_k=None,
        pad_val=1024,
    )
    assert staged3.tolist() == [64, 128, 1024, 1024]
    staged4 = graph._stage_top_ks(
        bs=3,
        graph_bs=4,
        top_ks=torch.tensor([32, 256, 512], dtype=torch.int32),
        uniform_top_k=None,
        pad_val=512,
    )
    assert staged4.tolist() == [32, 256, 512, 512]
