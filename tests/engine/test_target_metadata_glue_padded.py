# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Tests that target verify metadata glue routes DP-padded replays through the glue graph."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.model_executor.forward_batch_info import (  # noqa: E402
    ForwardMode,
)
from decoupled_engine.srt.model_executor.runner.decode_cuda_graph_runner import (  # noqa: E402
    DecodeCudaGraphRunner,
)


def _make_runner(*, draft: bool = False, target: bool = False, width: int = 6):
    r = DecodeCudaGraphRunner.__new__(DecodeCudaGraphRunner)
    r._draft_metadata_glue = draft
    r._target_metadata_glue = target
    r.captured_req_width = width
    return r


def test_target_metadata_glue_handles_padded_dp_replay():
    runner = _make_runner(target=True, width=6)
    fb = SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY,
        out_cache_loc=torch.zeros((35 * 6,), dtype=torch.int64),
    )
    assert runner._glues_padded_replay(fb, raw_bs=35) is True


def test_target_metadata_glue_rejects_idle_or_mismatched_shape():
    runner = _make_runner(target=True, width=6)
    fb_idle = SimpleNamespace(
        forward_mode=ForwardMode.IDLE,
        out_cache_loc=torch.zeros((6,), dtype=torch.int64),
    )
    assert runner._glues_padded_replay(fb_idle, raw_bs=1) is False
    assert runner._glues_padded_replay(fb_idle, raw_bs=0) is False

    fb_bad = SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY,
        out_cache_loc=torch.zeros((35 * 5,), dtype=torch.int64),
    )
    assert runner._glues_padded_replay(fb_bad, raw_bs=35) is False
