# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Speculative decode CUDA-graph tiers: every 2 sequences up to 64, so the tier
pads the busiest DP rank (which every rank's graph follows) by at most one
sequence there.

Needs the engine (``decoupled_engine``); skips without it.
"""
import bisect
from types import SimpleNamespace

import pytest

pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.arg_groups import cuda_graph_hook as hook  # noqa: E402


def _tiers(monkeypatch, max_bs, speculative_algorithm="DSPARK", disable_padding=False):
    cfg = SimpleNamespace(
        disable_cuda_graph_padding=disable_padding,
        speculative_algorithm=speculative_algorithm,
    )
    monkeypatch.setattr(hook, "resolving_view", lambda _: cfg)
    return hook.generate_decode_cuda_graph_batch_sizes(None, max_bs)


def test_spec_tiers_pad_at_most_one_sequence_up_to_64(monkeypatch):
    tiers = _tiers(monkeypatch, 128)
    assert tiers == sorted(set(tiers))
    for bs in range(1, 65):
        tier = tiers[bisect.bisect_left(tiers, bs)]
        assert tier - bs <= 1, (bs, tier)
    # Above 64 the tiers keep their step of 8 sequences up to max_bs.
    assert [t for t in tiers if t > 64] == list(range(72, 129, 8))


def test_spec_tiers_stop_at_max_bs(monkeypatch):
    assert _tiers(monkeypatch, 48) == list(range(1, 9)) + list(range(10, 49, 2))
    assert _tiers(monkeypatch, 33)[-2:] == [32, 33]


def test_non_spec_and_unpadded_lists_are_unchanged(monkeypatch):
    assert _tiers(monkeypatch, 64, speculative_algorithm=None) == [1, 2, 4, 8, 12] + list(range(16, 65, 8))
    assert _tiers(monkeypatch, 20, disable_padding=True) == list(range(1, 21))
