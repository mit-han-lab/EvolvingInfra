# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""A static split's decode worker walks its imports after the launch, without late D.

A D-leg's import admission (its pages' allocation and the start of its pull) ran at its arrival, inside the loop's
request intake, before the launch. On the V4.1 decode ranks at CC c=3072 that made the late rank in 23% of the late
steps. SGLANG_SYMMETRIC_ADMIT_AFTER_LAUNCH moves it into one walk per pass right after the launch. It needs late D on
a worker whose passes also admit P-legs. A worker that never prefills a P-leg (--disable-peer-kv) may walk after the
launch without it.

Needs the engine (``decoupled_engine``); CPU only.
"""
from types import SimpleNamespace

import pytest

from decoupled_engine.srt import runtime_context
from decoupled_engine.srt.disaggregation.symmetric import admit_after_launch as aal


def _scheduler():
    return SimpleNamespace(
        enable_pdmux=False,
        enable_overlap=True,
        enable_overlap_mlx=False,
        import_queue=SimpleNamespace(late_d=None),  # late D off
        bootstrap_prefetch_mode="off",
        enable_hierarchical_cache=True,
    )


@pytest.fixture
def decode_worker(monkeypatch):
    monkeypatch.setenv("SGLANG_HICACHE_DECODE_CLEAR_CONSUMER", "1")
    monkeypatch.delenv("SGLANG_HICACHE_PREFETCH_NEXT_BATCH", raising=False)

    def worker(disable_peer_kv):
        memory = SimpleNamespace(disable_peer_kv=disable_peer_kv)
        monkeypatch.setattr(runtime_context, "get_memory", lambda: memory)
        return _scheduler()

    return worker


def test_a_static_decode_worker_walks_after_the_launch_without_late_d(decode_worker):
    refusal = aal.startup_refusal(decode_worker(disable_peer_kv=True), pp_size=1)
    assert refusal is None, (
        f"a worker that never prefills a P-leg (--disable-peer-kv) was refused the walk after the launch: {refusal}. "
        "Its imports' admissions stay inside the request intake, before the launch"
    )


def test_a_worker_that_prefills_p_legs_still_needs_late_d(decode_worker):
    refusal = aal.startup_refusal(decode_worker(disable_peer_kv=False), pp_size=1)
    assert refusal is not None and "late D" in refusal
