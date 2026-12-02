# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Opt-in deferral of symmetric P-leg RELEASED export KV releases (SGLANG_OPT_DEFER_EXPORT_RELEASE).

When a P-leg finishes its peer pull, ExportTable.poll_released() invokes _symmetric_free_exported()
inside symmetric_pre_schedule() before the DP gather barrier. With SGLANG_OPT_DEFER_EXPORT_RELEASE=1
and an enabled FinishReleaseQueue, normal RELEASED exports enqueue their checkpoint/release for the
post-launch flush shadow instead of blocking pre-launch scheduling. Aborts, non-RELEASED reasons,
and active SWA branch windows always release immediately.
"""
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.disaggregation.symmetric import scheduler_mixin  # noqa: E402
from decoupled_engine.srt.disaggregation.symmetric.export_table import (  # noqa: E402
    EXPORT_TIMEOUT,
    RELEASED,
)
from decoupled_engine.srt.environ import envs  # noqa: E402
from decoupled_engine.srt.managers.schedule_batch import FINISH_ABORT  # noqa: E402
from decoupled_engine.srt.managers.scheduler_components.finish_release_queue import (  # noqa: E402
    FinishReleaseQueue,
)


class _DummyAllocator:
    def free_group_begin(self):
        pass

    def free_group_end(self):
        pass


def _make_req(*, aborted=False, swa_branch=None, protected=0, owned=8192, session=None):
    return SimpleNamespace(
        rid="req-1",
        transfer_id="xfer-1",
        is_holding_kv=True,
        finished_reason=FINISH_ABORT("cancelled") if aborted else None,
        swa_branching_seqlen=swa_branch,
        cache_protected_len=protected,
        decode_radix_cache_frozen_prompt_len=None,
        kv=SimpleNamespace(cache_protected_len=protected),
        session=session,
        owned_kv_len=lambda: owned,
    )


def _make_scheduler(released_calls, *, enabled=True, tokens_per_pass=262144):
    tree = object()
    queue = FinishReleaseQueue(
        tree,
        _DummyAllocator(),
        tokens_per_pass=tokens_per_pass,
        release=lambda req, tc, checkpoint=True: released_calls.append((req.rid, checkpoint)),
    )
    queue.enabled = enabled
    export_table = SimpleNamespace(
        drop_swa_branch_window=lambda req: None,
        swa_branch_window_open=lambda req: nullcontext(),
    )
    sched = SimpleNamespace(
        tree_cache=tree,
        export_table=export_table,
        batch_result_processor=SimpleNamespace(finish_releases=queue),
    )
    return sched, queue


def test_flag_defaults_off(monkeypatch):
    monkeypatch.delenv("SGLANG_OPT_DEFER_EXPORT_RELEASE", raising=False)
    assert envs.SGLANG_OPT_DEFER_EXPORT_RELEASE.get() is False


def test_default_off_releases_immediately(monkeypatch):
    monkeypatch.delenv("SGLANG_OPT_DEFER_EXPORT_RELEASE", raising=False)
    immediate = []
    deferred = []
    monkeypatch.setattr(
        scheduler_mixin,
        "release_kv_cache",
        lambda req, tc, checkpoint=True: immediate.append((req.rid, checkpoint)),
    )
    sched, queue = _make_scheduler(deferred)
    req = _make_req()
    scheduler_mixin.SymmetricSchedulerMixin._symmetric_free_exported(sched, req, RELEASED)
    assert immediate == [("req-1", True)]
    assert len(queue) == 0
    assert deferred == []


def test_enabled_defers_released_export_to_finish_release_queue(monkeypatch):
    monkeypatch.setenv("SGLANG_OPT_DEFER_EXPORT_RELEASE", "1")
    immediate = []
    deferred = []
    monkeypatch.setattr(
        scheduler_mixin,
        "release_kv_cache",
        lambda req, tc, checkpoint=True: immediate.append((req.rid, checkpoint)),
    )
    sched, queue = _make_scheduler(deferred)
    req = _make_req(owned=16384)
    scheduler_mixin.SymmetricSchedulerMixin._symmetric_free_exported(sched, req, RELEASED)
    assert immediate == []
    assert len(queue) == 1
    assert queue.pending_tokens == 16384
    assert queue.release() == 1
    assert deferred == [("req-1", True)]


def test_enabled_keeps_abort_timeout_and_swa_branch_immediate(monkeypatch):
    monkeypatch.setenv("SGLANG_OPT_DEFER_EXPORT_RELEASE", "1")
    immediate = []
    deferred = []
    unfinished = []
    monkeypatch.setattr(
        scheduler_mixin,
        "release_kv_cache",
        lambda req, tc, checkpoint=True: immediate.append((req.rid, checkpoint)),
    )
    monkeypatch.setattr(
        scheduler_mixin,
        "maybe_cache_unfinished_req",
        lambda req, tc: unfinished.append(req.rid),
    )
    sched, queue = _make_scheduler(deferred)

    # 1. Aborted request releases immediately without checkpoint.
    scheduler_mixin.SymmetricSchedulerMixin._symmetric_free_exported(
        sched, _make_req(aborted=True), RELEASED
    )
    # 2. Non-RELEASED export timeout releases immediately.
    scheduler_mixin.SymmetricSchedulerMixin._symmetric_free_exported(
        sched, _make_req(), EXPORT_TIMEOUT
    )
    # 3. Active SWA branch window releases immediately.
    scheduler_mixin.SymmetricSchedulerMixin._symmetric_free_exported(
        sched, _make_req(swa_branch=4096, protected=1024), RELEASED
    )
    # 4. Disabled FinishReleaseQueue falls back to immediate release.
    queue.enabled = False
    scheduler_mixin.SymmetricSchedulerMixin._symmetric_free_exported(
        sched, _make_req(), RELEASED
    )

    assert immediate == [
        ("req-1", False),
        ("req-1", True),
        ("req-1", True),
        ("req-1", True),
    ]
    assert unfinished == ["req-1"]
    assert len(queue) == 0
    assert deferred == []
