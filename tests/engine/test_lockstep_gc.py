# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Tests for opt-in lockstep GC freeze/collect (SGLANG_OPT_LOCKSTEP_GC_INTERVAL)."""

import gc
from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.environ import envs  # noqa: E402
from decoupled_engine.srt.managers import scheduler as sched_mod  # noqa: E402
from decoupled_engine.srt.managers.scheduler import Scheduler  # noqa: E402


def test_lockstep_gc_flag_default_off():
    assert envs.SGLANG_OPT_LOCKSTEP_GC_INTERVAL.default == 0


def test_lockstep_gc_init_and_periodic_collect(monkeypatch):
    monkeypatch.setenv("SGLANG_OPT_LOCKSTEP_GC_INTERVAL", "5")
    monkeypatch.setattr(sched_mod, "get_parallel", lambda: SimpleNamespace(tp_rank=0))
    sched = Scheduler.__new__(Scheduler)
    sched.forward_ct = 0

    events = []
    with (
        patch.object(gc, "collect", side_effect=lambda: events.append("collect")),
        patch.object(gc, "freeze", side_effect=lambda: events.append("freeze")),
        patch.object(gc, "disable", side_effect=lambda: events.append("disable")),
    ):
        sched._init_lockstep_gc()
        assert events == ["collect", "freeze", "disable"]
        events.clear()

        for step in range(1, 11):
            sched.forward_ct = step
            sched._maybe_run_lockstep_gc()
        assert len(events) == 2


def test_lockstep_gc_disabled_when_zero(monkeypatch):
    monkeypatch.setenv("SGLANG_OPT_LOCKSTEP_GC_INTERVAL", "0")
    monkeypatch.setattr(sched_mod, "get_parallel", lambda: SimpleNamespace(tp_rank=0))
    sched = Scheduler.__new__(Scheduler)
    sched.forward_ct = 100

    with (
        patch.object(gc, "collect") as m_collect,
        patch.object(gc, "freeze") as m_freeze,
        patch.object(gc, "disable") as m_disable,
    ):
        sched._init_lockstep_gc()
        sched._maybe_run_lockstep_gc()
        m_collect.assert_not_called()
        m_freeze.assert_not_called()
        m_disable.assert_not_called()
