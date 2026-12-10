# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""A decode worker releases its finished requests at the loop's next flush, a budget per pass.

A finished request's release checkpoints its prompt into the radix tree (insert, KV events, write-through backup)
and frees its pages: ~100 K tokens and several ms on a decode rank that imports whole prompts. Result processing
ran it between the wait for the forward and the next launch, so that launch slipped, and with the DP ranks in
lockstep every rank waited for it at the next Mega MoE. With SGLANG_FINISH_RELEASE_TOKENS_PER_PASS it runs at the
next flush (right after a launch), at most that many prompt tokens a flush, and its writes go out with the flush
after.

Needs the engine (``decoupled_engine``); CPU only: the result processor's finish path and the loop's deferred write
submit, with a recording release in place of ``release_kv_cache``.
"""
from types import SimpleNamespace

import pytest

from decoupled_engine.srt.managers.scheduler_components import batch_result_processor as brp
from decoupled_engine.srt.managers.scheduler_components.deferred_write_submit import DeferredWriteSubmit

try:
    from decoupled_engine.srt.managers.scheduler_components.finish_release_queue import FinishReleaseQueue
except ImportError:  # before the change: every finish releases inside result processing
    FinishReleaseQueue = None

K = 1024


class _Processor(brp.SchedulerBatchResultProcessor):
    """The result processor's finish path alone; the per-feature collectors are no-ops."""

    def _mamba_prefix_cache_update(self, *args, **kwargs):
        pass

    def _maybe_collect_routed_experts(self, req):
        pass

    def _maybe_collect_indexer_topk(self, req):
        pass

    def _maybe_collect_customized_info(self, *args):
        pass


class _Allocator:
    def __init__(self):
        self.groups = []

    def free_group_begin(self):
        self.groups.append("begin")

    def free_group_end(self):
        self.groups.append("end")


def _req(rid, prompt_tokens):
    return SimpleNamespace(
        rid=rid,
        finished=lambda: True,
        finished_reason=None,
        multimodal_inputs=None,
        session=None,
        time_stats=SimpleNamespace(set_completion_time=lambda: None),
        owned_kv_len=lambda: prompt_tokens,
        kv=SimpleNamespace(cache_protected_len=0),
    )


class _Rig:
    """A decode scheduler's result processor and overlap-loop flush around one controller and tree."""

    def __init__(self, monkeypatch, tokens_per_pass=128 * K, loop=True):
        monkeypatch.setenv("SGLANG_PREFILL_DEFER_WRITE_SUBMIT", "1")
        exec_cfg = SimpleNamespace(mamba=SimpleNamespace(enable_mamba_extra_buffer_lazy=False))
        disagg_cfg = SimpleNamespace(disaggregation_decode_enable_offload_kvcache=False)
        monkeypatch.setattr(brp, "get_exec", lambda: exec_cfg)
        monkeypatch.setattr(brp, "get_disagg", lambda: disagg_cfg)
        monkeypatch.setattr(brp, "get_memory", lambda: SimpleNamespace(enable_hisparse=False))
        self.cc = SimpleNamespace(write_queue=[], defer_start_writing=False, write_policy="write_through")
        self.tree = SimpleNamespace(cache_controller=self.cc, _swa_window=False)
        self.allocator = _Allocator()
        # (rid, where): "result" inside result processing, "flush" inside a flush; and whether writes were held.
        self.released = []
        self.in_result = False
        monkeypatch.setattr(brp, "release_kv_cache", self._release)
        self.processor = object.__new__(_Processor)
        fields = dict(
            tree_cache=self.tree,
            token_to_kv_pool_allocator=self.allocator,
            draft_worker=None,
            model_worker=SimpleNamespace(),
            hisparse_coordinator=None,
            decode_offload_manager=None,
        )
        if FinishReleaseQueue is not None:
            fields["finish_releases"] = FinishReleaseQueue(
                self.tree, self.allocator, tokens_per_pass, release=self._release
            )
        for name, value in fields.items():
            object.__setattr__(self.processor, name, value)
        scheduler = SimpleNamespace(tree_cache=self.tree, ps=SimpleNamespace(tp_rank=0), tp_cpu_group=None)
        scheduler.batch_result_processor = self.processor
        # The previous forward's result, still queued at a flush after a launch: running while gpu_busy.
        self.gpu_busy = True
        done = SimpleNamespace(query=lambda: not self.gpu_busy)
        scheduler.result_queue = [(None, SimpleNamespace(copy_done=done))]
        self.scheduler = scheduler
        self.dws = DeferredWriteSubmit.for_loop(scheduler, "overlap") if loop else None
        # Optional: a clock each release advances by release_ms (the post-launch budget's clock in a test).
        self.clock = None
        self.release_ms = 0.0

    def _release(self, req, tree_cache, *, checkpoint):
        assert tree_cache is self.tree and checkpoint is True
        self.released.append((req.rid, "result" if self.in_result else "flush", self.cc.defer_start_writing))
        if self.clock is not None:
            self.clock.t += self.release_ms / 1e3

    def finish(self, *reqs):
        """One result processing in which these requests finish."""
        batch = SimpleNamespace(mamba_track_mask_cpu=None)
        result = SimpleNamespace(num_correct_drafts_per_req_cpu=None)
        self.in_result = True
        try:
            for i, req in enumerate(reqs):
                self.processor._handle_finish_state_updated_req(req, batch, result, i, None)
        finally:
            self.in_result = False

    def rids(self):
        return [rid for rid, _, _ in self.released]


def test_a_finished_request_is_released_at_the_next_flush_not_in_result_processing(monkeypatch):
    rig = _Rig(monkeypatch)
    rig.finish(_req("a", 109 * K))
    assert rig.released == [], (
        "the finished request's release (tree checkpoint, KV events, write-through backup, frees) ran inside result "
        "processing: on the scheduler thread between the wait for the forward and the next launch"
    )
    rig.dws.flush()
    # Released in the flush, with the writes its checkpoint queues held for the next flush, in one free group.
    assert rig.released == [("a", "flush", True)]
    assert rig.cc.defer_start_writing is False
    assert rig.allocator.groups == ["begin", "end"]
    assert len(rig.processor.finish_releases) == 0


def test_a_flush_releases_its_budget_and_carries_the_rest_over(monkeypatch):
    rig = _Rig(monkeypatch, tokens_per_pass=128 * K)
    rig.finish(_req("a", 109 * K), _req("b", 330 * K), _req("c", 20 * K), _req("d", 100 * K), _req("e", 10 * K))
    per_flush = []
    for _ in range(4):
        before = len(rig.released)
        rig.dws.flush()
        per_flush.append(rig.rids()[before:])
    # At most the budget a flush, at least one request (b alone exceeds it), oldest first.
    assert per_flush == [["a"], ["b"], ["c", "d"], ["e"]], (
        f"{per_flush}: several long prompts finished in one step must spread over the following flushes"
    )


def test_a_flush_after_an_early_result_releases_only_what_was_queued_before_its_launch(monkeypatch):
    rig = _Rig(monkeypatch)
    rig.finish(_req("a", 8 * K))
    rig.dws.mark_pre_launch()
    rig.finish(_req("b", 8 * K))  # the gate-pending reorder processed the previous result before the launch
    rig.dws.flush(after_early_result=True)
    # As on a rank that processes that result after the launch: b waits for the next flush.
    assert rig.rids() == ["a"]
    rig.dws.flush()
    assert rig.rids() == ["a", "b"]


def test_a_backlog_above_its_bound_goes_at_once(monkeypatch):
    rig = _Rig(monkeypatch, tokens_per_pass=128 * K)
    rig.finish(*[_req(str(i), 128 * K) for i in range(17)])
    rig.dws.flush()
    assert [where for _, where, _ in rig.released] == ["flush"] * 17


def _launch_and_flush(rig):
    rig.dws.mark_pre_launch()
    rig.dws.flush()


def test_a_rank_behind_its_gpu_keeps_its_releases_for_a_flush_with_slack(monkeypatch):
    monkeypatch.setenv("SGLANG_FLUSH_SLACK_MAX_HOLD", "8")
    rig = _Rig(monkeypatch)
    rig.finish(_req("a", 109 * K))
    rig.gpu_busy = False  # the forward the loop processes next has finished: this rank is behind its GPU
    _launch_and_flush(rig)
    assert rig.released == [], (
        "a rank behind its GPU released a finished request at the flush after its launch: the release delays its "
        "next launch"
    )
    rig.gpu_busy = True
    _launch_and_flush(rig)
    assert rig.rids() == ["a"]


def test_a_release_waits_for_slack_at_most_max_hold_flushes(monkeypatch):
    monkeypatch.setenv("SGLANG_FLUSH_SLACK_MAX_HOLD", "2")
    rig = _Rig(monkeypatch)
    rig.finish(_req("a", 109 * K))
    rig.gpu_busy = False
    _launch_and_flush(rig)
    _launch_and_flush(rig)
    assert rig.released == []
    _launch_and_flush(rig)  # passed over twice: released without slack
    assert rig.rids() == ["a"]
    # A flush without a launch before it (an idle pass) needs no slack.
    rig.finish(_req("b", 8 * K))
    rig.dws.flush()
    assert rig.rids() == ["a", "b"]


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_a_release_does_not_follow_the_walk_s_admission_past_the_post_launch_budget(monkeypatch):
    monkeypatch.setenv("SGLANG_FLUSH_SLACK_MAX_HOLD", "8")
    monkeypatch.setenv("SGLANG_POST_LAUNCH_BUDGET_MS", "3")
    rig = _Rig(monkeypatch)
    budget = getattr(rig.scheduler, "post_launch_budget", None)
    clock = _Clock()
    if budget is not None:
        budget.clock = clock
    rig.clock, rig.release_ms = clock, 4.0
    rig.finish(_req("a", 100 * K))
    _launch_and_flush(rig)  # alone after its launch: released (4 ms, larger than the budget)
    assert rig.rids() == ["a"]
    rig.finish(_req("b", 100 * K))
    rig.dws.mark_pre_launch()
    if budget is not None:
        # The walk after this launch admitted an import first, in 2.5 ms.
        budget.open()
        clock.t += 0.0025
        budget.ran("walk", 0.0025)
    rig.dws.flush()
    assert rig.rids() == ["a"], (
        "a ~4 ms release ran right after the walk's 2.5 ms admission in the same post-launch window: together they "
        "outlast the 3 ms budget, and the rank launches its next step late"
    )
    rig.dws.hold()
    _launch_and_flush(rig)  # the next pass, nothing before it: released
    assert rig.rids() == ["a", "b"]


def test_without_a_loop_that_flushes_a_finish_releases_at_once(monkeypatch):
    if FinishReleaseQueue is None:
        pytest.skip("no deferral before the change")
    rig = _Rig(monkeypatch, loop=False)
    rig.finish(_req("a", 109 * K))
    assert rig.released == [("a", "result", False)]
