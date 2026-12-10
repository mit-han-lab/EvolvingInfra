# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Opt-in chunk-share admission fast-skip (SGLANG_OPT_PREFILL_CHUNK_SHARE_FAST_SKIP).

During FCFS chunk-sharing scans (SGLANG_PREFILL_CHUNK_SHARE > 0), waiting requests that
exceed adder.rem_chunk_tokens are skipped on every chunk pass. With
SGLANG_OPT_PREFILL_CHUNK_SHARE_FAST_SKIP=1, requests already matched at the current
UnifiedRadixCache.insert_epoch whose cached prefix cannot make them fit skip redundant
init_next_round_input() radix-tree lookups, while immediately re-matching whenever
insert_epoch advances, rem_chunk_tokens grows enough to fit, or the active chunk finishes.
"""
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.environ import envs  # noqa: E402
from decoupled_engine.srt.managers.schedule_policy import (  # noqa: E402
    AddReqResult,
    CacheAgnosticPolicy,
    SchedulePolicy,
)
from decoupled_engine.srt.managers.scheduler import Scheduler  # noqa: E402

PAGE = 256
BUDGET = 8192


class _FakeTreeCache:
    def __init__(self):
        self.insert_epoch = 0
        self.buffer_pipeline = None
        self.storage_prefetch_retries = None
        self.disable = False

    def has_ongoing_prefetch(self, handle):
        return False


class _FakeReq:
    def __init__(self, rid, total_len, prefix_len=0, host_hit=0):
        self.rid = rid
        self.cache_request_handle = rid
        self.origin_input_ids = [1] * total_len
        self.full_untruncated_fill_ids = None
        self.output_ids = []
        self.prefix_len = 0
        self.host_hit_length = 0
        self.storage_hit_length = 0
        self.num_matched_prefix_tokens = 0
        self.chunk_share_matched = False
        self.chunk_share_left = None
        self.inflight_middle_chunks = 0
        self.multimodal_inputs = None
        self.is_retracted = False
        self.token_indices_to_pool = None
        self.beam_group = None
        self.lora_id = None
        self.kv = SimpleNamespace(holds_kv=False, holds_mamba=False)
        self.time_stats = SimpleNamespace(set_forward_entry_time=lambda *a, **k: None)
        self._target_prefix = prefix_len
        self._target_host_hit = host_hit
        self.init_calls = 0

    def init_next_round_input(self, tree_cache=None, cow_mamba=None):
        self.init_calls += 1
        self.full_untruncated_fill_ids = list(self.origin_input_ids)
        if tree_cache is not None:
            self.prefix_len = self._target_prefix
            self.host_hit_length = self._target_host_hit
            self.num_matched_prefix_tokens = self.prefix_len + self.host_hit_length


class _FakeAdder:
    def __init__(self, rem_chunk_tokens, chunked_still_active=True):
        self.rem_chunk_tokens = rem_chunk_tokens
        self.can_run_list = []
        self.preempt_list = []
        self.load_back_stats = {}
        self.new_chunked_req = None
        self.chunked_req_limit = None
        self.added_reqs = []
        self._chunked_still_active = chunked_still_active

    def budget_state(self):
        return AddReqResult.CONTINUE if self.rem_chunk_tokens > 0 else AddReqResult.OTHER

    def add_chunked_req(self, req):
        self.can_run_list.append(req)
        return req if self._chunked_still_active else None

    def add_one_req(self, req, **_kwargs):
        uncached = len(req.full_untruncated_fill_ids) - req.prefix_len - req.host_hit_length
        if uncached <= self.rem_chunk_tokens:
            self.rem_chunk_tokens -= uncached
            self.can_run_list.append(req)
            self.added_reqs.append(req.rid)
            return AddReqResult.CONTINUE
        return AddReqResult.NO_SPACE


def _make_scheduler(tree_cache, waiting_queue, chunked_req, rem_chunk_tokens, *, chunked_still_active=True):
    sched = Scheduler.__new__(Scheduler)
    sched.page_size = PAGE
    sched.tree_cache = tree_cache
    sched.waiting_queue = waiting_queue
    sched.chunked_req = chunked_req
    sched.grammar_manager = SimpleNamespace(has_waiting_grammars=lambda: False)
    sched.is_hybrid_swa = False
    sched.load_back_admission_stats = {}
    sched.model_config = None
    sched.enable_overlap = True
    sched.spec_algorithm = None
    sched.enable_priority_preemption = False
    sched.min_free_slots_delayer = None
    sched.dynamic_chunk_sizer = None
    sched.chunked_prefill_size = BUDGET
    sched.max_prefill_tokens = BUDGET
    sched.max_prefill_bs = 64
    sched.max_running_requests = 256
    sched.is_mixed_chunk = False
    sched.enable_lora = False
    sched.lora_drainer = None
    sched.enable_hicache_storage = False
    sched.enable_lmcache = False
    sched.truncation_align_size = 1
    sched.priority_scheduling_preemption_threshold = 0
    sched.dllm_config = None
    sched.disagg_prefill_inflight_queue = []
    sched.import_queue = None
    sched.req_to_token_pool = SimpleNamespace(mamba_allocator=None)
    sched.token_to_kv_pool_allocator = SimpleNamespace()
    sched.new_token_ratio_tracker = SimpleNamespace(current=0.7)
    sched.processed_tokens_counter = 0
    sched.tp_worker = SimpleNamespace(model_runner=SimpleNamespace(attn_backend=SimpleNamespace()))
    sched.get_num_allocatable_reqs = lambda *a, **k: 64
    sched.symmetric_has_leased_pages = lambda: False
    sched._revert_unadded_mamba = lambda req, adder: None

    policy = object.__new__(SchedulePolicy)
    policy.policy = CacheAgnosticPolicy.FCFS
    policy.tree_cache = tree_cache
    policy.calc_priority = lambda *a, **k: None
    policy.shortest_prefill_chunk_limit = lambda *a, **k: None
    sched.policy = policy

    adder_holder = {}

    def make_adder(*_a, **_k):
        adder = _FakeAdder(rem_chunk_tokens, chunked_still_active=chunked_still_active)
        adder_holder["adder"] = adder
        return adder

    sched.get_prefill_adder_class = lambda: make_adder
    return sched, adder_holder


def _run_prefill_scan(sched, monkeypatch):
    import decoupled_engine.srt.managers.scheduler as sched_mod

    monkeypatch.setattr(
        sched_mod, "get_schedule", lambda: SimpleNamespace(prefill_max_requests=0)
    )
    running = SimpleNamespace(reqs=[], batch_is_full=False, is_empty=lambda: True)
    # Stop cleanly once ScheduleBatch.init_new is reached after the scan loop.
    admitted = {}

    class _Done(Exception):
        pass

    def _capture_batch(reqs, *a, **k):
        admitted["reqs"] = [r.rid for r in reqs]
        raise _Done()

    monkeypatch.setattr(sched_mod.ScheduleBatch, "init_new", staticmethod(_capture_batch))
    try:
        sched._get_new_batch_prefill_raw(None, running)
    except _Done:
        pass
    return admitted.get("reqs", [])


def test_flag_defaults_off(monkeypatch):
    monkeypatch.delenv("SGLANG_OPT_PREFILL_CHUNK_SHARE_FAST_SKIP", raising=False)
    assert envs.SGLANG_OPT_PREFILL_CHUNK_SHARE_FAST_SKIP.get() is False


def test_fast_skip_avoids_redundant_radix_matches_until_epoch_or_budget_changes(monkeypatch):
    monkeypatch.setenv("SGLANG_PREFILL_CHUNK_SHARE", "0.5")
    monkeypatch.setenv("SGLANG_OPT_PREFILL_CHUNK_SHARE_FAST_SKIP", "1")
    tree = _FakeTreeCache()
    chunked = _FakeReq("chunk", 65536, prefix_len=8192)
    chunked.full_untruncated_fill_ids = [1] * 65536
    chunked.prefix_len = 8192
    long_waiter = _FakeReq("long", 30000, prefix_len=10000)  # 20,000 uncached > 4,096
    short_waiter = _FakeReq("short", 12000, prefix_len=10000)  # 2,000 uncached <= 4,096
    sched, _ = _make_scheduler(tree, [long_waiter, short_waiter], chunked, rem_chunk_tokens=4096)

    # Pass 1: _match_for_chunk_share matches long_waiter once and stamps insert_epoch=0;
    # the admission loop fast-skips long_waiter without a second init_next_round_input,
    # and matches + admits short_waiter.
    admitted = _run_prefill_scan(sched, monkeypatch)
    assert admitted == ["chunk", "short"]
    assert long_waiter.init_calls == 1
    assert short_waiter.init_calls == 2  # probe + admission match

    # Pass 2 (same insert_epoch=0, another short waiter behind long_waiter):
    # long_waiter is fast-skipped with ZERO new init_next_round_input calls.
    short_waiter2 = _FakeReq("short2", 11000, prefix_len=10000)
    sched.waiting_queue = [long_waiter, short_waiter2]
    admitted = _run_prefill_scan(sched, monkeypatch)
    assert admitted == ["chunk", "short2"]
    assert long_waiter.init_calls == 1

    # Pass 3 (insert_epoch advances -> tree now caches 28,000 of long_waiter, leaving 2,000):
    # fast-skip MUST invalidate, re-match long_waiter, and admit it!
    tree.insert_epoch += 1
    long_waiter._target_prefix = 28000
    sched.waiting_queue = [long_waiter]
    admitted = _run_prefill_scan(sched, monkeypatch)
    assert admitted == ["chunk", "long"]
    assert long_waiter.init_calls == 2


def test_default_off_rematches_every_pass(monkeypatch):
    monkeypatch.setenv("SGLANG_PREFILL_CHUNK_SHARE", "0.5")
    monkeypatch.delenv("SGLANG_OPT_PREFILL_CHUNK_SHARE_FAST_SKIP", raising=False)
    tree = _FakeTreeCache()
    chunked = _FakeReq("chunk", 65536, prefix_len=8192)
    chunked.full_untruncated_fill_ids = [1] * 65536
    chunked.prefix_len = 8192
    long_waiter = _FakeReq("long", 30000, prefix_len=10000)
    short_waiter = _FakeReq("short", 12000, prefix_len=10000)
    sched, _ = _make_scheduler(tree, [long_waiter, short_waiter], chunked, rem_chunk_tokens=4096)

    _run_prefill_scan(sched, monkeypatch)
    assert long_waiter.init_calls == 2  # probe + scan
    sched.waiting_queue = [long_waiter, _FakeReq("short2", 11000, prefix_len=10000)]
    _run_prefill_scan(sched, monkeypatch)
    assert long_waiter.init_calls == 3  # matched again on pass 2
