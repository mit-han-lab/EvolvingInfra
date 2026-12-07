# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""A symmetric reader bounds its import admission work per pass.

On a DP-attention decode worker every rank's GPU waits at the step's first Mega MoE for the last rank to launch,
and the last rank is the one admitting an import. An import whose pages the pool does not have free evicts
radix-cache leaves inside its own admission pass (``ImportQueue._prealloc``): LRU leaves, their KV events and their
page frees, the most variable part of that pass. With SGLANG_SYMMETRIC_IMPORT_HEADROOM_TOKENS a pass without import
work evicts toward a free-page target within a time budget, and the import's own pass finds its pages free. Imports
also arrive in bursts; with SGLANG_SYMMETRIC_IMPORT_ADMITS_PER_PASS a burst is admitted one import per pass.

Needs the engine (``decoupled_engine``); CPU only: real paged pools and a real radix tree.
"""
from array import array
from pathlib import Path
import sys
from types import SimpleNamespace

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from decoupled_engine.srt.disaggregation.symmetric.import_queue import ImportEntry, ImportQueue
from decoupled_engine.srt.disaggregation.symmetric.scheduler_mixin import SchedulerSymmetricMixin
from decoupled_engine.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from decoupled_engine.srt.mem_cache.cache_init_params import CacheInitParams
from decoupled_engine.srt.mem_cache.memory_pool import ReqToTokenPool
from decoupled_engine.srt.mem_cache.radix_cache import RadixKey
from decoupled_engine.srt.mem_cache.unified_cache.components import ComponentType
from decoupled_engine.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from _fixtures.unified_allocator_fixtures import build_swa_pool, setup_allocator_context

PAGE = 4
PAGES = 100  # per pool (build_swa_pool)
LEAVES = 96  # cached one-page prompts; 4 pages stay free


def _key(i):
    return RadixKey(array("q", range(i * 1000, i * 1000 + PAGE)))


def _cached_pools():
    """A reader whose pools are full of cached prompts: LEAVES one-page leaves, inserted oldest first."""
    setup_allocator_context()
    allocator = build_swa_pool(page_size=PAGE, lazy=False)
    cache = UnifiedRadixCache(
        CacheInitParams(
            disable=False,
            enable_session_radix_cache=False,
            req_to_token_pool=ReqToTokenPool(
                size=4, max_context_len=256 * PAGE, device="cpu", enable_memory_saver=False
            ),
            token_to_kv_pool_allocator=allocator,
            page_size=PAGE,
            sliding_window_size=128 * PAGE,
            tree_components=(ComponentType.FULL, ComponentType.SWA),
        )
    )
    slots = allocator.alloc(LEAVES * PAGE)
    assert slots is not None
    leaves = []
    for i in range(LEAVES):
        value = slots[i * PAGE : (i + 1) * PAGE]
        cache.insert(InsertParams(key=_key(i), value=value))
        leaves.append(value)
    return allocator, cache, leaves


def _queue(allocator, cache):
    # Headroom settings are set as attributes, so the same tests run on a base without them.
    return ImportQueue(
        None,
        num_active_reqs=lambda: 0,
        stream_output=lambda reqs, return_logprob: None,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=allocator,
        tree_cache=cache,
        metadata_buffers=None,
        req_to_metadata_buffer_idx_allocator=None,
        num_reserved_decode_tokens=0,
        max_total_num_tokens=PAGES * PAGE,
        page_size=PAGE,
        sliding_window_size=2 * PAGE,
        prefix_reuse=True,
    )


def _free(queue):
    """The free FULL tokens _prealloc's eviction check reads (SWA-tail import: the FULL pool)."""
    alloc = queue.token_to_kv_pool_allocator
    return alloc.full_available_size() if queue.swa_tail_import else alloc.available_size()


def _cached(cache, i):
    return cache.match_prefix(MatchPrefixParams(key=_key(i))).device_prefix_len == PAGE


def test_an_import_finds_its_pages_free_in_its_own_pass():
    allocator, cache, _ = _cached_pools()
    queue = _queue(allocator, cache)
    queue.headroom_tokens = 40 * PAGE
    queue.headroom_budget_s = 10.0
    required = 30 * PAGE  # the next import's pages
    assert _free(queue) < required
    # Pass k: this rank admits and merges no import.
    top_up = getattr(queue, "top_up_headroom", None)
    if top_up is not None:
        top_up()
    # Pass k+1, the import's own pass: _prealloc evicts only what the free pages lack.
    assert _free(queue) >= required, (
        f"the import's own pass would evict {required - _free(queue)} tokens of radix-cache leaves "
        "while the other ranks wait for its launch"
    )


def test_a_top_up_evicts_lru_leaves_to_the_target_without_double_free_or_leak():
    allocator, cache, leaves = _cached_pools()
    queue = _queue(allocator, cache)
    queue.headroom_tokens = 40 * PAGE
    queue.headroom_budget_s = 10.0
    allocatable = allocator.available_size()
    evicted = queue.top_up_headroom()
    # Exactly the shortfall, in one-page leaves: 36 more pages than the 4 free ones.
    assert evicted == 36 * PAGE
    assert _free(queue) == 40 * PAGE
    assert queue._headroom_shortfall() == (0, 0)
    kept = [i for i in range(LEAVES) if _cached(cache, i)]
    assert len(kept) == LEAVES - 36
    assert all(_cached(cache, i) for i in range(LEAVES // 2, LEAVES)), "the newest prompts stay cached"
    # No page lost: what the evicted leaves held is allocatable now.
    assert allocator.available_size() == allocatable + (LEAVES - len(kept)) * PAGE
    # No page freed twice: all of it allocates at once, distinct slots, none a cached leaf's.
    got = allocator.alloc(allocator.available_size())
    assert got is not None
    got = got.tolist()
    assert len(got) == len(set(got)) == allocatable + 36 * PAGE
    held = {s for i in kept for s in leaves[i].tolist()}
    assert held.isdisjoint(got)


def test_a_pass_with_import_work_does_not_top_up():
    allocator, cache, _ = _cached_pools()
    queue = _queue(allocator, cache)
    queue.headroom_tokens = 40 * PAGE
    queue.headroom_budget_s = 10.0
    before = _free(queue)
    queue._admission_work = 1  # this pass ran _prealloc
    assert queue.top_up_headroom() == 0
    queue.end_pass()
    assert queue.top_up_headroom(busy=True) == 0  # this pass merged a ready import
    queue.end_pass()
    assert _free(queue) == before
    assert queue.stats_headroom_skipped == 2
    assert queue.top_up_headroom() == 36 * PAGE  # a pass without import work


def test_a_top_up_stops_at_its_time_budget_after_one_leaf():
    allocator, cache, _ = _cached_pools()
    queue = _queue(allocator, cache)
    queue.headroom_tokens = 8 * PAGE
    queue.headroom_budget_s = 0.0
    for n in range(1, 5):
        assert queue.top_up_headroom() == PAGE
        assert _free(queue) == (4 + n) * PAGE
    assert queue.top_up_headroom() == 0  # target met


def test_a_cache_without_bounded_eviction_turns_the_headroom_off():
    allocator, cache, _ = _cached_pools()
    queue = _queue(allocator, cache)
    queue.headroom_tokens = 40 * PAGE

    def unbounded(params, *, allocation_reclaim_satisfied=None):
        raise NotImplementedError("This cache does not support joint reclaim")

    queue.tree_cache = SimpleNamespace(evict_for_alloc=unbounded, disable=False)
    assert queue.top_up_headroom() == 0
    assert not queue.headroom_on()


def test_off_by_default_evicts_nothing():
    allocator, cache, _ = _cached_pools()
    queue = _queue(allocator, cache)
    before = _free(queue)
    assert not queue.headroom_on()
    assert queue.top_up_headroom() == 0
    assert _free(queue) == before


def _scheduler(queue, ready):
    calls = []
    sched = SimpleNamespace(
        export_table=SimpleNamespace(poll_released=lambda: [], begin_waiting=lambda: []),
        chunked_req=None,
        req_to_token_pool=SimpleNamespace(size=8),
        max_running_requests=8,
        import_queue=queue,
        _symmetric_merge_prebuilt=lambda reqs, batch: calls.append(("merge", len(reqs))) or batch,
    )
    queue.pop_ready = lambda max_ready: (ready, [])
    queue.admit_pending = lambda: calls.append("admit")
    queue.top_up_headroom = lambda busy=False: calls.append(("top_up", busy))
    queue.end_pass = lambda: calls.append("end_pass")
    return sched, calls


def test_the_pre_schedule_tops_up_after_admission_and_marks_a_merge_pass_busy():
    batch = SimpleNamespace(batch_size=lambda: 0, reqs=[])
    for ready, busy in (([], False), ([object()], True)):
        queue = SimpleNamespace(defer_admission=False, headroom_on=lambda: True)
        sched, calls = _scheduler(queue, ready)
        SchedulerSymmetricMixin.symmetric_pre_schedule(sched, batch)
        assert calls[-3:] == ["admit", ("top_up", busy), "end_pass"]
    queue = SimpleNamespace(defer_admission=False, headroom_on=lambda: False)
    sched, calls = _scheduler(queue, [])
    SchedulerSymmetricMixin.symmetric_pre_schedule(sched, batch)
    assert calls == ["admit", "end_pass"]


def _burst(n, *, per_pass):
    """A reader queue with n imports pending whose admission always fits; _prealloc counts as the real one does."""
    allocator, cache, _ = _cached_pools()
    queue = _queue(allocator, cache)
    queue.admits_per_pass = per_pass
    begun = []
    queue.reader_plane = SimpleNamespace(begin_import=lambda mark, rid, pages_fn: begun.append(rid))
    queue._can_admit = lambda req: True
    queue._dst_pages_fn = lambda req: None

    def prealloc(req):
        queue._admission_work += 1
        return 0

    queue._prealloc = prealloc
    for i in range(n):
        req = SimpleNamespace(rid=f"r{i}", import_mark=SimpleNamespace(transfer_id=i))
        queue.pending.append(ImportEntry(req=req, transfer_id=i, added_at=0.0))
    return queue, begun


def test_a_burst_of_imports_is_admitted_one_per_pass_in_order():
    queue, begun = _burst(3, per_pass=1)
    # Pass 1: one admitted at arrival; the pre-schedule walk of the same pass stops at the cap.
    assert queue.admit_pending() == 1
    assert queue.admit_pending() == 0
    queue.end_pass()
    assert queue.admit_pending() == 1  # pass 2
    queue.end_pass()
    assert queue.admit_pending() == 1  # pass 3
    assert begun == ["r0", "r1", "r2"]
    # Walks stopped at the cap: after r0, the pre-schedule walk of pass 1, after r1.
    assert not queue.pending and queue.stats_admits_deferred == 3


def test_without_a_cap_a_burst_is_admitted_in_one_pass():
    queue, begun = _burst(3, per_pass=0)
    assert queue.admit_pending() == 3
    assert begun == ["r0", "r1", "r2"]


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def _budget(ms, *, ahead, max_hold, clock):
    """The loop's post-launch budget (None before SGLANG_POST_LAUNCH_BUDGET_MS existed)."""
    try:
        from decoupled_engine.srt.managers.scheduler_components.post_launch_budget import PostLaunchBudget
    except ImportError:
        return None
    return PostLaunchBudget(ms, lambda: ahead, max_hold, clock=clock)


class _Loop:
    """The overlap loop's passes around a reader queue: the walk right after each launch (SGLANG_SYMMETRIC_ADMIT_
    AFTER_LAUNCH), with the post-launch budget its deferred write submit owns."""

    def __init__(self, queue, budget):
        from decoupled_engine.srt.disaggregation.symmetric.admit_after_launch import SymmetricAdmitAfterLaunch

        self.queue, self.budget = queue, budget
        self.batch = SimpleNamespace(reqs=[])
        self.sched = SimpleNamespace(
            last_batch=self.batch,
            result_queue=[object()],
            running_batch=self.batch,
            chunked_req=None,
            post_launch_budget=budget,
        )
        self.walker = SymmetricAdmitAfterLaunch(self.sched, queue)

    def one_pass(self):
        self.queue.end_pass()  # the pass's pre-schedule
        if self.budget is not None:
            self.budget.arm()  # mark_pre_launch
        self.walker.before_launch(self.sched, self.batch, False)
        self.walker.after_launch(self.sched, self.batch, False)
        if self.budget is not None:
            self.budget.disarm()  # the hold after the WAR barrier


def _timed_burst(n, *, admit_ms, clock):
    queue, begun = _burst(n, per_pass=1)
    prealloc = queue._prealloc

    def timed(req):
        clock.t += admit_ms / 1e3
        return prealloc(req)

    queue._prealloc = timed
    return queue, begun


def test_a_rank_ahead_of_its_gpu_admits_past_the_cap_within_the_post_launch_budget():
    clock = _Clock()
    queue, begun = _timed_burst(3, admit_ms=2.0, clock=clock)
    budget = _budget(5.0, ahead=True, max_hold=8, clock=clock)
    if budget is not None:
        budget.estimate_s["walk"] = 0.002
    _Loop(queue, budget).one_pass()
    # 2 ms an admission: the second ends 4 ms after the launch, inside 5 ms; a third would end at 6.
    assert begun == ["r0", "r1"], (
        f"{begun}: the walk after the launch stopped at the per-pass cap although the forward in flight still ran "
        "and the post-launch budget had room for another import; a burst waits a pass per import"
    )


def test_a_rank_behind_its_gpu_admits_only_imports_that_waited_longer_than_the_hold():
    clock = _Clock()
    queue, begun = _timed_burst(2, admit_ms=2.0, clock=clock)
    loop = _Loop(queue, _budget(3.0, ahead=False, max_hold=2, clock=clock))
    loop.one_pass()
    assert begun == [], (
        "a rank behind its GPU admitted an import that had waited one pass, right after its launch: the walk "
        "delays its next launch"
    )
    loop.one_pass()
    assert begun == []
    loop.one_pass()  # waited 3 passes, more than the hold: admitted, one a pass (the cap)
    assert begun == ["r0"]
    loop.one_pass()
    assert begun == ["r0", "r1"]


def test_prealloc_counts_the_pass_s_admission_work():
    allocator, cache, _ = _cached_pools()
    queue = _queue(allocator, cache)
    queue.req_to_token_pool = SimpleNamespace(alloc=lambda reqs: None)  # stops _prealloc right after it counted
    req = SimpleNamespace(origin_input_ids=[1] * PAGE, rid="r0")
    try:
        queue._prealloc(req)
    except AssertionError:
        pass
    assert queue._admission_work == 1
