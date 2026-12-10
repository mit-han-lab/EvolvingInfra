# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""A peer pull's host pages bound when the prefetch is issued (SGLANG_PEER_PULL_ALLOC_AT_ISSUE).

The reads start right after the TP-synced LOOKUP, without waiting for the scheduler's next hit drain, and every
page bound at issue is freed exactly once, or kept by the tree when it lands, on every path:
- a miss and a hit below the threshold;
- a short hit and a full hit;
- an abort during the LOOKUP and during the reads;
- a deadline during the LOOKUP.

The controller's real prefetch, IO and sync threads and the radix cache's real issue, drain, revoke, abort and
deadline code run on CPU. They work over fake host pools, which check every free (never twice, never a page a
read is writing), and a fake peer backend, which leases on LOOKUP and counts every release. Only the tree insert
of a landing is stubbed: the landed pages stay with the tree. Needs the engine (decoupled_engine) and torch.
"""
import collections
import contextlib
import threading
import time
import types
from queue import Queue

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.mem_cache.base_prefix_cache import CacheRequestHandle  # noqa: E402
from decoupled_engine.srt.mem_cache.hicache_storage import (  # noqa: E402
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from decoupled_engine.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (  # noqa: E402
    HybridCacheController,
)
from decoupled_engine.srt.mem_cache.radix_cache import RadixKey  # noqa: E402
from decoupled_engine.srt.mem_cache.unified_cache.components import ComponentType  # noqa: E402
from decoupled_engine.srt.mem_cache.unified_radix_cache import UnifiedRadixCache  # noqa: E402
from decoupled_engine.srt.mem_cache.utils import get_storage_hash_str  # noqa: E402

PAGE = 4  # tokens per page: two read batches of 128 pages stay small
THRESHOLD = 2 * PAGE
BATCH = 128  # pages per storage read batch (STORAGE_BATCH_SIZE)
FULL, MAMBA = ComponentType.FULL, ComponentType.MAMBA
MAMBA_POOL = PoolName.MAMBA


class Pool:
    """A host pool that checks every free: never twice, never a page a read is writing."""

    def __init__(self, size):
        self.page_size = PAGE
        self.size = size
        self.free_set = set(range(size))
        self.frees = collections.Counter()
        self.reading = set()
        self.lock = threading.Lock()

    def alloc(self, n):
        with self.lock:
            if n > len(self.free_set):
                return None
            taken = sorted(self.free_set)[:n]
            self.free_set.difference_update(taken)
        return torch.tensor(taken, dtype=torch.int64)

    def free(self, indices):
        with self.lock:
            for i in indices.tolist():
                assert i not in self.free_set, f"page {i} freed twice"
                assert i not in self.reading, f"page {i} freed while a read writes it"
                self.free_set.add(i)
                self.frees[i] += 1

    def available_size(self):
        return len(self.free_set)


class HostGroup:
    """The KV host pool and one side pool (MAMBA), apart: no shared host arena."""

    def __init__(self, kv_size=2048, side_size=64):
        self.page_size = PAGE
        self.kv = Pool(kv_size)
        self.side = {MAMBA_POOL: Pool(side_size)}
        self.anchor_entry = types.SimpleNamespace(host_pool=self.kv, is_primary_index_anchor=True)
        self.entry_map = {
            name: types.SimpleNamespace(host_pool=pool, is_primary_index_anchor=False)
            for name, pool in self.side.items()
        }

    def _pool(self, pool):
        return self.kv if pool in (None, PoolName.KV) else self.side[pool]

    def alloc(self, n, pool=None):
        return self._pool(pool).alloc(n)

    def free(self, indices, pool=None):
        self._pool(pool).free(indices)

    def available_size(self, pool=None):
        return self._pool(pool).available_size()

    @contextlib.contextmanager
    def layout_lease(self):
        yield


class Backend:
    """A peer owner and its reader: a LOOKUP confirms the first `hit_pages` pages and leases them; the reads
    write the bound pages; a lease ends once (all read, reconciled to 0, or the pull terminated)."""

    supports_complete_endpoints = False

    def __init__(self, page_hashes, hit_pages, kv_pool, lookup_delay_s=0.0):
        self.index = {h: i for i, h in enumerate(page_hashes)}
        self.hit_pages = hit_pages
        self.kv_pool = kv_pool
        self.lookup_delay_s = lookup_delay_s
        self.lookup_gate = threading.Event()
        self.lookup_gate.set()
        self.lookup_started = threading.Event()
        self.second_batch_gate = threading.Event()
        self.second_batch_gate.set()
        self.reads = []
        self.leased = {}
        self.read_pages = collections.Counter()
        self.releases = collections.Counter()
        self.lock = threading.Lock()

    def batch_exists(self, hashes, extra_info=None):
        self.lookup_started.set()
        assert self.lookup_gate.wait(10)
        time.sleep(self.lookup_delay_s)
        rid = extra_info.extra_info["req_id"]
        hit = 0
        for h in hashes:
            if self.index.get(h, self.hit_pages) >= self.hit_pages:
                break
            hit += 1
        if hit:
            with self.lock:
                self.leased.setdefault(rid, None)
        return hit

    def _release(self, rid):
        with self.lock:
            if rid in self.leased and self.releases[rid] == 0:
                self.releases[rid] += 1

    def on_hit_reconciled(self, rid, kv_pages, **options):
        if rid in self.leased:
            self.leased[rid] = kv_pages
            if kv_pages == 0:
                self._release(rid)

    def on_prefetch_terminated(self, rid, attempt_id=None):
        self._release(rid)

    def page_get(self, operation, hashes, host_indices, extra_info=None):
        rid = operation.request_id
        if self.read_pages[rid]:
            assert self.second_batch_gate.wait(10)
        pages = set(host_indices.tolist())
        self.kv_pool.reading.update(pages)
        try:
            time.sleep(0.02)
        finally:
            self.kv_pool.reading.difference_update(pages)
        self.reads.append(time.monotonic())
        self.read_pages[rid] += len(hashes)
        if self.read_pages[rid] >= (self.leased.get(rid) or 0):
            self._release(rid)
        return len(hashes)


class Reducer:
    """The controller collectives of two ranks: MIN over both, per group, in call order."""

    def __init__(self, ranks=2):
        self.barriers = collections.defaultdict(lambda: threading.Barrier(ranks))
        self.slots = collections.defaultdict(lambda: [None] * ranks)

    def for_rank(self, rank):
        def all_reduce(tensor, op, group=None):
            slots, barrier = self.slots[group], self.barriers[group]
            slots[rank] = tensor.clone()
            barrier.wait(10)
            result = torch.minimum(slots[0], slots[1])
            barrier.wait(10)
            tensor.copy_(result)

        return all_reduce


def controller(group, backend, all_reduce=None):
    """A HybridCacheController with only what the prefetch path reads, and its three storage threads."""
    cc = object.__new__(HybridCacheController)
    cc.page_size = PAGE
    cc.prefetch_threshold = THRESHOLD
    cc.mem_pool_host = group
    cc.storage_backend = backend
    cc.page_get_func = backend.page_get
    cc.host_memory_mode = "cache"
    cc.pp_prefetch_command_group = None
    cc.pp_prefetch_decisions = {}
    cc.host_dedup = None
    cc.prefetch_tokens_occupied = 0
    cc.prefetch_capacity_limit = 1 << 30
    for name in (
        "prefetch_queue",
        "prefetch_buffer",
        "prefetch_hit_queue",
        "prefetch_sync_queue",
        "ack_prefetch_queue",
        "ack_backup_queue",
        "host_mem_release_queue",
    ):
        setattr(cc, name, Queue())
    cc.extra_host_mem_release_queues = {name: Queue() for name in group.side}
    cc.storage_stop_event = threading.Event()
    cc.prefetch_hits_sync_groups = "hits"
    cc.prefetch_completion_sync_groups = "completion"
    cc._all_reduce = all_reduce or (lambda tensor, op, group=None: None)
    for target in (cc.prefetch_thread_func, cc.prefetch_io_aux_func, cc.prefetch_sync_thread_func):
        threading.Thread(target=target, daemon=True).start()
    return cc


class MambaComponent:
    """A side component that stages one trailing page per pull in the MAMBA host pool."""

    def __init__(self, pool):
        self.pool = pool

    def prepare_prefetch(self, node, prefetch_tokens):
        return types.SimpleNamespace(staging_tokens=PAGE)

    def alloc_prefetch_staging(self, num_tokens):
        return self.pool.alloc(num_tokens)


def radix_cache(cc, page_hashes, components=(FULL,)):
    """A UnifiedRadixCache with only what the prefetch path reads. The landing's tree insert is stubbed: the
    landed pages stay with the tree."""
    t = object.__new__(UnifiedRadixCache)
    t.tree_core = types.SimpleNamespace(
        enable_storage=True,
        is_eagle=False,
        prefetch_anchor_info=lambda node: (None, None),
        build_hicache_transfers=lambda ct, node, phase, **kw: [
            PoolTransfer(name=MAMBA_POOL, keys=page_hashes[-1:], hit_policy=PoolHitPolicy.TRAILING_PAGES)
        ],
    )
    t.tree_components = tuple(components)
    t.components = {MAMBA: MambaComponent(cc.mem_pool_host.side[MAMBA_POOL])}
    t.swa_branch_replay = False
    t.attn_dp_size = 1
    t.cache_controller = cc
    t.page_size = PAGE
    t.prefetch_threshold = THRESHOLD
    t.host_memory_mode = "cache"
    t.buffer_pipeline = None
    t.kv_sessions = None
    t.linker = None
    t.ongoing_prefetch = {}
    t._storage_prefetch_wait = {}
    t._storage_prefetch_hit_remaining_by_reqid = {}
    t.prefetch_loaded_tokens_by_reqid = {}
    t.prefetch_loaded_storage_start_by_reqid = {}
    t.enable_storage_metrics = False
    t.storage_metrics_collector = None
    t._prefetch_outcome_stats = collections.defaultdict(int)
    t.storage_prefetch_retries = types.SimpleNamespace(
        cancel=lambda *a, **k: None, poll_miss=lambda *a, **k: None, refetch=lambda *a, **k: None
    )
    t.prefetch_stop_policy = "timeout"
    t.prefetch_timeout_base = 0.05
    t.prefetch_timeout_per_page = 0.0
    t.pp_rank = 0
    t._all_reduce = lambda tensor, op: None
    t.inc_host_lock_ref = lambda node: types.SimpleNamespace(to_dec_params=lambda: "lock")
    t.dec_host_lock_ref = lambda node, params: None
    t.evict_host = lambda num_tokens, **kw: 0
    t._build_sidecar_transfers = lambda phase, kv_xfer, comp_xfers: []
    t.landed = {}

    def land(operation):
        info = t.ongoing_prefetch.pop(operation.handle)
        t.landed[operation.request_id] = info.host_indices[: operation.completed_tokens]
        cc.prefetch_tokens_occupied -= len(info.prefetch_key)

    t._handle_prefetch_result = land
    return t


class Pull:
    """One pull: `pages` pages beyond an empty local match, `hit_pages` of them confirmed by the owner."""

    def __init__(self, pages, hit_pages, components=(FULL,), all_reduce=None, lookup_delay_s=0.0, rid="r"):
        self.tokens = list(range(1000, 1000 + pages * PAGE))
        key = RadixKey(self.tokens, extra_key=None, is_bigram=False, cache_salt=None).page_aligned(PAGE)
        self.hashes = get_storage_hash_str(key, None, page_size=PAGE)
        self.group = HostGroup()
        self.backend = Backend(self.hashes, hit_pages, self.group.kv, lookup_delay_s)
        self.cc = controller(self.group, self.backend, all_reduce)
        self.cache = radix_cache(self.cc, self.hashes, components)
        self.request = CacheRequestHandle(rid=rid, attempt_id=0)
        self.hint = {
            "source_worker_id": "http://p0:30000",
            "source_servicer_addr": "p0:18100",
            "expected_hit_tokens": pages * PAGE,
        }

    def issue(self):
        self.cache.prefetch_from_storage(
            self.request, 0, self.tokens, matched_prefix_tokens=[], kv_pull_hint=dict(self.hint)
        )
        self.operation = self.cache.ongoing_prefetch[self.request].operation
        self.bound = self.operation.host_indices
        return self.operation

    def busy(self):
        """A thread still holds an item (the threads mark theirs done), or a queue the scheduler drains is not
        empty (the drains take items without marking them)."""
        cc = self.cc
        threads = (cc.prefetch_queue, cc.prefetch_buffer, cc.prefetch_sync_queue)
        drained = (
            cc.prefetch_hit_queue,
            cc.ack_prefetch_queue,
            cc.host_mem_release_queue,
            *cc.extra_host_mem_release_queues.values(),
        )
        return any(q.unfinished_tasks for q in threads) or any(q.qsize() for q in drained)

    def settle(self, timeout=10.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.cache.drain_storage_control_queues()
            if not self.busy() and not self.cache.ongoing_prefetch:
                return
            time.sleep(0.01)
        raise AssertionError("the pull did not settle")

    def stop(self):
        self.cc.storage_stop_event.set()

    def check_every_page_once(self):
        """Every KV page is free or kept by the tree, each freed at most once; every side page is free again;
        every lease ended once."""
        landed = set(self.cache.landed.get(self.request.rid, torch.empty(0, dtype=torch.int64)).tolist())
        kv = self.group.kv
        assert landed.isdisjoint(kv.free_set)
        assert len(kv.free_set) + len(landed) == kv.size
        assert all(count == 1 for count in kv.frees.values())
        for pool in self.group.side.values():
            assert pool.available_size() == pool.size
            assert all(count == 1 for count in pool.frees.values())
        assert all(self.backend.releases[rid] == 1 for rid in self.backend.leased)


@pytest.fixture(autouse=True)
def _alloc_at_issue(monkeypatch):
    monkeypatch.setenv("SGLANG_PEER_PULL_ALLOC_AT_ISSUE", "1")


def wait_for(cond, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(0.005)
    return False


def test_the_reads_start_before_the_next_drain_and_land_in_one_pass():
    pull = Pull(pages=8, hit_pages=8)
    try:
        pull.issue()
        assert pull.bound is not None and len(pull.bound) == 8 * PAGE, "pages bound at issue"
        # No drain yet: the IO thread reads right after the LOOKUP and its ACKs are queued.
        assert wait_for(lambda: pull.backend.reads and pull.cc.ack_prefetch_queue.qsize() >= 2)
        assert pull.cache.ongoing_prefetch, "nothing has drained"
        # One drain accounts the hit (its item was queued before the IO started), then lands the pull.
        pull.cache.drain_storage_control_queues()
        assert pull.cache._prefetch_outcome_stats["l3_demand_requests"] == 1
        assert pull.cache._prefetch_outcome_stats.get("hit_drop_aborted", 0) == 0
        assert pull.cache.landed["r"].tolist() == pull.bound.tolist()
        assert pull.cache.check_prefetch_progress(pull.request)
        pull.settle()
        pull.check_every_page_once()
    finally:
        pull.stop()


@pytest.mark.parametrize(
    "pages, hit_pages, landed_pages",
    [
        (8, 0, 0),  # a miss: nothing read, every page freed by the ACK
        (8, 1, 0),  # below the threshold (2 pages): the hit drain revokes, the ACK frees
        (8, 5, 5),  # a short hit: 5 pages land, the ACK frees the other 3
        (8, 8, 8),  # a full hit
        (BATCH + 2, BATCH + 2, BATCH + 2),  # two read batches
    ],
)
def test_every_page_bound_at_issue_lands_or_is_freed_once(pages, hit_pages, landed_pages):
    pull = Pull(pages=pages, hit_pages=hit_pages)
    try:
        pull.issue()
        assert pull.bound is not None, "pages bound at issue"
        pull.settle()
        assert len(pull.cache.landed.get("r", [])) == landed_pages * PAGE
        pull.check_every_page_once()
        if hit_pages == 1:
            # The reads were declined: the lease went back at the LOOKUP's reconcile.
            assert not pull.backend.reads
    finally:
        pull.stop()


def test_an_abort_during_the_lookup_frees_every_page_once_after_the_ack():
    pull = Pull(pages=8, hit_pages=8)
    try:
        pull.backend.lookup_gate.clear()
        pull.issue()
        assert pull.bound is not None, "pages bound at issue"
        assert pull.backend.lookup_started.wait(5)
        pull.cache.release_aborted_request(pull.request)
        # The IO thread owns the pages: none freed yet.
        pull.cache.drain_storage_control_queues()
        assert pull.group.kv.available_size() == pull.group.kv.size - len(pull.bound)
        pull.backend.lookup_gate.set()
        pull.settle()
        assert "r" not in pull.cache.landed
        pull.check_every_page_once()
    finally:
        pull.stop()


def test_an_abort_during_the_reads_frees_the_read_pages_now_and_the_rest_after_the_ack():
    pull = Pull(pages=BATCH + 2, hit_pages=BATCH + 2)
    try:
        pull.backend.second_batch_gate.clear()
        operation = pull.issue()
        assert pull.bound is not None, "pages bound at issue"
        # The first batch landed in the ACK queue; the second waits.
        assert wait_for(
            lambda: (
                pull.cache.drain_storage_control_queues()
                or operation.completed_tokens >= BATCH * PAGE
            )
        )
        pull.cache.release_aborted_request(pull.request)
        pull.cache.drain_storage_control_queues()
        # The first batch's pages are free now; the second's stay with the IO thread.
        kv = pull.group.kv
        assert kv.available_size() == kv.size - (len(pull.bound) - BATCH * PAGE)
        pull.backend.second_batch_gate.set()
        pull.settle()
        pull.check_every_page_once()
    finally:
        pull.stop()


def test_a_deadline_admits_the_leg_while_the_lookup_is_out():
    pull = Pull(pages=8, hit_pages=8)
    try:
        pull.backend.lookup_gate.clear()
        pull.issue()
        assert pull.bound is not None, "pages bound at issue"
        assert pull.backend.lookup_started.wait(5)
        assert not pull.cache.check_prefetch_progress(pull.request)  # starts the wait budget
        time.sleep(0.1)
        pull.cache._vote_prefetch_deadlines()
        # Admitted at the admission poll, before the LOOKUP answers and before its ACK.
        assert pull.cache.check_prefetch_progress(pull.request)
        assert pull.cache.landed["r"].numel() == 0
        pull.backend.lookup_gate.set()
        pull.settle()
        pull.check_every_page_once()
    finally:
        pull.stop()


def test_the_side_pool_staging_bound_at_issue_is_freed_once_when_the_hit_drain_revokes():
    # A hit below the threshold: the hit drain revokes the pull, and the ACK frees the KV pages and the MAMBA
    # staging, which the revoke must not free as well.
    pull = Pull(pages=8, hit_pages=1, components=(FULL, MAMBA))
    try:
        pull.issue()
        assert pull.bound is not None, "pages bound at issue"
        side = pull.group.side[MAMBA_POOL]
        assert side.available_size() == side.size - PAGE, "the side pool's staging bound at issue"
        pull.settle()
        assert side.frees and all(count == 1 for count in side.frees.values())
        pull.check_every_page_once()
    finally:
        pull.stop()


def drain_ranks(pulls):
    """One drain of both ranks with MIN-reduced queue counts, each rank counting its ACKs first."""
    counts = []
    for pull in pulls:
        cc = pull.cc
        n_ack = cc.ack_prefetch_queue.qsize()
        counts.append(
            [
                cc.prefetch_hit_queue.qsize(),
                n_ack,
                cc.ack_backup_queue.qsize(),
                cc.host_mem_release_queue.qsize(),
                *(q.qsize() for q in cc.extra_host_mem_release_queues.values()),
            ]
        )
    low = [min(column) for column in zip(*counts)]
    for pull in pulls:
        pull.cache._drain_storage_control_queues_impl(
            n_storage_hit=low[0],
            n_ack_prefetch=low[1],
            n_backup=low[2],
            n_release=low[3],
            extra_release_counts=dict(zip(pull.cc.extra_host_mem_release_queues, low[4:])),
            log_metrics=False,
        )


@pytest.mark.parametrize("hit_pages", [0, 5, BATCH + 2])
def test_two_ranks_keep_equal_host_pools_at_every_drain(hit_pages):
    reducer = Reducer()
    # Rank 1's LOOKUP answers later, so the ranks' threads run apart.
    pulls = [
        Pull(pages=BATCH + 2, hit_pages=hit_pages, all_reduce=reducer.for_rank(rank), lookup_delay_s=0.05 * rank)
        for rank in range(2)
    ]
    try:
        for pull in pulls:
            pull.issue()
            assert pull.bound is not None, "pages bound at issue"
        assert pulls[0].bound.tolist() == pulls[1].bound.tolist()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            drain_ranks(pulls)
            assert pulls[0].group.kv.free_set == pulls[1].group.kv.free_set
            if not any(p.busy() or p.cache.ongoing_prefetch for p in pulls):
                break
            time.sleep(0.01)
        for pull in pulls:
            pull.check_every_page_once()
        assert pulls[0].cache.landed.get("r", torch.empty(0)).tolist() == (
            pulls[1].cache.landed.get("r", torch.empty(0)).tolist()
        )
    finally:
        for pull in pulls:
            pull.stop()
