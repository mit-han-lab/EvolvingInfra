# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""A decode worker paces its HiCache write-throughs (deferred write submit).

A finished request's write-through backs up its whole prompt: one merged op of tens of MB, copied by a few SM blocks
on the D2H stream for tens of ms while the rank's forward runs beside it, and the DP-attention ranks wait for each
other at the next Mega MoE. Its host-tier room is also evicted inside the finish insert, on the scheduler thread.
With SGLANG_HICACHE_WRITE_PACE_BYTES every flush (right after a launch) submits at most that many bytes of the
copies, in page-aligned slices, and the op is acked after its last slice. With SGLANG_HICACHE_HOST_HEADROOM_TOKENS
every flush evicts the host tier toward a free target, so the next backup finds its room free.

Needs the engine (``decoupled_engine``); CPU only: the controller's real write path with a recording transfer engine
in place of the D2H copies.
"""
from types import SimpleNamespace

import pytest
import torch

from decoupled_engine.srt.managers.cache_controller import CacheOperation, HiCacheController
from decoupled_engine.srt.managers.scheduler_components.deferred_write_submit import DeferredWriteSubmit
from decoupled_engine.srt.mem_cache.l2_transfer import L2Transfer
from decoupled_engine.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

MIB = 1 << 20
ROW = 64  # tokens per host page row (a DSv4 paged host pool's slot_page_size)
# A DSv4-like paged host pool: 4 layers of 4 KiB per page row, i.e. 256 bytes per token over all layers.
POOL = SimpleNamespace(slot_page_size=ROW, page_size=ROW, item_bytes=4096, layer_num=4)
BYTES_PER_TOKEN = 256


class _Engine:
    """Records every D2H submission: its transfers, their bytes and the completion it returned."""

    def __init__(self):
        self.calls = []

    def submit_device_to_host(self, transfers, sm_copy=False):
        completion = SimpleNamespace(
            start_event=object(), finish_event=object(), timing_enabled=False
        )
        nbytes = sum(int(t.device_indices.numel()) * BYTES_PER_TOKEN for t in transfers)
        self.calls.append(SimpleNamespace(transfers=list(transfers), bytes=nbytes, completion=completion))
        return completion


def _controller():
    cc = HiCacheController.__new__(HiCacheController)
    cc.write_queue = []
    cc.ack_write_queue = []
    cc.load_queue = []
    cc.ack_load_queue = []
    cc.defer_start_writing = False
    cc.write_fence_stream = None
    cc.write_policy = "write_through"
    cc.write_pacer = None
    cc.io_backend = "kernel"
    cc.l2_transfer_engine = _Engine()
    cc.mem_pool_device_allocator = SimpleNamespace(set_hicache_transfer_done_event=lambda key, event: None)
    cc.mem_pool_host = SimpleNamespace(size_per_token=BYTES_PER_TOKEN, available_size=lambda: 0)
    # The real write path from the merged op on; index moves and pool resolution are the identity here.
    cc._move_write_operation = lambda op: (op.host_indices, op.device_indices, op.pool_transfers)
    cc._l2_transfers = lambda host, device, pools: [
        L2Transfer(host_pool=POOL, device_pool=None, host_indices=host, device_indices=device)
    ]
    return cc


def _write(cc, node_id, mib, start=0):
    tokens = mib * MIB // BYTES_PER_TOKEN
    device = torch.arange(start, start + tokens, dtype=torch.int64)
    cc.write_queue.append(CacheOperation(device + 10**9, device, node_id, d2h_sm_copy=True))
    return device


def _dws(monkeypatch, cc, tree=None, **env):
    monkeypatch.setenv("SGLANG_PREFILL_DEFER_WRITE_SUBMIT", "1")
    for key, value in env.items():
        monkeypatch.setenv(key, str(value))
    tree = tree if tree is not None else SimpleNamespace(cache_controller=cc, _swa_window=False)
    tree.cache_controller = cc
    scheduler = SimpleNamespace(tree_cache=tree, ps=SimpleNamespace(tp_rank=0), tp_cpu_group=None)
    dws = DeferredWriteSubmit.for_loop(scheduler, "overlap")
    assert dws.active
    return dws


def _sent_indices(cc):
    return torch.cat([t.device_indices for call in cc.l2_transfer_engine.calls for t in call.transfers])


def test_a_whole_prompt_backup_goes_out_in_slices_over_flushes(monkeypatch):
    cc = _controller()
    dws = _dws(monkeypatch, cc, SGLANG_HICACHE_WRITE_PACE_BYTES=16 * MIB)
    device = _write(cc, node_id=7, mib=64)
    dws.flush()
    first = cc.l2_transfer_engine.calls
    assert sum(c.bytes for c in first) <= 16 * MIB, (
        f"a {sum(c.bytes for c in first) / MIB:.1f} MiB write-through went out whole in one flush: one SM copy of "
        f"the whole prompt on this rank's step"
    )
    assert cc.ack_write_queue == [], "acked before its copies were all submitted"
    for _ in range(3):
        dws.flush()
    calls = cc.l2_transfer_engine.calls
    assert [c.bytes for c in calls] == [16 * MIB] * 4
    # Page-aligned slices that cover every index once, in order, host and device cut alike.
    for call in calls:
        for t in call.transfers:
            assert t.device_indices.numel() % ROW == 0
            assert torch.equal(t.host_indices, t.device_indices + 10**9)
    assert torch.equal(_sent_indices(cc), device)
    # One ack, after the last slice: its finish event is the last submission's, its start event the first's.
    assert len(cc.ack_write_queue) == 1
    ack = cc.ack_write_queue[0]
    assert ack.node_ids == [7]
    assert ack.finish_event is calls[-1].completion.finish_event
    assert ack.start_event is calls[0].completion.start_event
    assert ack.num_tokens == device.numel()


def test_a_flush_without_new_writes_still_sends_the_backlog_and_acks_in_order(monkeypatch):
    cc = _controller()
    dws = _dws(monkeypatch, cc, SGLANG_HICACHE_WRITE_PACE_BYTES=16 * MIB)
    a = _write(cc, node_id=1, mib=24)
    dws.flush()  # 16 MiB of a
    b = _write(cc, node_id=2, mib=8, start=10**7)
    dws.flush()  # the rest of a (8 MiB), then b (8 MiB)
    assert [ack.node_ids for ack in cc.ack_write_queue] == [[1], [2]]
    assert torch.equal(_sent_indices(cc), torch.cat([a, b]))
    _write(cc, node_id=3, mib=40, start=2 * 10**7)
    dws.flush()
    dws.flush()
    assert len(cc.ack_write_queue) == 2, "op 3 acked before its last slice"
    dws.flush()  # no new write: the backlog still moves
    assert [ack.node_ids for ack in cc.ack_write_queue] == [[1], [2], [3]]


def test_a_slice_larger_than_the_budget_still_goes_one_per_flush(monkeypatch):
    cc = _controller()
    dws = _dws(
        monkeypatch,
        cc,
        SGLANG_HICACHE_WRITE_PACE_BYTES=ROW * BYTES_PER_TOKEN // 2,
        SGLANG_HICACHE_WRITE_PACE_BACKLOG_BYTES=1 << 30,
    )
    _write(cc, node_id=1, mib=1)
    dws.flush()
    assert [c.bytes for c in cc.l2_transfer_engine.calls] == [ROW * BYTES_PER_TOKEN]


def test_the_backlog_limit_sends_everything(monkeypatch):
    cc = _controller()
    dws = _dws(
        monkeypatch,
        cc,
        SGLANG_HICACHE_WRITE_PACE_BYTES=16 * MIB,
        SGLANG_HICACHE_WRITE_PACE_BACKLOG_BYTES=32 * MIB,
    )
    device = _write(cc, node_id=1, mib=64)
    dws.flush()
    assert sum(c.bytes for c in cc.l2_transfer_engine.calls) == 64 * MIB
    assert torch.equal(_sent_indices(cc), device)
    assert len(cc.ack_write_queue) == 1


def test_a_blocking_write_back_submits_every_slice(monkeypatch):
    cc = _controller()
    dws = _dws(monkeypatch, cc, SGLANG_HICACHE_WRITE_PACE_BYTES=16 * MIB)
    device = _write(cc, node_id=1, mib=64)
    dws.flush()
    assert cc.has_inflight_device_transfers()
    tree = SimpleNamespace(cache_controller=cc, ongoing_write_through={})
    UnifiedRadixCache.writing_check(tree, write_back=True)
    assert torch.equal(_sent_indices(cc), device)
    assert len(cc.ack_write_queue) == 1 and cc.paced_writes_pending() == 0


def test_unpaced_by_default(monkeypatch):
    cc = _controller()
    dws = _dws(monkeypatch, cc)
    _write(cc, node_id=1, mib=64)
    dws.flush()
    assert [c.bytes for c in cc.l2_transfer_engine.calls] == [64 * MIB]
    assert len(cc.ack_write_queue) == 1
    assert cc.write_pacer is None


def test_a_pool_the_pacer_cannot_cut_goes_whole(monkeypatch):
    cc = _controller()
    other = SimpleNamespace(page_size=1, size_per_token=BYTES_PER_TOKEN)  # not a DSv4 paged pool
    cc._l2_transfers = lambda host, device, pools: [
        L2Transfer(host_pool=other, device_pool=None, host_indices=host, device_indices=device)
    ]
    dws = _dws(monkeypatch, cc, SGLANG_HICACHE_WRITE_PACE_BYTES=16 * MIB)
    _write(cc, node_id=1, mib=64)
    dws.flush()
    assert len(cc.l2_transfer_engine.calls) == 1
    assert cc.l2_transfer_engine.calls[0].transfers[0].device_indices.numel() == 64 * MIB // BYTES_PER_TOKEN
    assert len(cc.ack_write_queue) == 1


class _HostTier:
    """The host tier's free tokens as UnifiedRadixCache reads them, and the evictions asked of it."""

    size_per_token = BYTES_PER_TOKEN

    def __init__(self, free, shared=None):
        self.free = free
        self.evictions = []
        self.anchor_entry = SimpleNamespace(host_pool=SimpleNamespace(shared_allocation_domain=shared))

    def available_size(self):
        return self.free


def _tree(cc, tier):
    tree = UnifiedRadixCache.__new__(UnifiedRadixCache)
    tree.host_memory_mode = "cache"
    tree.dsv4_uniform_swa_residency = "full"  # not window residency (_swa_window), which turns 6h off
    cc.mem_pool_host = tier

    def evict_host(num_tokens, component_type=None, exclude_rid=None, relieve_guard=True):
        tier.evictions.append((num_tokens, relieve_guard))
        tier.free += num_tokens
        return num_tokens

    tree.evict_host = evict_host
    return tree


def test_a_flush_frees_host_room_ahead_of_the_next_backup(monkeypatch):
    cc = _controller()
    tier = _HostTier(free=0)
    dws = _dws(
        monkeypatch,
        cc,
        _tree(cc, tier),
        SGLANG_HICACHE_HOST_HEADROOM_TOKENS=200_000,
        SGLANG_HICACHE_HOST_HEADROOM_TOKENS_PER_PASS=65_536,
    )
    dws.flush()
    assert tier.free > 0, (
        "the flush left the host tier with 0 free tokens: the next finished request's backup evicts it inside "
        "its insert, on the scheduler thread"
    )
    for _ in range(4):
        dws.flush()
    # At most the per-flush share each flush, up to the target, and never by releasing the guard's locks.
    assert tier.evictions == [(65_536, False), (65_536, False), (65_536, False), (3_392, False)]
    assert tier.free == 200_000


def test_no_top_up_when_off_free_enough_or_shared(monkeypatch):
    cc = _controller()
    tier = _HostTier(free=0)
    dws = _dws(monkeypatch, cc, _tree(cc, tier))
    dws.flush()
    assert tier.evictions == []

    cc = _controller()
    tier = _HostTier(free=300_000)
    dws = _dws(monkeypatch, cc, _tree(cc, tier), SGLANG_HICACHE_HOST_HEADROOM_TOKENS=200_000)
    dws.flush()
    assert tier.evictions == []

    cc = _controller()
    tier = _HostTier(free=0, shared=object())
    dws = _dws(monkeypatch, cc, _tree(cc, tier), SGLANG_HICACHE_HOST_HEADROOM_TOKENS=200_000)
    dws.flush()
    assert tier.evictions == [], "a shared host allocation domain evicts inside its own allocation"


def test_a_rank_behind_its_gpu_skips_the_pump_and_the_top_up(monkeypatch):
    cc = _controller()
    tier = _HostTier(free=0)
    dws = _dws(
        monkeypatch,
        cc,
        _tree(cc, tier),
        SGLANG_HICACHE_WRITE_PACE_BYTES=16 * MIB,
        SGLANG_HICACHE_HOST_HEADROOM_TOKENS=200_000,
        SGLANG_FLUSH_SLACK_MAX_HOLD=8,
    )
    busy = [False]  # the forward the loop processes next has finished: this rank is behind its GPU
    dws.slack_probe = lambda: busy[0]
    _write(cc, node_id=1, mib=64)
    dws.mark_pre_launch()
    dws.flush()
    assert cc.l2_transfer_engine.calls == [] and tier.evictions == [], (
        "a rank behind its GPU ran the pacing pump or the host-tier top-up at the flush after its launch: both "
        "delay its next launch"
    )
    busy[0] = True
    dws.mark_pre_launch()
    dws.flush()
    assert [c.bytes for c in cc.l2_transfer_engine.calls] == [16 * MIB]
    assert tier.evictions == [(65_536, False)]
