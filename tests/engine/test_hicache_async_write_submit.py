# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Opt-in staged write-back page chunk override (SGLANG_OPT_HICACHE_STAGED_PAGE_CHUNK)
and background async write submission (SGLANG_OPT_HICACHE_ASYNC_WRITE_SUBMIT).

Tests verify default-OFF behavior, staging chunk sizing, background thread offload,
exact FIFO ack ordering and metadata parity with synchronous submission, event proxy
semantics (query/synchronize/elapsed_time), fail-fast exception propagation,
drain_writes/reset lifecycle, and synchronous fallback guards.
"""
import threading
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.environ import envs  # noqa: E402
from decoupled_engine.srt.managers.cache_controller import (  # noqa: E402
    CacheOperation,
    HiCacheController,
    _AsyncWriteEvent,
    host_rows_sig,
    rows_span_sig,
)
from decoupled_engine.srt.mem_cache.l2_transfer import L2Transfer  # noqa: E402
from decoupled_engine.srt.mem_cache.pool_host.base import (  # noqa: E402
    _WRITE_BACK_STAGING_PAGE_CHUNK,
    write_back_staging_page_chunk,
)

BYTES_PER_TOKEN = 256
POOL = SimpleNamespace(slot_page_size=64, page_size=64, item_bytes=4096, layer_num=4)


class _FakeEvent:
    def __init__(self, *, ready=True, elapsed_ms=1.25):
        self._ready = ready
        self._elapsed_ms = elapsed_ms
        self.synced = False

    def query(self):
        return self._ready

    def synchronize(self):
        self.synced = True
        self._ready = True

    def elapsed_time(self, end):
        assert isinstance(end, _FakeEvent)
        return self._elapsed_ms


class _BlockingEngine:
    def __init__(self, *, gate=None, fail_with=None):
        self.gate = gate
        self.fail_with = fail_with
        self.calls = []
        self.entered = threading.Event()

    def submit_device_to_host(self, transfers, sm_copy=False):
        self.entered.set()
        if self.gate is not None:
            self.gate.wait(timeout=5.0)
        if self.fail_with is not None:
            raise self.fail_with
        start_ev = _FakeEvent(ready=True, elapsed_ms=2.5)
        finish_ev = _FakeEvent(ready=False)
        completion = SimpleNamespace(
            start_event=start_ev, finish_event=finish_ev, timing_enabled=False
        )
        self.calls.append(
            SimpleNamespace(
                thread_id=threading.get_ident(),
                transfers=list(transfers),
                sm_copy=sm_copy,
                completion=completion,
            )
        )
        return completion


def _make_controller(engine, *, write_policy="write_through", io_backend="kernel", allocator=None):
    cc = HiCacheController.__new__(HiCacheController)
    cc.write_queue = []
    cc.ack_write_queue = []
    cc.load_queue = []
    cc.ack_load_queue = []
    cc.defer_start_writing = False
    cc.write_fence_stream = None
    cc.write_policy = write_policy
    cc.write_pacer = None
    cc.io_backend = io_backend
    cc.enable_storage = False
    cc.storage_stop_event = threading.Event()
    cc._stop_storage_threads = lambda: None
    cc.l2_transfer_engine = engine
    cc.mem_pool_device_allocator = (
        allocator
        if allocator is not None
        else SimpleNamespace(set_hicache_transfer_done_event=lambda key, event: None)
    )
    cc.mem_pool_host = SimpleNamespace(size_per_token=BYTES_PER_TOKEN, available_size=lambda: 0)
    cc._move_write_operation = lambda op: (op.host_indices, op.device_indices, op.pool_transfers)
    cc._l2_transfers = lambda host, device, pools: [
        L2Transfer(host_pool=POOL, device_pool=None, host_indices=host, device_indices=device)
    ]
    return cc


def test_flags_default_off(monkeypatch):
    monkeypatch.delenv("SGLANG_OPT_HICACHE_STAGED_PAGE_CHUNK", raising=False)
    monkeypatch.delenv("SGLANG_OPT_HICACHE_ASYNC_WRITE_SUBMIT", raising=False)
    assert envs.SGLANG_OPT_HICACHE_STAGED_PAGE_CHUNK.get() == 0
    assert envs.SGLANG_OPT_HICACHE_ASYNC_WRITE_SUBMIT.get() is False
    assert write_back_staging_page_chunk() == _WRITE_BACK_STAGING_PAGE_CHUNK == 64


def test_staged_page_chunk_override(monkeypatch):
    monkeypatch.setenv("SGLANG_OPT_HICACHE_STAGED_PAGE_CHUNK", "256")
    assert write_back_staging_page_chunk() == 256
    monkeypatch.setenv("SGLANG_OPT_HICACHE_STAGED_PAGE_CHUNK", "0")
    assert write_back_staging_page_chunk() == 64


def test_async_write_submit_offloads_off_scheduler_thread_with_exact_meta(monkeypatch):
    monkeypatch.setenv("SGLANG_OPT_HICACHE_ASYNC_WRITE_SUBMIT", "1")
    gate = threading.Event()
    engine = _BlockingEngine(gate=gate)
    cc = _make_controller(engine)

    d1 = torch.arange(0, 128, dtype=torch.int64)
    h1 = d1 + 1000
    d2 = torch.arange(256, 512, dtype=torch.int64)
    h2 = d2 + 2000
    cc.write_queue.append(CacheOperation(h1, d1, node_id=10))
    cc.write_queue.append(CacheOperation(h2, d2, node_id=20))

    main_tid = threading.get_ident()
    # start_writing returns immediately even though the worker is blocked on `gate`!
    cc.start_writing()
    assert cc.write_queue == []
    assert len(cc.ack_write_queue) == 1
    ack = cc.ack_write_queue[0]
    assert isinstance(ack.start_event, _AsyncWriteEvent)
    assert isinstance(ack.finish_event, _AsyncWriteEvent)
    assert ack.node_ids == [10, 20]
    assert ack.num_tokens == 128 + 256
    assert ack.num_bytes == (128 + 256) * BYTES_PER_TOKEN
    assert ack.host_sig == host_rows_sig(torch.cat([h1, h2]))
    assert ack.device_sig == rows_span_sig(torch.cat([d1, d2]))

    # While worker hasn't finished submitting, query() is non-blocking False.
    assert engine.entered.wait(timeout=2.0)
    assert ack.finish_event.query() is False

    # Release worker and drain: runs on a different thread, then event proxy tracks real event.
    gate.set()
    cc.drain_writes()
    assert len(engine.calls) == 1
    assert engine.calls[0].thread_id != main_tid
    assert torch.equal(engine.calls[0].transfers[0].device_indices, torch.cat([d1, d2]))
    assert torch.equal(engine.calls[0].transfers[0].host_indices, torch.cat([h1, h2]))

    # Underlying fake finish_event starts ready=False until synchronized.
    assert ack.finish_event.query() is False
    ack.finish_event.synchronize()
    assert ack.finish_event.query() is True
    assert ack.start_event.elapsed_time(ack.finish_event) == 2.5

    cc.reset()
    assert cc._async_write_thread is None


def test_async_write_submit_preserves_fifo_order_and_limit(monkeypatch):
    monkeypatch.setenv("SGLANG_OPT_HICACHE_ASYNC_WRITE_SUBMIT", "1")
    engine = _BlockingEngine()
    cc = _make_controller(engine)

    for idx in (1, 2, 3):
        d = torch.arange(idx * 64, (idx + 1) * 64, dtype=torch.int64)
        cc.write_queue.append(CacheOperation(d + 5000, d, node_id=idx))

    cc.start_writing(limit=2)
    assert len(cc.write_queue) == 1
    cc.start_writing()
    cc.drain_writes()

    assert [ack.node_ids for ack in cc.ack_write_queue] == [[1, 2], [3]]
    assert len(engine.calls) == 2
    assert engine.calls[0].transfers[0].device_indices.numel() == 128
    assert engine.calls[1].transfers[0].device_indices.numel() == 64
    cc.reset()


def test_async_write_submit_propagates_worker_exception(monkeypatch):
    monkeypatch.setenv("SGLANG_OPT_HICACHE_ASYNC_WRITE_SUBMIT", "1")
    engine = _BlockingEngine(fail_with=RuntimeError("boom-d2h"))
    cc = _make_controller(engine)
    d = torch.arange(0, 64, dtype=torch.int64)
    cc.write_queue.append(CacheOperation(d + 100, d, node_id=1))

    cc.start_writing()
    cc.drain_writes()
    ack = cc.ack_write_queue[0]
    with pytest.raises(RuntimeError, match="boom-d2h"):
        ack.finish_event.query()
    with pytest.raises(RuntimeError, match="boom-d2h"):
        ack.finish_event.synchronize()
    cc.reset()


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(write_policy="write_back"),
        dict(io_backend="direct"),
        dict(
            allocator=SimpleNamespace(
                _hicache_transfer_done_events={},
                set_hicache_transfer_done_event=lambda k, e: None,
            )
        ),
    ],
)
def test_async_write_submit_falls_back_to_sync_under_unsafe_modes(monkeypatch, kwargs):
    monkeypatch.setenv("SGLANG_OPT_HICACHE_ASYNC_WRITE_SUBMIT", "1")
    engine = _BlockingEngine()
    cc = _make_controller(engine, **kwargs)
    d = torch.arange(0, 64, dtype=torch.int64)
    cc.write_queue.append(CacheOperation(d + 100, d, node_id=9))

    main_tid = threading.get_ident()
    cc.start_writing()
    assert len(engine.calls) == 1
    assert engine.calls[0].thread_id == main_tid
    assert not isinstance(cc.ack_write_queue[0].finish_event, _AsyncWriteEvent)
