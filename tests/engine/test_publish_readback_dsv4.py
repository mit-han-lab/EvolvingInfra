# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""The async publication reader on DeepSeek-V4 pools (symmetric/publish_readback.py).

SGLANG_SYMMETRIC_PUBLISH_ASYNC_READBACK reads a published chunk's pages after the pre-WAR mark instead of on the
schedule stream, which waits for the forward in flight. It served only the plain paged allocator: a DeepSeek-V4
pool (paged FULL and SWA sub-allocators, compressed pools on the FULL page ids, SWA through the full->SWA mapping)
took the blocking path. These tests run the reader against the blocking functions it replaces,
pool_pages_for_range and make_generation_of, on CPU stand-ins for the pool and its allocators.
"""
import contextlib
import threading

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.disaggregation.symmetric import publish_readback  # noqa: E402
from decoupled_engine.srt.disaggregation.symmetric.export_table import (  # noqa: E402
    POOL_C4,
    POOL_C128,
    POOL_FULL,
    POOL_SWA,
    make_generation_of,
    pool_pages_for_range,
)
from decoupled_engine.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator  # noqa: E402
from decoupled_engine.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator  # noqa: E402

PAGE = 4
FULL_PAGES, SWA_PAGES = 40, 24


class DeepSeekV4TokenToKVPool:
    """A DeepSeek-V4 pool as export_table reads it: stage ratios, the SWA page size and the mapping."""

    _unified_kv = False
    swa_page_size = PAGE
    compression_ratios = [4, 128]
    _stage_start, _stage_end = 0, 2

    def __init__(self, mapping):
        self.full_to_swa_index_mapping = mapping

    def translate_loc_from_full_to_swa(self, kv_indices):
        return self.full_to_swa_index_mapping[kv_indices]


def paged(num_pages, seed):
    alloc = object.__new__(PagedTokenToKVPoolAllocator)
    alloc.device, alloc.page_size = "cpu", PAGE
    gen = torch.Generator().manual_seed(seed)
    alloc._page_gen = torch.randint(0, 9, (num_pages + 1,), dtype=torch.int64, generator=gen)
    return alloc


def hybrid(full_pages, swa_pages):
    """A hybrid allocator whose FULL page p holds SWA page swa_pages[p] (0 = none), as alloc_extend leaves it."""
    mapping = torch.zeros((FULL_PAGES + 2) * PAGE + 1, dtype=torch.int64)
    mapping[-1] = -1
    for p, s in zip(full_pages, swa_pages):
        mapping[p * PAGE:(p + 1) * PAGE] = torch.arange(s * PAGE, (s + 1) * PAGE)
    alloc = object.__new__(SWATokenToKVPoolAllocator)
    alloc.page_size = PAGE
    alloc.full_attn_allocator = paged(FULL_PAGES, 1)
    alloc.swa_attn_allocator = paged(SWA_PAGES, 2)
    alloc._kvcache = DeepSeekV4TokenToKVPool(mapping)
    alloc._swa_req_ring = False
    return alloc


class RowPool:
    """A request pool with the row-write sequence the reader's guard needs; no row is rewritten."""

    _track_row_writes = True

    def __init__(self, rows):
        self.req_to_token = rows

    def row_written_after(self, row, seq):
        return False

    def row_write_seq(self):
        return 0


class Event:
    def record(self, stream=None):
        pass

    def synchronize(self):
        pass

    def query(self):
        return True


class Stream:
    def wait_event(self, event):
        pass


class Device:
    """The device module the reader drives; on CPU every copy has finished when it returns."""

    Event = Event
    Stream = Stream

    @staticmethod
    def stream(stream):
        return contextlib.nullcontext()


class Req:
    def __init__(self, row):
        self.req_pool_idx, self.rid = row, f"r{row}"


def setup(full_pages, swa_pages):
    alloc = hybrid(full_pages, swa_pages)
    row = torch.cat([torch.arange(p * PAGE, (p + 1) * PAGE, dtype=torch.int32) for p in full_pages])
    pool = RowPool(torch.stack([torch.zeros_like(row), row]))
    reader = publish_readback.ExportPageReader(
        device_module=Device, req_to_token_pool=pool, token_to_kv_pool_allocator=alloc, stream=Stream()
    )
    reader.mark(object())
    return reader, pool, alloc


# Pages in allocation order: two runs, one page far away (its own span), and a page whose SWA page is gone (0).
FULL = [3, 4, 5, 6, 30, 31, 12, 13, 14, 2]
SWA = [7, 8, 9, 10, 11, 12, 13, 14, 15, 0]


@pytest.mark.parametrize("start,end,skip", [(0, 40, 0), (8, 40, 0), (0, 40, 21), (12, 28, 26), (36, 40, 0)])
def test_dsv4_chunk_pages_equal_the_blocking_read(start, end, skip, monkeypatch):
    # One entry per span gap forces the far pages into separate copies.
    monkeypatch.setattr(publish_readback, "MAPPING_SPAN_GAP", PAGE)
    reader, pool, alloc = setup(FULL, SWA)
    kwargs = dict(req_to_token_pool=pool, token_to_kv_pool_allocator=alloc, req=Req(1), token_start=start,
                  token_end=end, page_size=PAGE, swa_skip_before=skip)
    got = reader.read(**kwargs)
    assert got is not None, reader.stats
    assert got == pool_pages_for_range(**kwargs)
    assert [p.pool for p in got] == [POOL_FULL, POOL_SWA, POOL_C4, POOL_C128]
    assert reader.stats["reads"] == 1 and not any(k.startswith("unsupported") for k in reader.stats)


def test_dsv4_lease_generations_equal_the_blocking_read():
    reader, pool, alloc = setup(FULL, SWA)
    inner = make_generation_of(alloc, page_size=PAGE)
    calls = []

    def counting(pool_name, pages):
        calls.append(pool_name)
        return inner(pool_name, pages)

    lease = reader.wrap_generation_of(counting)
    for pool_name, pages in [(POOL_FULL, FULL), (POOL_C4, FULL[:3]), (POOL_C128, [31]), (POOL_SWA, [-1, -1, 8, 15]),
                             (POOL_SWA, [-1]), (POOL_FULL, [])]:
        assert lease(pool_name, pages) == inner(pool_name, pages), pool_name
    assert calls == []  # every pool above was read by the side copies
    assert lease("state", [5]) == inner("state", [5]) and calls == ["state"]


def test_other_hybrid_shapes_keep_the_blocking_read():
    reader, pool, alloc = setup(FULL, SWA)
    alloc._swa_req_ring = True  # the per-request SWA ring has no SWA pages to read
    assert publish_readback.unsupported_reason(pool, alloc) == "swa_ring"
    alloc._swa_req_ring = False

    class SWAKVPool:  # another SWA pool with the same mapping, not DeepSeek-V4's
        full_to_swa_index_mapping = alloc._kvcache.full_to_swa_index_mapping

        def translate_loc_from_full_to_swa(self, kv_indices):
            return self.full_to_swa_index_mapping[kv_indices]

    alloc._kvcache = SWAKVPool()
    assert publish_readback.unsupported_reason(pool, alloc) == "swa_pool"
    assert reader.read(req_to_token_pool=pool, token_to_kv_pool_allocator=alloc, req=Req(1), token_start=0,
                       token_end=8, page_size=PAGE) is None


def test_reads_only_on_the_scheduler_thread():
    reader, pool, alloc = setup(FULL, SWA)
    out = []
    t = threading.Thread(target=lambda: out.append(reader.read(
        req_to_token_pool=pool, token_to_kv_pool_allocator=alloc, req=Req(1), token_start=0, token_end=8,
        page_size=PAGE)))
    t.start()
    t.join()
    assert out == [None] and reader.stats["unsupported_other_thread"] == 1
