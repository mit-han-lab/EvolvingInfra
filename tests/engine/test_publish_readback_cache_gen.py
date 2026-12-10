# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Opt-in per-mark page-generation snapshot caching in ExportPageReader
(SGLANG_OPT_PUBLISH_READBACK_CACHE_GEN).

Under SGLANG_OPT_PUBLISH_READBACK_CACHE_GEN=1, ExportPageReader batches full
_page_gen snapshots for FULL and SWA sub-allocators into the first read() DMA
after each pre-WAR mark and serves every subsequent _generations() /
_lease_generations() call under that mark directly from pinned host memory with
zero extra cudaEventSynchronize() round trips, invalidating cleanly on the next
mark().
"""
import contextlib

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
from decoupled_engine.srt.environ import envs  # noqa: E402
from decoupled_engine.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator  # noqa: E402
from decoupled_engine.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator  # noqa: E402

PAGE = 4
FULL_PAGES, SWA_PAGES = 40, 24
FULL = [3, 4, 5, 6, 30, 31, 12, 13, 14, 2]
SWA = [7, 8, 9, 10, 11, 12, 13, 14, 15, 0]


class DeepSeekV4TokenToKVPool:
    _unified_kv = False
    swa_page_size = PAGE
    compression_ratios = [4, 128]
    _stage_start, _stage_end = 0, 2

    def __init__(self, mapping):
        self.full_to_swa_index_mapping = mapping

    def translate_loc_from_full_to_swa(self, kv_indices):
        return self.full_to_swa_index_mapping[kv_indices]


def _paged(num_pages, seed):
    alloc = object.__new__(PagedTokenToKVPoolAllocator)
    alloc.device, alloc.page_size = "cpu", PAGE
    gen = torch.Generator().manual_seed(seed)
    alloc._page_gen = torch.randint(0, 9, (num_pages + 1,), dtype=torch.int64, generator=gen)
    return alloc


def _hybrid(full_pages, swa_pages):
    mapping = torch.zeros((FULL_PAGES + 2) * PAGE + 1, dtype=torch.int64)
    mapping[-1] = -1
    for p, s in zip(full_pages, swa_pages):
        mapping[p * PAGE : (p + 1) * PAGE] = torch.arange(s * PAGE, (s + 1) * PAGE)
    alloc = object.__new__(SWATokenToKVPoolAllocator)
    alloc.page_size = PAGE
    alloc.full_attn_allocator = _paged(FULL_PAGES, 11)
    alloc.swa_attn_allocator = _paged(SWA_PAGES, 22)
    alloc._kvcache = DeepSeekV4TokenToKVPool(mapping)
    alloc._swa_req_ring = False
    return alloc


class _RowPool:
    _track_row_writes = True

    def __init__(self, rows):
        self.req_to_token = rows

    def row_written_after(self, row, seq):
        return False

    def row_write_seq(self):
        return 0


class _CountingEvent:
    syncs = 0

    def record(self, stream=None):
        pass

    def synchronize(self):
        _CountingEvent.syncs += 1

    def query(self):
        return True


class _Stream:
    def wait_event(self, event):
        pass


class _Device:
    Event = _CountingEvent
    Stream = _Stream

    @staticmethod
    def stream(stream):
        return contextlib.nullcontext()


class _Req:
    def __init__(self, row):
        self.req_pool_idx, self.rid = row, f"r{row}"


def _setup():
    _CountingEvent.syncs = 0
    alloc = _hybrid(FULL, SWA)
    row = torch.cat([torch.arange(p * PAGE, (p + 1) * PAGE, dtype=torch.int32) for p in FULL])
    pool = _RowPool(torch.stack([torch.zeros_like(row), row]))
    reader = publish_readback.ExportPageReader(
        device_module=_Device,
        req_to_token_pool=pool,
        token_to_kv_pool_allocator=alloc,
        stream=_Stream(),
    )
    reader.mark(object())
    return reader, pool, alloc


def test_flag_defaults_off(monkeypatch):
    monkeypatch.delenv("SGLANG_OPT_PUBLISH_READBACK_CACHE_GEN", raising=False)
    assert envs.SGLANG_OPT_PUBLISH_READBACK_CACHE_GEN.get() is False


def test_cached_read_and_lease_generations_match_blocking_and_cut_syncs(monkeypatch):
    monkeypatch.setenv("SGLANG_OPT_PUBLISH_READBACK_CACHE_GEN", "1")
    reader, pool, alloc = _setup()
    kwargs = dict(
        req_to_token_pool=pool,
        token_to_kv_pool_allocator=alloc,
        req=_Req(1),
        token_start=0,
        token_end=40,
        page_size=PAGE,
        swa_skip_before=0,
    )

    got = reader.read(**kwargs)
    assert got == pool_pages_for_range(**kwargs)
    # Only 2 syncs for the entire chunk read: [ids + full_gen + swa_gen] batched, plus SWA mapping.
    assert _CountingEvent.syncs == 2
    assert reader.stats["gen_cache_fill"] == 2
    assert reader.stats["gen_cache_hit"] == 2  # full + swa inside read()

    inner = make_generation_of(alloc, page_size=PAGE)
    lease = reader.wrap_generation_of(inner)
    for pool_name, pages in [
        (POOL_FULL, FULL),
        (POOL_C4, FULL[:4]),
        (POOL_C128, [30, 31]),
        (POOL_SWA, [-1, 7, 15]),
        (POOL_FULL, FULL[-3:]),
    ]:
        assert lease(pool_name, pages) == inner(pool_name, pages)
    # Zero additional event syncs for all 5 lease generation lookups under the same mark!
    assert _CountingEvent.syncs == 2
    assert reader.stats["gen_cache_hit"] == 7


def test_mark_invalidates_cached_generations(monkeypatch):
    monkeypatch.setenv("SGLANG_OPT_PUBLISH_READBACK_CACHE_GEN", "1")
    reader, pool, alloc = _setup()
    inner = make_generation_of(alloc, page_size=PAGE)
    lease = reader.wrap_generation_of(inner)

    before = lease(POOL_FULL, [3, 4])
    assert _CountingEvent.syncs == 1
    assert lease(POOL_FULL, [3, 4]) == before
    assert _CountingEvent.syncs == 1

    # Bump generation and take a new mark: next lookup must re-copy and observe the new values.
    alloc.full_attn_allocator._page_gen[3] += 5
    reader.mark(object())
    after = lease(POOL_FULL, [3, 4])
    assert after == [before[0] + 5, before[1]]
    assert after == inner(POOL_FULL, [3, 4])
    assert _CountingEvent.syncs == 2


def test_default_off_does_not_cache_generations(monkeypatch):
    monkeypatch.delenv("SGLANG_OPT_PUBLISH_READBACK_CACHE_GEN", raising=False)
    reader, pool, alloc = _setup()
    kwargs = dict(
        req_to_token_pool=pool,
        token_to_kv_pool_allocator=alloc,
        req=_Req(1),
        token_start=0,
        token_end=40,
        page_size=PAGE,
        swa_skip_before=0,
    )
    reader.read(**kwargs)
    # Uncached read(): ids (1) + full_gen (2) + swa_mapping (3) + swa_gen (4).
    assert _CountingEvent.syncs == 4
    inner = make_generation_of(alloc, page_size=PAGE)
    lease = reader.wrap_generation_of(inner)
    lease(POOL_FULL, FULL)
    lease(POOL_C4, FULL)
    assert _CountingEvent.syncs == 6
