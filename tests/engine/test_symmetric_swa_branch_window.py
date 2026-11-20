# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""The SWA window an SWA-tail export keeps at its branching point (export_table.py trim_swa).

A P-leg whose prompt has a cached FULL prefix without live SWA has a branching point B. While it
exports, trim_swa frees its SWA below the reader's tail but keeps the window below B, which a
standard prefill's chunk insert would cache. Its cursor (swa_evicted_seqlen) jumps past that
window, so the cursor no longer describes it. Every release path must still give each SWA slot
either to the tree or back to the allocator, and exactly once.

The release runs the production code: _symmetric_free_exported, release_kv_cache,
free_swa_out_of_window_slots and free_kv_row. The tree is a stand-in for UnifiedRadixCache on a
non-uniform SWA tree that holds nothing yet.
"""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("zmq")
pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.disaggregation.symmetric.export_table import (  # noqa: E402
    RELEASED,
    RELEASED_BEFORE_EXPORT,
    ExportTable,
)
from decoupled_engine.srt.disaggregation.symmetric.scheduler_mixin import (  # noqa: E402
    SchedulerSymmetricMixin,
)
from decoupled_engine.srt.managers.schedule_batch import (  # noqa: E402
    FINISH_ABORT,
    FINISH_LENGTH,
    ReqKvInfo,
)
from decoupled_engine.srt.mem_cache import common  # noqa: E402
from decoupled_engine.srt.mem_cache.base_prefix_cache import BasePrefixCache  # noqa: E402

PAGE, WINDOW = 4, 8
PROMPT, BRANCH = 66, 16  # the window kept at B is [page_floor(B - 1 - max(W, P)), B) = [4, 16)
CHUNKS = (0, 12, 24, 36, 48, 60)  # chunk starts; the trims pass B at the stash of [36, 48)


class Allocator:
    """Slot ownership of an SWA allocator, one slot per token; a second free is recorded."""

    page_size = PAGE

    def __init__(self, size):
        self.full, self.swa, self.double_frees = set(range(size)), set(range(size)), []

    def _free(self, held, kind, slots):
        for slot in slots.tolist():
            if slot in held:
                held.remove(slot)
            else:
                self.double_frees.append((kind, slot))

    def free_swa_segment(self, slots, *, start_pos):
        self._free(self.swa, "swa", slots)

    def free_full_segments(self, segments):
        for slots, _ in segments:
            self._free(self.full, "full", slots)

    def free_segments(self, segments):
        for slots, _ in segments:
            self._free(self.full, "full", slots)
            self._free(self.swa, "swa", slots)


class Tree:
    """UnifiedRadixCache with an SWA component, as the release path uses it. An insert stops at a
    pending branching point (SWAComponent.prepare_for_caching_req). It holds SWA live from the
    request's cursor on (_populate_range) and protects what it inserted. A running request's
    insert first frees its out-of-window SWA; after a branch insert it frees SWA up to its fill
    (SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS, on by default)."""

    free_kv_row = BasePrefixCache.free_kv_row

    def __init__(self, allocator, pool):
        self.token_to_kv_pool_allocator, self.req_to_token_pool = allocator, pool
        self.full, self.swa = set(), set()

    def _free_out_of_window(self, req, pre_len):
        common.free_swa_out_of_window_slots(
            req, pre_len, sliding_window_size=WINDOW, page_size=PAGE, req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator)

    def checkpoint(self, req, *, up_to, **_):
        running, start = not req.finished(), req.cache_protected_len
        at_branch = req.swa_branching_seqlen is not None and start < req.swa_branching_seqlen <= up_to
        end = req.swa_branching_seqlen if at_branch else up_to
        if running:
            self._free_out_of_window(req, end - 1)
        end -= end % PAGE
        row = self.req_to_token_pool.req_to_token[0].tolist()
        self.full.update(row[start:end])
        self.swa.update(row[max(start, req.kv.swa_evicted_seqlen):end])
        req.cache_protected_len = max(start, end)
        if at_branch:
            req.swa_branching_seqlen = None
            if running:
                self._free_out_of_window(req, len(req.get_fill_ids()) - 1)

    def claim_kv_row(self, req):
        return False

    def supports_mamba(self):
        return False

    def unlock(self, lock):
        pass

    def on_release(self, req, *, checkpointed):
        pass


class Req:
    """The fields of an exporting P-leg that the trims and the release read."""

    def __init__(self):
        self.rid, self.transfer_id, self.export_mark = "p-leg", 1, object()
        self.origin_input_ids, self.output_ids = list(range(PROMPT)), [0]
        self.multimodal_inputs, self.release_insert_chunk_ends, self.lock = None, None, None
        self.swa_branching_seqlen, self.skip_radix_cache_insert = BRANCH, False
        self.kv = ReqKvInfo(req_pool_idx=0, kv_committed_len=PROMPT, kv_allocated_len=PROMPT)
        self.finished_reason, self.prefix_len, self.extend_end = None, 0, 0

    @property
    def cache_protected_len(self):
        return self.kv.cache_protected_len

    @cache_protected_len.setter
    def cache_protected_len(self, value):
        self.kv.cache_protected_len = value

    @property
    def is_holding_kv(self):
        return self.kv.holds_kv

    def finished(self):
        return self.finished_reason is not None

    def owned_kv_len(self):
        return self.kv.kv_committed_len

    def get_fill_ids(self):
        return self.origin_input_ids[: self.extend_end]

    def refresh_fill_ids(self):
        pass


@pytest.fixture
def owner(monkeypatch):
    monkeypatch.setattr(common, "get_spec", lambda: SimpleNamespace(speculative_algorithm=None))
    monkeypatch.setattr(common, "get_serving", lambda: SimpleNamespace(strip_thinking_cache=False))
    allocator = Allocator(PROMPT)
    pool = SimpleNamespace(req_to_token=torch.arange(PROMPT).reshape(1, PROMPT), free=lambda req: None)
    table = ExportTable(None, req_to_token_pool=pool, token_to_kv_pool_allocator=allocator, metadata_buffers=None,
                        req_to_metadata_buffer_idx_allocator=None, page_size=PAGE, swa_tail_window=WINDOW)
    tree = Tree(allocator, pool)
    scheduler = SimpleNamespace(export_table=table, tree_cache=tree)
    return SimpleNamespace(allocator=allocator, table=table, tree=tree, scheduler=scheduler)


def export_chunks(owner, req, starts):
    """The chunks starting at `starts` run as an export: each stash trims below its chunk's start,
    as symmetric_stash_chunked_request does."""
    for start in starts:
        req.extend_end = min(start + 12, PROMPT)
        owner.table.trim_swa(req, start)
        req.prefix_len = req.extend_end


def finish_export(owner, req, finished_reason):
    """The last chunk: the first token finishes the P-leg and FINAL trims to the reader's tail, as
    symmetric_on_prefill_chunk does. The reader's DONE then releases the request."""
    req.extend_end, req.finished_reason = PROMPT, finished_reason
    owner.table.trim_swa(req, PROMPT)
    SchedulerSymmetricMixin._symmetric_free_exported(owner.scheduler, req, RELEASED)


def assert_each_slot_released_once(owner):
    # The engine's idle leak check sums free and tree-held slots per pool; both counts are exact here.
    assert owner.allocator.double_frees == []
    assert owner.allocator.swa == owner.tree.swa
    assert owner.allocator.full == owner.tree.full


def test_the_release_insert_takes_the_kept_window_and_only_live_swa_above_it(owner):
    req = Req()
    export_chunks(owner, req, CHUNKS[:-1])
    assert req.kv.swa_evicted_seqlen > BRANCH  # trim_swa freed SWA above B and kept [4, 16)
    finish_export(owner, req, FINISH_LENGTH(1))
    assert_each_slot_released_once(owner)
    assert set(range(4, BRANCH)) <= owner.tree.swa  # the branch window is cached, as by a standard P


def test_an_aborted_export_frees_the_kept_window(owner):
    req = Req()
    export_chunks(owner, req, CHUNKS[:-1])
    finish_export(owner, req, FINISH_ABORT())
    assert_each_slot_released_once(owner)
    assert owner.tree.swa == set()


def test_an_export_released_before_its_final_goes_on_as_a_plain_request(owner):
    req = Req()
    export_chunks(owner, req, CHUNKS[:4])
    SchedulerSymmetricMixin._symmetric_free_exported(owner.scheduler, req, RELEASED_BEFORE_EXPORT)
    # Its next chunk is stashed as a standard chunk insert, then it finishes as a Local request.
    req.extend_end = 60
    owner.tree.checkpoint(req, up_to=req.extend_end)
    req.extend_end, req.finished_reason = PROMPT, FINISH_LENGTH(1)
    common.release_kv_cache(req, owner.tree, checkpoint=True)
    assert_each_slot_released_once(owner)
