"""SGLANG_SYMMETRIC_PUBLISH_ASYNC_READBACK: the owner's publication readbacks
without a wait for the forward in flight and without SM kernels.

Problem (measured on Kimi-K2.6 6P3D symmetric workers with phase timers on).
In the overlap loop the WAR barrier fences ``schedule_stream`` behind forward k
(``Scheduler._apply_war_barrier``; the EAGLE prefill has no early shared-read
event, so the barrier waits for the whole forward). Then result k-1 is
processed and published (SGLANG_SYMMETRIC_PUBLISH_AFTER_RESULT ->
``ExportTable.publish_computed`` -> ``_make_chunk`` -> ``pool_pages_for_range``,
then ``OwnerPlane.publish_chunk`` / ``publish_final``). Four host reads of device
tensors on that fenced stream wait until forward k ends:

1. ``kv_to_page_indices`` (``mem_cache/common.py``): ``.cpu()`` of the row slice
   (S3_kv_to_page_indices, 1,110-1,194 ms per pass: the first one pays);
2. ``page_generations`` -> ``PagedTokenToKVPoolAllocator.generation_of``
   (an H2D ``torch.as_tensor`` with a stream sync, then ``.tolist()``);
3. ``GpuLeaseTable.pin`` (CHUNK_READY) -> ``generation_of`` again;
4. ``GpuLeaseTable.current_generations`` (FINAL) -> ``generation_of`` again.

Only after them does the thread receive, admit and prepare k+1, with the GPU
idle (6.7-7.7 % of P busy; computer-use passes with an image launch inline, not
on the launch thread). SGLANG_SYMMETRIC_PUBLISH_UNFENCED moves 1 and 2 to a
side stream, but 3 and 4 then pay the same wait.

What this reader does. Publication keeps its program point, its order and its
values; only the reads change.

- ``mark(schedule_stream)``: the loop records an event E on ``schedule_stream``
  right before each WAR barrier and before a threaded launch (the points of
  the UNFENCED mark), together with the request pool's row-write sequence
  number.
- ``read(...)`` (1 and 2, from ``ExportTable._make_chunk``): a side stream
  waits for E and copies the chunk's ``req_to_token`` row slice (contiguous
  int32) into a pinned host buffer; the host waits for that copy only (one
  event). Page ids are ``ids[::page_size] // page_size`` on the host, the
  arithmetic of ``kv_to_page_indices``. A second copy brings the span of the
  allocator's page-generation counters that holds those pages. Only
  copy-engine DMAs run, so a read does not queue for SMs behind the forward.
  The pinned buffers are sized once at install (a request row; the counters).
- DeepSeek-V4 (paged FULL and SWA sub-allocators, not the per-request SWA
  ring): the compressed pools take the FULL pages and generations, as in
  ``pool_pages_for_range``. The SWA page of each SWA-page start at or above
  ``swa_skip_before`` comes from the pool's ``full_to_swa_index_mapping``. That
  mapping holds one entry per FULL token (tens of millions), so its positions
  are read as spans of nearby entries, one DMA each; the SWA generations come
  from a span of the SWA allocator's counters.
- ``wrap_generation_of(inner)`` (3 and 4): the owner plane's Lease calls it on
  the scheduler thread; FULL, compressed and SWA pages get the same span copy
  after E (-1 reads as generation 0, as ``make_generation_of``). Other threads,
  pools and shapes call ``inner``.
- Row guard (the 6b rule, ``prefill_loop_unserialize.KvPageIdReader``): a
  request row written through the pool's ``write`` after E's snapshot takes
  the legacy read on the current stream, which is ordered after that write.
  The symmetric worker's pool is ``DecodeReqToTokenPool`` (decode role); it and
  ``ReqToTokenPool`` keep the same row-write sequence.
- A shape this reader does not cover returns None, and ``_make_chunk`` runs
  the flag-off path: SWA pools other than DeepSeek-V4's, a DeepSeek-V4 pool
  without the hybrid allocator or with the SWA ring, M4 Q4 CPU rows (already
  sync-free), virtual-id pools (``translate_kv_indices_for_transfer``
  overridden), allocators other than the plain paged one, a request pool
  without the row-write sequence, another thread, no mark yet.

Why the values equal the legacy reads: two strict invariants.

R (rows). Every row entry of a published range [start, end) was written before
the newest mark E, in stream order, and is not written with another value
afterwards while the range can still be published.
- A published range ends at or below ``computed_end`` (or the classic path's
  ``tmp_end_idx``), which moves only when a result is processed, so its tokens
  belong to batches launched before E. Admission wrote those entries on
  ``schedule_stream`` before that launch.
- An exporting request is never inserted into the tree while it exports
  (``symmetric_stash_chunked_request``, ``symmetric_on_prefill_chunk``), so its
  slots are never deduplicated and repointed. Writes through the pool's
  ``write`` after E are caught by the row guard.
- Kernel writers bypass the guard: ``write_req_to_token_pool_triton``
  (``alloc_for_extend``) and ``assign_req_to_token_pool``
  (``alloc_for_spec_decode``). In the usual order they run in admission, before
  the launch and so before E. On a disable-overlap turn and on the
  gate-pending reorder path the previous result is processed after the next
  batch's admission and before its mark, so those kernel writes can be
  unordered with the side copy. They still never change a published entry:
  the next chunk of an exporting request rewrites [0, prefix_len) with
  ``prefix_indices``, which the stash copied from the same row (equal values),
  and writes new slots at [prefix_len, seq_len), at or beyond ``computed_end``;
  ``alloc_for_spec_decode`` writes decoding requests at or beyond their current
  length, never a P-leg's published range.

G (generations). No page of a published range, and no page pinned in the Lease
for a live export, is freed (generation bumped) after the newest mark E and
before its CHUNK_READY / FINAL reads. The side copy is unordered with
``schedule_stream`` work enqueued after E, so a violation would be a per-rank
race: one TP rank could read the bump and another not. ``GpuLeaseTable.pin``
could then refuse on one rank only (``lease_refused``), or FINAL's
``current_generations`` could miss an eviction. G holds by construction: a
published page is held by its export from allocation until the reader's
release (request-held, never in the tree), and its last bump came from the
previous owner's free, which preceded the allocation in stream order. The CHECK
smoke must show zero "check mismatch" ERROR lines on every rank.

M (DeepSeek-V4 SWA mapping). The mapping entries a publication reads, those of
the range's SWA-page starts at or above ``swa_skip_before``, were written when
the range's pages were allocated (admission, before E). They change only when
SWA pages are freed. An exporting request's own SWA is freed below the floor
the caller passes (out-of-window frees, during scheduling, before the next
mark). Its other pages stay held by the export, as in G. The CHECK smoke covers
the SWA pool too.

KV. Unchanged: the result's ``copy_done`` was synchronized before the
publication (``process_batch_result_prefill``), as with the flag off.

TP ranks. No decision moves: every rank publishes the same chunks at the same
program point. The guard reads lockstep state (row writes), so every rank
takes the same path, and both paths give the same values under R and G. No
collective.

Liveness. No thread and no deferred work: nothing to drain or stop. The only
host wait is for the side-stream copies, which depend on E and on the copy
engine. If the side stream shared an in-order hardware queue
(CUDA_DEVICE_MAX_CONNECTIONS=8, round-robin pool streams) with
``forward_stream`` or with ``schedule_stream`` (which holds the WAR-barrier
wait at every publication), its copies would queue behind the forward again.
``draw_readback_stream`` runs the loader's I9 self-test
(``mem_cache/ce_loader.overlap_self_test``) with the sleep on each of the two
and redraws. ``schedule_overlaps_forward`` reports whether the engine's own
schedule and forward streams share a queue (then E itself completes only after
the forward: reads stay correct, without gain). Errors propagate (fail-stop).

SGLANG_SYMMETRIC_PUBLISH_ASYNC_READBACK_CHECK (smoke only): also run the
legacy reads, which wait for the forward, and compare; a mismatch is logged as
an ERROR on its rank and the legacy value is used.

Log (every TP rank, about every 60 s once it reads, counters since start):

    SYMMETRIC_PUBLISH_ASYNC_READBACK rank=R reads=N lease_reads=N
        legacy_rewritten=N legacy_out_of_range=N unsupported={reason: N}
        lease_inner={reason: N} gate_pending=N wait_ms_total=X wait_ms_max=Y
        slow_reads=N check_ok=N check_mismatch=N seed_async=N seed_blocking=N

``reads`` / ``lease_reads`` count the copy-engine reads (chunk pages, Lease
generations); ``unsupported`` / ``lease_inner`` the calls left to the flag-off
code, by reason (``no_mark``: before the first launch); ``gate_pending`` the
reads that found the mark not reached yet; ``wait_ms_*`` the host wait of the
reads and ``slow_reads`` those above SLOW_READ_MS (a wait near the forward time
means the side stream is serialized behind the forward); ``seed_*`` the 6a-sym
EAGLE seed reads of FINAL (batch_result_processor ``_SYM_SEED_STATS``;
``seed_blocking`` > 0 is a device read behind the barrier). The smoke gate
reads ``wait_ms_max`` and ``slow_reads`` on every rank.
"""

from __future__ import annotations

import collections
import logging
import sys
import threading
import time
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Reads whose host wait exceeds this count as slow.
SLOW_READ_MS = 5.0
# DeepSeek-V4's full->SWA mapping has one entry per FULL token. Positions closer
# than this many entries share one span copy (at most 64 KiB of int64 per gap).
MAPPING_SPAN_GAP = 8192
LOG_EVERY_S = 60.0
_SEED_STATS_MODULE = "decoupled_engine.srt.managers.scheduler_components.batch_result_processor"


def unsupported_reason(req_to_token_pool: Any, allocator: Any) -> Optional[str]:
    """Why ``ExportPageReader`` cannot serve this pool pair (None: it can).
    Checked per call; a few attribute reads."""
    import torch

    from decoupled_engine.srt.disaggregation.symmetric.export_table import _is_dsv4_pool
    from decoupled_engine.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator
    from decoupled_engine.srt.mem_cache.cpu_page_book import cpu_rows_of

    if cpu_rows_of(req_to_token_pool) is not None:
        return "q4_cpu_rows"
    rows = getattr(req_to_token_pool, "req_to_token", None)
    if not isinstance(rows, torch.Tensor) or rows.dim() != 2:
        return "rows"
    if not getattr(req_to_token_pool, "_track_row_writes", False) or not callable(
        getattr(req_to_token_pool, "row_written_after", None)
    ):
        # No row-write sequence: the row guard cannot work.
        return "rows"
    if hasattr(allocator, "swa_attn_allocator"):
        why = _hybrid_swa_reason(allocator)
        if why is not None:
            return why
        full = allocator.full_attn_allocator
    else:
        get_kvcache = getattr(allocator, "get_kvcache", None)
        if callable(get_kvcache) and _is_dsv4_pool(get_kvcache()):
            return "dsv4_pool"
        full = allocator
    if (
        type(allocator).translate_kv_indices_for_transfer
        is not BaseTokenToKVPoolAllocator.translate_kv_indices_for_transfer
    ):
        return "virtual_ids"
    if not _plain_paged(full):
        return "generations"
    return None


def _plain_paged(allocator: Any) -> bool:
    """A paged allocator whose page generations are ``_page_gen[page]``
    (``PagedTokenToKVPoolAllocator.generation_of``), so a span copy of
    ``_page_gen`` reads them."""
    import torch

    from decoupled_engine.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator

    return (
        isinstance(allocator, PagedTokenToKVPoolAllocator)
        and type(allocator).generation_of is PagedTokenToKVPoolAllocator.generation_of
        and isinstance(getattr(allocator, "_page_gen", None), torch.Tensor)
    )


# The full->SWA translations pool_pages_for_range goes through for DeepSeek-V4:
# the hybrid allocator delegates to its pool, which gathers its mapping row.
_SWA_ALLOCATOR_TRANSLATE = "SWATokenToKVPoolAllocator.translate_loc_from_full_to_swa"
_DSV4_POOL_TRANSLATE = "DeepSeekV4TokenToKVPool.translate_loc_from_full_to_swa"


def _hybrid_swa_reason(allocator: Any) -> Optional[str]:
    """Why the reader cannot serve this hybrid SWA allocator (None: it can).

    Covered: DeepSeek-V4's paged FULL and SWA sub-allocators. Its compressed
    pools are addressed by the FULL page ids and carry their generations, and
    SWA pages come from the pool's full->SWA mapping (``pool_pages_for_range``).
    Not covered: other SWA pools, the per-request SWA ring, and translations
    other than the plain mapping gather."""
    import torch

    from decoupled_engine.srt.disaggregation.symmetric.export_table import (
        _is_dsv4_pool,
        _is_unified_kv,
    )

    get_kvcache = getattr(allocator, "get_kvcache", None)
    kvcache = get_kvcache() if callable(get_kvcache) else None
    if kvcache is None or not _is_dsv4_pool(kvcache):
        return "swa_pool"
    if getattr(allocator, "swa_req_ring", False):
        return "swa_ring"
    if not _plain_paged(allocator.swa_attn_allocator):
        return "generations"
    if _is_unified_kv(kvcache):
        # SWA lives in a per-request ring there: no SWA pages to read.
        return None
    mapping = getattr(kvcache, "full_to_swa_index_mapping", None)
    if (
        not isinstance(mapping, torch.Tensor)
        or mapping.dim() != 1
        or type(allocator).translate_loc_from_full_to_swa.__qualname__
        != _SWA_ALLOCATOR_TRANSLATE
        or type(kvcache).translate_loc_from_full_to_swa.__qualname__
        != _DSV4_POOL_TRANSLATE
    ):
        return "swa_mapping"
    return None


def draw_readback_stream(
    device_module: Any,
    forward_stream: Any,
    schedule_stream: Any,
    *,
    self_test: Optional[Callable[..., Tuple[bool, str]]] = None,
    max_redraws: int = 64,
) -> Tuple[Any, bool, int, str]:
    """A side stream for the readbacks. It must not be ``forward_stream`` or
    ``schedule_stream`` and (``self_test``, the loader's I9 check, run with the
    sleep on each) must not share an in-order hardware queue with either: the
    forward stream runs the forward in flight, and the schedule stream holds
    the WAR-barrier wait for it at every publication. Redraws up to
    ``max_redraws`` times, as the loader does with
    SGLANG_DSA_HOST_DEDUP_STREAM_REDRAW. Returns (stream, ok, redraws, why); a
    stream that still fails is returned anyway (its reads stay correct and may
    wait for the forward, as with the flag off)."""
    sleepers = (("forward_stream", forward_stream), ("schedule_stream", schedule_stream))

    def check(stream) -> Tuple[bool, str, bool]:
        handle = getattr(stream, "cuda_stream", None)
        if handle is not None:
            for name, other in sleepers:
                if handle == getattr(other, "cuda_stream", None):
                    return False, f"aliases {name}", True
        if self_test is None:
            return True, "no overlap self-test (not CUDA)", False
        whys = []
        for name, other in sleepers:
            try:
                ok, why = self_test(device_module, other, [stream])
            except Exception as e:  # noqa: BLE001 - reported, never retried
                return False, f"self-test error vs {name}: {e!r}", False
            if not ok:
                return False, f"shares a hardware queue with {name} ({why})", True
            whys.append(f"vs {name}: {why}")
        return True, "; ".join(whys), True

    stream = device_module.Stream()
    ok, why, retryable = check(stream)
    redraws = 0
    while not ok and retryable and redraws < max_redraws:
        stream = device_module.Stream()
        redraws += 1
        ok, why, retryable = check(stream)
    return stream, ok, redraws, why


def schedule_overlaps_forward(
    device_module: Any,
    forward_stream: Any,
    schedule_stream: Any,
    *,
    self_test: Optional[Callable[..., Tuple[bool, str]]] = None,
) -> Tuple[Optional[bool], str]:
    """Diagnostic for the start line: True when a copy on ``schedule_stream``
    ends while ``forward_stream`` sleeps (separate hardware queues). False:
    they share a queue, so the mark E completes only after the forward in
    flight and every read waits for it (correct, no gain). None: not checked."""
    if self_test is None:
        return None, "no overlap self-test (not CUDA)"
    handle = getattr(schedule_stream, "cuda_stream", None)
    if handle is not None and handle == getattr(forward_stream, "cuda_stream", None):
        return False, "schedule_stream aliases forward_stream"
    try:
        ok, why = self_test(device_module, forward_stream, [schedule_stream])
    except Exception as e:  # noqa: BLE001 - diagnostic only
        return None, f"self-test error: {e!r}"
    return bool(ok), why


class ExportPageReader:
    """Owner-side page ids and generations of a published chunk, read with
    copy-engine DMAs on ``stream`` after the newest pre-WAR mark (module
    docstring). One per scheduler; its reads run on the thread that created
    it (the scheduler thread)."""

    def __init__(
        self,
        *,
        device_module: Any,
        req_to_token_pool: Any,
        token_to_kv_pool_allocator: Any,
        stream: Any,
        check: bool = False,
        tp_rank: int = 0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.dm = device_module
        self.pool = req_to_token_pool
        self.allocator = token_to_kv_pool_allocator
        self.stream = stream
        self.check = bool(check)
        self.tp_rank = tp_rank
        self.clock = clock
        self.thread_ident = threading.get_ident()
        self.event = None
        self.event_seq = 0
        if not getattr(req_to_token_pool, "_track_row_writes", False):
            # The 6b row-write sequence (ReqToTokenPool, DecodeReqToTokenPool).
            # Kept when another reader enabled it already: a reset would move
            # the sequence numbers that reader snapshotted. A pool without it
            # stays untracked, and every read takes the flag-off path ("rows").
            enable = getattr(req_to_token_pool, "enable_row_write_tracking", None)
            if callable(enable):
                enable()
        self._ids_host = None
        self._gens_host = None
        self._map_host = None
        self._gen_cache_event: Any = None
        self._gen_cache: dict[int, np.ndarray] = {}
        self._gen_cache_bufs: dict[int, Any] = {}
        self._presize_host_buffers()
        self.stats: collections.Counter = collections.Counter()
        self.wait_ms_total = 0.0
        self.wait_ms_max = 0.0
        self._last_log = clock()

    @property
    def rows_tracked(self) -> bool:
        return bool(getattr(self.pool, "_track_row_writes", False))

    # -- loop side --------------------------------------------------------
    def mark(self, schedule_stream: Any) -> None:
        """Right before a WAR barrier (and before a threaded launch): the
        schedule stream's position and the row-write sequence number there."""
        ev = self.dm.Event()
        ev.record(schedule_stream)
        self.event = ev
        self._gen_cache.clear()
        self._gen_cache_event = ev
        seq = getattr(self.pool, "row_write_seq", None)
        self.event_seq = seq() if callable(seq) and self.rows_tracked else 0

    # -- publication side: ExportTable._make_chunk ---------------------------
    def read(
        self,
        *,
        req_to_token_pool: Any,
        token_to_kv_pool_allocator: Any,
        req: Any,
        token_start: int,
        token_end: int,
        page_size: int,
        swa_skip_before: int = 0,
    ) -> Optional[List[Any]]:
        """``pool_pages_for_range`` for ``_make_chunk``. Returns the pools, or
        None when the caller must run the flag-off path."""
        from decoupled_engine.srt.disaggregation.pull.api import PoolPages
        from decoupled_engine.srt.disaggregation.symmetric.export_table import (
            POOL_FULL,
            _dsv4_page_pools,
            _is_unified_kv,
            _sub_allocators,
            pool_pages_for_range,
        )

        if token_end <= token_start:
            return []
        why = self._unsupported(req_to_token_pool, token_to_kv_pool_allocator)
        if why is not None:
            self.stats["unsupported_" + why] += 1
            return None
        legacy_kwargs = dict(
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
            req=req,
            token_start=token_start,
            token_end=token_end,
            page_size=page_size,
            swa_skip_before=swa_skip_before,
        )
        row = int(req.req_pool_idx)
        if req_to_token_pool.row_written_after(row, self.event_seq):
            # Written after the mark: only the current stream orders after it.
            self.stats["legacy_rewritten"] += 1
            return pool_pages_for_range(**legacy_kwargs)

        t0 = time.perf_counter()
        self._note_gate()
        src = req_to_token_pool.req_to_token[row, token_start:token_end]
        ids_host = self._host_buffer("_ids_host", src)
        full_alloc, swa_alloc = _sub_allocators(token_to_kv_pool_allocator)
        if self._gen_cache_enabled():
            self._sync_gen_cache_event()
            dsts = [ids_host]
            srcs = [src]
            pending_gens: List[Tuple[int, Any]] = []
            gen_allocs = [full_alloc]
            if swa_alloc is not None and not _is_unified_kv(
                token_to_kv_pool_allocator.get_kvcache()
            ):
                gen_allocs.append(swa_alloc)
            seen_ids = set(self._gen_cache)
            for alloc in gen_allocs:
                alloc_id = id(alloc)
                if alloc_id not in seen_ids:
                    seen_ids.add(alloc_id)
                    gen = alloc._page_gen
                    buf = self._gen_cache_buf(alloc, gen)
                    dsts.append(buf)
                    srcs.append(gen)
                    pending_gens.append((alloc_id, buf))
            self._copy_all_and_wait(dsts, srcs)
            for alloc_id, buf in pending_gens:
                self._gen_cache[alloc_id] = buf.numpy()
                self.stats["gen_cache_fill"] += 1
        else:
            self._copy_and_wait(ids_host, src)
        ids = ids_host.numpy()
        pages = np.floor_divide(ids[::page_size], page_size)
        gens = self._generations(full_alloc, pages)
        if gens is None:
            # Not a valid page id: the flag-off read fails or succeeds as it
            # always did.
            self.stats["legacy_out_of_range"] += 1
            return pool_pages_for_range(**legacy_kwargs)
        full_pages = pages.tolist()
        pools = [PoolPages(pool=POOL_FULL, page_indices=full_pages, generations=gens)]
        if swa_alloc is not None:
            # DeepSeek-V4 (unsupported_reason admits no other hybrid pool): its
            # SWA pages, then the compressed pools on the FULL page ids, in
            # pool_pages_for_range's order.
            kvcache = token_to_kv_pool_allocator.get_kvcache()
            if not _is_unified_kv(kvcache):
                swa = self._swa_pool_pages(
                    kvcache, swa_alloc, ids, token_start, page_size, swa_skip_before
                )
                if swa is None:
                    self.stats["legacy_out_of_range"] += 1
                    return pool_pages_for_range(**legacy_kwargs)
                pools.append(swa)
            for pool in _dsv4_page_pools(kvcache):
                pools.append(
                    PoolPages(
                        pool=pool, page_indices=list(full_pages), generations=list(gens)
                    )
                )
        self._note_wait(t0, "reads")
        if self.check:
            ref = pool_pages_for_range(**legacy_kwargs)
            pools = self._checked(
                pools,
                ref,
                "rid=%s row=%d range=[%d,%d)"
                % (getattr(req, "rid", None), row, token_start, token_end),
            )
        self._maybe_log()
        return pools

    # -- publication side: the owner plane's Lease ------------------------
    def wrap_generation_of(
        self, inner: Callable[[str, Sequence[int]], List[int]]
    ) -> Callable[[str, Sequence[int]], List[int]]:
        """``GpuLeaseTable.wrap_generation_of`` hook: ``pin`` (CHUNK_READY) and
        ``current_generations`` (FINAL) on the scheduler thread read the FULL,
        compressed and SWA pools' generations with one span copy after the
        newest mark; anything else calls ``inner``
        (``export_table.make_generation_of``)."""

        def generation_of(pool: str, page_indices: Sequence[int]) -> List[int]:
            gens = self._lease_generations(pool, page_indices)
            if gens is None:
                return inner(pool, page_indices)
            if self.check:
                gens = self._checked(
                    gens, inner(pool, page_indices), "lease pool=%s" % pool
                )
            return gens

        return generation_of

    def _lease_generations(
        self, pool: str, page_indices: Sequence[int]
    ) -> Optional[List[int]]:
        """``export_table.make_generation_of`` from span copies: the FULL pool
        and the compressed pools on the FULL allocator, the SWA pool on the SWA
        allocator (per its allocator page); -1 ("no page on this side") reads
        as generation 0."""
        from decoupled_engine.srt.disaggregation.symmetric.export_table import (
            COMPRESSED_POOLS,
            POOL_FULL,
            POOL_SWA,
            _sub_allocators,
            _swa_pages_per_page,
        )

        full_alloc, swa_alloc = _sub_allocators(self.allocator)
        ratio = 1
        if pool == POOL_FULL or pool in COMPRESSED_POOLS.values():
            alloc = full_alloc
        elif pool == POOL_SWA and swa_alloc is not None:
            alloc = swa_alloc
        else:
            # State rows (generation 0 in the inner callback) and unknown pools.
            self.stats["lease_inner_pool"] += 1
            return None
        why = self._unsupported(self.pool, self.allocator)
        if why is not None:
            self.stats["lease_inner_" + why] += 1
            return None
        if alloc is swa_alloc:
            ratio = _swa_pages_per_page(self.allocator.get_kvcache(), full_alloc.page_size)
        pages = [int(p) for p in page_indices]
        live = np.asarray([p // ratio for p in pages if p >= 0], dtype=np.int64)
        if live.size == 0:
            return [0] * len(pages)
        t0 = time.perf_counter()
        self._note_gate()
        gens = self._generations(alloc, live)
        if gens is None:
            # An id outside the pool: the inner read fails or succeeds as it
            # always did.
            self.stats["lease_inner_out_of_range"] += 1
            return None
        self._note_wait(t0, "lease_reads")
        self._maybe_log()
        if live.size != len(pages):
            it = iter(gens)
            gens = [next(it) if p >= 0 else 0 for p in pages]
        return gens

    # -- helpers -----------------------------------------------------------
    def _unsupported(self, req_to_token_pool: Any, allocator: Any) -> Optional[str]:
        if threading.get_ident() != self.thread_ident:
            # The host buffers and the mark belong to the scheduler thread.
            return "other_thread"
        why = unsupported_reason(req_to_token_pool, allocator)
        if why is not None:
            return why
        if req_to_token_pool is not self.pool or allocator is not self.allocator:
            return "other_pool"
        if self.event is None:
            # No launch behind a barrier yet: nothing runs on the GPU that the
            # flag-off read could wait for.
            return "no_mark"
        return None

    def _gen_cache_enabled(self) -> bool:
        from decoupled_engine.srt.environ import envs

        return bool(envs.SGLANG_OPT_PUBLISH_READBACK_CACHE_GEN.get())

    def _sync_gen_cache_event(self) -> None:
        if self._gen_cache_event is not self.event:
            self._gen_cache.clear()
            self._gen_cache_event = self.event

    def _gen_cache_buf(self, allocator: Any, gen: Any) -> Any:
        import torch

        alloc_id = id(allocator)
        n = int(gen.shape[0])
        buf = self._gen_cache_bufs.get(alloc_id)
        if buf is None or buf.dtype != gen.dtype or buf.shape[0] < n:
            buf = torch.empty(n, dtype=gen.dtype, pin_memory=bool(gen.is_cuda))
            self._gen_cache_bufs[alloc_id] = buf
        return buf[:n]

    def _generations(self, allocator: Any, pages: np.ndarray) -> Optional[List[int]]:
        """Generations of ``pages`` (valid page ids, at least one) from one copy
        of their span of ``allocator._page_gen``; None if one is out of range."""
        if self._gen_cache_enabled():
            self._sync_gen_cache_event()
            alloc_id = id(allocator)
            cached = self._gen_cache.get(alloc_id)
            if cached is None:
                gen = allocator._page_gen
                buf = self._gen_cache_buf(allocator, gen)
                self._copy_and_wait(buf, gen)
                cached = buf.numpy()
                self._gen_cache[alloc_id] = cached
                self.stats["gen_cache_fill"] += 1
            else:
                self.stats["gen_cache_hit"] += 1
            lo, hi = int(pages.min()), int(pages.max())
            if lo < 0 or hi >= int(cached.shape[0]):
                return None
            return cached[pages].tolist()
        gen = allocator._page_gen
        lo, hi = int(pages.min()), int(pages.max())
        if lo < 0 or hi >= int(gen.shape[0]):
            return None
        span = gen[lo : hi + 1]
        gens_host = self._host_buffer("_gens_host", span)
        self._copy_and_wait(gens_host, span)
        return gens_host.numpy()[pages - lo].tolist()

    def _swa_pool_pages(
        self,
        kvcache: Any,
        swa_alloc: Any,
        ids: np.ndarray,
        token_start: int,
        page_size: int,
        swa_skip_before: int,
    ) -> Optional[Any]:
        """The SWA entry of ``pool_pages_for_range`` for a DeepSeek-V4 pool from
        host copies: the first token of each SWA page from ``cut`` on maps
        through ``full_to_swa_index_mapping`` (the pool's
        ``translate_loc_from_full_to_swa``) to its SWA page; pages below
        ``swa_skip_before`` read as -1 with generation 0. None if a position or
        page is outside its table."""
        from decoupled_engine.srt.disaggregation.pull.api import PoolPages
        from decoupled_engine.srt.disaggregation.symmetric.export_table import (
            POOL_SWA,
            _swa_pages_per_page,
        )

        swa_ratio = _swa_pages_per_page(kvcache, page_size)
        swa_page_tokens = page_size // swa_ratio
        n = int(ids.shape[0])
        cut = min(max(int(swa_skip_before) - token_start, 0), n)
        cut -= cut % swa_page_tokens
        mapped = self._mapping_at(
            kvcache.full_to_swa_index_mapping,
            ids[cut::swa_page_tokens].astype(np.int64),
        )
        if mapped is None:
            return None
        swa_pages = [-1] * (cut // swa_page_tokens) + np.floor_divide(
            mapped, swa_page_tokens
        ).tolist()
        live = [p for p in swa_pages if p >= 0]
        live_gens: List[int] = []
        if live:
            live_gens = self._generations(
                swa_alloc, np.asarray([p // swa_ratio for p in live], dtype=np.int64)
            )
            if live_gens is None:
                return None
        return PoolPages(
            pool=POOL_SWA,
            page_indices=swa_pages,
            generations=[0] * (len(swa_pages) - len(live)) + live_gens,
        )

    def _mapping_at(self, mapping: Any, positions: np.ndarray) -> Optional[np.ndarray]:
        """``mapping[positions]`` on the host. The mapping spans the whole FULL
        pool (tens of millions of entries for DeepSeek-V4), so the positions are
        merged into spans of nearby ones (gaps up to MAPPING_SPAN_GAP entries)
        and each span is one DMA; None if a position is out of range."""
        if positions.size == 0:
            return np.zeros(0, dtype=np.int64)
        if int(positions.min()) < 0 or int(positions.max()) >= int(mapping.shape[0]):
            return None
        order = np.unique(positions)
        starts, ends = [int(order[0])], []
        for prev, cur in zip(order[:-1].tolist(), order[1:].tolist()):
            if cur - prev > MAPPING_SPAN_GAP:
                ends.append(prev)
                starts.append(cur)
        ends.append(int(order[-1]))
        lengths = [e - s + 1 for s, e in zip(starts, ends)]
        host = self._host_buffer("_map_host", mapping[: sum(lengths)])
        offsets = np.cumsum([0] + lengths[:-1])
        self._copy_all_and_wait(
            [host[o : o + k] for o, k in zip(offsets.tolist(), lengths)],
            [mapping[s : e + 1] for s, e in zip(starts, ends)],
        )
        span = np.searchsorted(np.asarray(starts), positions, side="right") - 1
        return host.numpy()[offsets[span] + positions - np.asarray(starts)[span]].astype(
            np.int64
        )

    def _presize_host_buffers(self) -> None:
        """Size the host buffers once: a whole request row and all
        page-generation counters (FULL and SWA), so no read allocates (pinned
        when the source is on the GPU). The mapping buffer starts small and
        grows to the largest set of spans read."""
        import torch

        from decoupled_engine.srt.disaggregation.symmetric.export_table import (
            _sub_allocators,
        )

        rows = getattr(self.pool, "req_to_token", None)
        if isinstance(rows, torch.Tensor) and rows.dim() >= 1:
            self._ids_host = torch.empty(
                int(rows.shape[-1]), dtype=rows.dtype, pin_memory=bool(rows.is_cuda)
            )
        gens = [
            getattr(a, "_page_gen", None)
            for a in _sub_allocators(self.allocator)
            if a is not None
        ]
        gens = [g for g in gens if isinstance(g, torch.Tensor) and g.dim() == 1]
        if gens:
            self._gens_host = torch.empty(
                max(int(g.shape[0]) for g in gens),
                dtype=gens[0].dtype,
                pin_memory=bool(gens[0].is_cuda),
            )
        if self._gen_cache_enabled():
            for alloc in _sub_allocators(self.allocator):
                if alloc is None:
                    continue
                gen = getattr(alloc, "_page_gen", None)
                if isinstance(gen, torch.Tensor) and gen.dim() == 1:
                    self._gen_cache_buf(alloc, gen)

    def _host_buffer(self, name: str, like: Any) -> Any:
        """A host buffer of ``like``'s dtype and length, pinned when ``like``
        is on the GPU. Sized at install; grown by powers of two only if a
        source outgrows it (every copy into it is waited for before the next
        read)."""
        import torch

        n = int(like.shape[0])
        buf = getattr(self, name)
        if buf is None or buf.dtype != like.dtype or buf.shape[0] < n:
            cap = 1 << max(10, (n - 1).bit_length())
            buf = torch.empty(cap, dtype=like.dtype, pin_memory=bool(like.is_cuda))
            setattr(self, name, buf)
            self.stats["buffer_grow"] += 1
        return buf[:n]

    def _copy_and_wait(self, dst: Any, src: Any) -> None:
        """One DMA on the side stream, ordered after the newest mark, then a
        host wait for it alone."""
        self._copy_all_and_wait([dst], [src])

    def _copy_all_and_wait(self, dsts: List[Any], srcs: List[Any]) -> None:
        """DMAs on the side stream, ordered after the newest mark, then one
        host wait for them."""
        self.stream.wait_event(self.event)
        with self.dm.stream(self.stream):
            for dst, src in zip(dsts, srcs):
                dst.copy_(src, non_blocking=True)
            done = self.dm.Event()
            done.record(self.stream)
        done.synchronize()

    def _note_gate(self) -> None:
        """Diagnostic only: the mark not reached yet (the copies wait for it)."""
        query = getattr(self.event, "query", None)
        if callable(query) and not query():
            self.stats["gate_pending"] += 1

    def _note_wait(self, t0: float, kind: str) -> None:
        wait_ms = (time.perf_counter() - t0) * 1e3
        self.stats[kind] += 1
        self.wait_ms_total += wait_ms
        self.wait_ms_max = max(self.wait_ms_max, wait_ms)
        if wait_ms > SLOW_READ_MS:
            self.stats["slow_reads"] += 1

    def _checked(self, got: Any, ref: Any, what: str) -> Any:
        """Check mode: the legacy value wins on a mismatch."""
        if got == ref:
            self.stats["check_ok"] += 1
            return got
        self.stats["check_mismatch"] += 1
        logger.error(
            "SYMMETRIC_PUBLISH_ASYNC_READBACK check mismatch rank=%d (%s): "
            "async=%s legacy=%s; using the legacy read",
            self.tp_rank,
            what,
            str(got)[:400],
            str(ref)[:400],
        )
        return ref

    def stats_line(self) -> str:
        def group(prefix: str) -> dict:
            return {
                k[len(prefix) :]: v
                for k, v in sorted(self.stats.items())
                if k.startswith(prefix)
            }

        # 6a-sym seed counters, read only if the module is loaded (no import).
        seed = getattr(sys.modules.get(_SEED_STATS_MODULE), "_SYM_SEED_STATS", {})
        return (
            "SYMMETRIC_PUBLISH_ASYNC_READBACK rank=%d reads=%d lease_reads=%d "
            "legacy_rewritten=%d legacy_out_of_range=%d unsupported=%s "
            "lease_inner=%s gate_pending=%d wait_ms_total=%.1f "
            "wait_ms_max=%.2f slow_reads=%d check_ok=%d check_mismatch=%d "
            "seed_async=%d seed_blocking=%d"
            % (
                self.tp_rank,
                self.stats["reads"],
                self.stats["lease_reads"],
                self.stats["legacy_rewritten"],
                self.stats["legacy_out_of_range"],
                group("unsupported_"),
                group("lease_inner_"),
                self.stats["gate_pending"],
                self.wait_ms_total,
                self.wait_ms_max,
                self.stats["slow_reads"],
                self.stats["check_ok"],
                self.stats["check_mismatch"],
                seed.get("async", 0),
                seed.get("blocking", 0),
            )
        )

    def _maybe_log(self) -> None:
        """Every rank: the smoke gate reads wait_ms_max and slow_reads per
        rank."""
        now = self.clock()
        if now - self._last_log < LOG_EVERY_S:
            return
        self._last_log = now
        logger.info(self.stats_line())
