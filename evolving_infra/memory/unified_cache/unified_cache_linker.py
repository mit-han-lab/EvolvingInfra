"""Direct L3 / Unified Shared L2 support for :class:`UnifiedRadixCache`.

Links the cache's device pools straight to an external KV store (e.g. Mooncake
Shared L2 over GPUDirect RDMA), with no local Python host tier in between.

* :class:`UnifiedCacheLinker` -- the transport interface a backend implements.
* :class:`UnifiedCacheLinkerWrapper` -- the tree-side flow that drives it,
  including:
  - SWA branch replay on first-time mid-prompt branches (reusing FULL KV up to
    one SWA window before the branch instead of dropping the whole prefix);
  - Lookahead async prefetch (hiding ~8-15 ms RDMA behind the running prefill
    forward into request-private GPU slots); and
  - Decode delta-only output sharing (offloading ONLY newly generated output
    pages + trailing SWA from Decode GPU HBM into Shared L2 with zero GIL stall).

A load lands in device slots private to the loading request and joins the tree
only when that request inserts it like any computed KV. A failed load therefore
reaches nothing but its own requests, which the scheduler aborts.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, NamedTuple, Optional

import torch

from decoupled_engine.srt.environ import envs
from decoupled_engine.srt.mem_cache.base_prefix_cache import (
    DecLockRefParams,
    MatchResult,
)
from decoupled_engine.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from decoupled_engine.srt.mem_cache.radix_cache import RadixKey
from decoupled_engine.srt.mem_cache.unified_cache.components import (
    ComponentType,
    ExternalLinkerLoadPhase,
    LinkerTransferPhase,
    TreeComponent,
)
from decoupled_engine.srt.mem_cache.utils import get_storage_hash_str
from decoupled_engine.srt.utils import get_device_module

if TYPE_CHECKING:
    from decoupled_engine.srt.managers.schedule_batch import Req
    from decoupled_engine.srt.mem_cache.unified_cache.unified_tree_core_interface import NodeId
    from decoupled_engine.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

logger = logging.getLogger(__name__)
device_module = get_device_module()

_EXTERNAL_LINKER_SUPPORTED_COMPONENTS = frozenset(
    {
        ComponentType.FULL,
        ComponentType.SWA,
        ComponentType.MAMBA,
    }
)


class LayerWiseLoadCounter:
    """CPU completion counter compatible with KV pools' layer wait hook.

    A failed layer does not raise into the forward that waits on it: the
    forward runs on whatever the slots hold, and :meth:`finish` reports the
    failure afterwards so the scheduler can abort the loading requests before
    their output is used.
    """

    def __init__(
        self,
        num_layers: int,
        on_layer_ready: Optional[Callable[[int, int], None]] = None,
    ):
        self.num_layers = num_layers
        self.on_layer_ready = on_layer_ready
        self.producer_index = -1
        self.consumer_index = -1
        self.futures: dict[int, list[Future]] = {}

    def update_producer(self) -> int:
        self.producer_index += 1
        self.futures[self.producer_index] = [Future() for _ in range(self.num_layers)]
        return self.producer_index

    def set_consumer(self, index: int) -> None:
        self.consumer_index = index

    def complete(self, index: int, layer: int) -> None:
        self.futures[index][layer].set_result(None)

    def fail(self, index: int, error: BaseException) -> None:
        for future in self.futures.get(index, ()):
            if not future.done():
                future.set_exception(error)

    def wait_until(self, threshold: int) -> None:
        index = self.consumer_index
        futures = self.futures.get(index)
        if futures is None:
            return
        # Blocks until the layer resolves; a failure is reported by finish().
        futures[threshold].exception()
        # Runs on failure too: an MLA dedup source must still issue the layer
        # broadcast its peers are waiting for.
        if self.on_layer_ready is not None:
            self.on_layer_ready(index, threshold)

    def finish(self, index: int) -> bool:
        """Wait for every layer of batch ``index``; True when all of them landed."""
        futures = self.futures.get(index)
        if futures is None:
            return True
        # Wait before dropping the entry: the load thread still completes the
        # layers the forward never waited on through it.
        landed = all(future.exception() is None for future in futures)
        del self.futures[index]
        return landed

    def reset(self) -> None:
        self.producer_index = -1
        self.consumer_index = -1
        self.futures.clear()


class UnifiedCacheLinker(ABC):
    """External KV store reached directly from the device pools.

    Out-of-tree linkers are constructed per worker as
    ``Linker(server_args, params, components=..., extra_config=..., forward_stream=...)``.
    Store ``forward_stream`` and use ``record_offload_ready()`` to gate offloads.
    ``layer_done_counter`` provides ``set_consumer(index)`` and
    ``wait_until(layer)``. Report completion only after device copies finish.
    """

    layer_done_counter: object
    pools: dict[PoolName, object]
    # The stream the forward writes the device pools on; None when the current
    # stream is the pages' only writer.
    forward_stream: Optional[torch.cuda.Stream] = None

    def record_offload_ready(self) -> list[torch.cuda.Event]:
        """Record the events an offload waits on before it reads device pages.

        The current stream has computed which pages to offload, and the forward
        stream may still be writing them: prefill read-done lets the scheduler's
        stream run ahead of the forward that fills a stashed chunk.
        """
        indices_ready = device_module.Event()
        indices_ready.record()
        events = [indices_ready]
        if self.forward_stream is not None:
            kv_written = device_module.Event()
            kv_written.record(self.forward_stream)
            events.append(kv_written)
        return events

    @abstractmethod
    def lookup(self, rid: str, transfers: list[PoolTransfer]) -> list[int]:
        """Return every prefix length (in pages) that is fully restorable."""

    @abstractmethod
    def load(self, rid: str, transfers: list[PoolTransfer]) -> bool:
        """Queue a load into the given device indices."""

    @abstractmethod
    def start_layer_wise_loading(self) -> int:
        """Start queued loads and return the layer-counter consumer index."""

    @abstractmethod
    def finish_layer_wise_loading(self, counter_index: int) -> bool:
        """Wait until the batch started as ``counter_index`` stops writing to
        device memory; True when every layer landed."""

    @abstractmethod
    def cancel_queued_load(self, rid: str) -> bool:
        """Cancel a load that has not started yet."""

    @abstractmethod
    def offload(
        self, transfers: list[PoolTransfer], session_id: Optional[str] = None
    ) -> bool:
        """Queue every transfer for atomic persistence."""

    @abstractmethod
    def num_completed_offloads(self) -> int:
        """Return the number of completed offloads waiting to be consumed."""

    @abstractmethod
    def pop_completed_offload(self) -> bool:
        """Consume the oldest completed offload and return its result."""

    @abstractmethod
    def reset(self) -> None:
        """Quiesce all transfers and reset backend state before returning."""

    @abstractmethod
    def close(self) -> None:
        """Quiesce all transfers and release backend resources."""


class ExternalCacheHitMarker(NamedTuple):
    """What ``match`` found in the external store, consumed by ``load_back``."""

    tail_hashes: list[str]
    device_hit_len: int
    swa_branch_replay: bool = False
    swa_branch_seqlen: Optional[int] = None
    key_len: int = 0
    swa_host_hit_length: int = 0
    mamba_host_hit_length: int = 0


class _PendingOffload(NamedTuple):
    lock_node_id: NodeId
    lock_params: DecLockRefParams
    publish_node_ids: list[NodeId]


@dataclass
class _PrefetchedEntry:
    """Private GPU slots already populated (or being populated) by lookahead RDMA."""

    rid: str
    device_hit_len: int
    prefix_len: int
    hit_tokens: int
    swa_host_hit_length: int
    mamba_host_hit_length: int
    swa_branch_replay: bool
    swa_branch_seqlen: Optional[int]
    component_transfers: list[tuple[TreeComponent, PoolTransfer]]
    full_indices: torch.Tensor
    req: Any


@dataclass
class _DeltaReleasePayload:
    """Detached Decode GPU slots released back to the allocator after delta offload."""

    full_indices: torch.Tensor
    swa_dead_lo: int
    swa_evicted_seqlen: int
    delta_start: int
    delta_end: int


class UnifiedCacheLinkerWrapper:
    """Drives an external KV store on behalf of one :class:`UnifiedRadixCache`."""

    def __init__(
        self,
        cache: UnifiedRadixCache,
        cache_linker: UnifiedCacheLinker,
    ):
        unsupported = set(cache.tree_components) - _EXTERNAL_LINKER_SUPPORTED_COMPONENTS
        if unsupported:
            names = ", ".join(
                component.name for component in sorted(unsupported, key=int)
            )
            raise ValueError(
                "External cache linker supports only Full, SWA and Mamba tree "
                f"components; unsupported: {names}"
            )

        self.cache = cache
        self.cache_linker = cache_linker
        swa = cache.components.get(ComponentType.SWA)
        # A store without SWA pages tombstones restored tails instead.
        self._swa_component = swa
        self._skip_swa = swa is not None and PoolName.SWA not in cache_linker.pools
        self._components = tuple(
            component
            for component in cache._components_tuple
            if not (self._skip_swa and component is swa)
        )
        # SWA branch replay on external linker: when FULL exists up to F pages
        # without a trailing SWA checkpoint at F, back off ceil(W/P) pages and
        # replay SWA instead of discarding all F cached pages.
        self._swa_replay_pages = (
            max(1, (swa.sliding_window_size + cache.page_size - 1) // cache.page_size)
            if swa is not None and swa.sliding_window_size
            else 0
        )
        self._enable_swa_branch_replay = bool(
            swa is not None
            and not self._skip_swa
            and self._swa_replay_pages > 0
            and envs.SGLANG_MOONCAKE_LINKER_SWA_BRANCH_REPLAY.get()
        )
        # Skip persisting/querying giant SWA pages in the external L2 store when
        # SWA branch replay can reconstruct the 1-page window on L2 hits.
        self._skip_external_swa_store = bool(
            swa is not None
            and not self._skip_swa
            and self._enable_swa_branch_replay
            and envs.SGLANG_MOONCAKE_LINKER_SKIP_SWA.get()
        )
        self._lookup_components = (
            tuple(c for c in self._components if c.component_type != ComponentType.SWA)
            if self._skip_external_swa_store
            else self._components
        )
        # rid -> what match found, consumed by the next init_load_back.
        self.hit_markers: dict[str, ExternalCacheHitMarker] = {}
        # Deterministic per-request miss memoization: rid -> (device_hit_len, key_len)
        # so repeated waiting-queue scans (calc_priority, chunk-share, lookahead)
        # issue at most ONE remote lookup RPC per request instead of 20-50x.
        self.miss_cache: dict[str, tuple[int, int]] = {}
        # Background async pre-lookup state: overlaps waiting-queue ExistKey RPCs
        # and tail SHA256 hashing with GPU forward execution.
        # Keyed by (rid, device_hit_len, key_len, last_hash) for exact match safety.
        self._prelookup_executor: Optional[ThreadPoolExecutor] = None
        self._prelookup_futures: dict[
            tuple[str, int, int, Optional[str]],
            Future[tuple[list[str], list[int], int]],
        ] = {}
        self._prelookup_rids: dict[str, tuple[str, int, int, Optional[str]]] = {}
        # Requests already proven full-L1-hit (tail_len == 0) during prelookup scan:
        # skipped in O(1) on subsequent steps without re-copying RadixKey token lists.
        self._prelookup_skip: set[str] = set()
        # Requests loading in the batch being built, then its counter index once
        # the batch starts; finish_loads consumes both after its forward.
        self.inflight_load_rids: list[str] = []
        # Requests whose lookahead prefetch already landed before admission.
        self.prefetched_admitted_rids: list[str] = []
        # Loaded tails stay outside the tree until their forward completes.
        self.private_load_indices: dict[str, torch.Tensor] = {}
        # rid -> page-aligned prefix length already loaded from the external store,
        # used to suppress redundant re-offloads during checkpoint_into_tree.
        self.loaded_prefix_lens: dict[str, int] = {}
        self.inflight_load_index = -1
        # Lookahead async prefetch state.
        self.staging_prefetches: dict[str, _PrefetchedEntry] = {}
        self.inflight_prefetches: dict[str, _PrefetchedEntry] = {}
        self.ready_prefetches: dict[str, _PrefetchedEntry] = {}
        self._prefetch_future: Optional[Future] = None
        # Offloads in flight, each holding a lock on its node until it lands.
        self.pending_offloads: list[_PendingOffload] = []

        cache.tree_core.enable_external_cache_linker = True
        cache.write_through_threshold = 1

    @property
    def layer_done_counter(self) -> object:
        return self.cache_linker.layer_done_counter

    def has_hit(self, rid: str) -> bool:
        return rid in self.hit_markers or rid in self.ready_prefetches

    def get_loaded_prefix_len(self, rid: str) -> int:
        return self.loaded_prefix_lens.get(rid, 0)

    def _bump_linker_stat(self, key: str, delta: int) -> None:
        stats = getattr(self.cache_linker, "stats", None)
        if isinstance(stats, dict) and key in stats:
            stats[key] += delta

    def _node_token_span(self, node: Any) -> tuple[int, int]:
        """Return ``(start_token, end_token)`` of ``node`` along the root path."""
        end = 0
        cur = node
        root = self.cache.tree_core.root_node
        while cur is not None and cur is not root:
            end += len(cur.key)
            cur = cur.parent
        return end - len(node.key), end

    # ---- match: probe the remote store and report host_hit_length ----

    def match(self, key: RadixKey, req: Req, result: MatchResult) -> MatchResult:
        cache = self.cache
        page = cache.page_size
        device_hit_len = result.device_prefix_len

        # Fast path: lookahead prefetch already completed for this request into
        # private GPU HBM slots — zero Mooncake RPC!
        ready = self.ready_prefetches.get(req.rid)
        if ready is not None:
            if ready.device_hit_len == device_hit_len:
                return result._replace(
                    last_host_node=result.best_match_node,
                    host_hit_length=ready.hit_tokens,
                    swa_host_hit_length=max(
                        result.swa_host_hit_length, ready.swa_host_hit_length
                    ),
                    mamba_host_hit_length=max(
                        result.mamba_host_hit_length, ready.mamba_host_hit_length
                    ),
                    swa_branching_seqlen=(
                        ready.swa_branch_seqlen
                        if ready.swa_branch_replay
                        else result.swa_branching_seqlen
                    ),
                    swa_branch_replay=ready.swa_branch_replay,
                )
            # Device L1 tree changed underneath the prefetched anchor: drop stale
            # prefetch cleanly and fall through to a fresh lookup.
            self._abort_prefetched_entry(self.ready_prefetches.pop(req.rid))

        staged = self.staging_prefetches.get(req.rid)
        if staged is not None and staged.device_hit_len == device_hit_len:
            self._bump_linker_stat("lookup_memo_hits", 1)
            return result._replace(
                last_host_node=result.best_match_node,
                host_hit_length=staged.hit_tokens,
                swa_host_hit_length=max(
                    result.swa_host_hit_length, staged.swa_host_hit_length
                ),
                mamba_host_hit_length=max(
                    result.mamba_host_hit_length, staged.mamba_host_hit_length
                ),
                swa_branching_seqlen=(
                    staged.swa_branch_seqlen
                    if staged.swa_branch_replay
                    else result.swa_branching_seqlen
                ),
                swa_branch_replay=staged.swa_branch_replay,
            )

        key, _ = key.maybe_to_bigram_view(cache.tree_core.is_eagle)
        key_len = len(key)
        prompt_pages = key_len // page if page > 0 else 0
        if device_hit_len >= key_len:
            if (
                not cache.tree_core.is_eagle
                and prompt_pages > 0
                and device_hit_len == prompt_pages * page
            ):
                tail_h = self.cache.get_last_hash_value(result.last_device_node)
                if isinstance(tail_h, str) and len(tail_h) == 64:
                    req.decode_delta_prompt_tail_hash = tail_h
                    req.decode_delta_prompt_tail_pages = prompt_pages
            return result

        # Deterministic per-request memoization (100% rank-consensus safe):
        # reuse prior external lookup for the exact same (rid, device_hit_len, key_len)
        # without issuing redundant Mooncake Master RPCs on every scheduler pass.
        cached_hit = self.hit_markers.get(req.rid)
        if (
            cached_hit is not None
            and cached_hit.device_hit_len == device_hit_len
            and cached_hit.key_len == key_len
        ):
            self._bump_linker_stat("lookup_memo_hits", 1)
            return result._replace(
                last_host_node=result.best_match_node,
                host_hit_length=len(cached_hit.tail_hashes) * page,
                swa_host_hit_length=max(
                    result.swa_host_hit_length, cached_hit.swa_host_hit_length
                ),
                mamba_host_hit_length=max(
                    result.mamba_host_hit_length, cached_hit.mamba_host_hit_length
                ),
                swa_branching_seqlen=(
                    cached_hit.swa_branch_seqlen
                    if cached_hit.swa_branch_replay
                    else result.swa_branching_seqlen
                ),
                swa_branch_replay=cached_hit.swa_branch_replay,
            )

        if self.miss_cache.get(req.rid) == (device_hit_len, key_len):
            self._bump_linker_stat("lookup_memo_misses", 1)
            return result

        last_hash = (
            self.cache.get_last_hash_value(result.last_device_node)
            if device_hit_len > 0
            else None
        )
        if device_hit_len > 0 and last_hash is None:
            return result

        pre_key = (req.rid, device_hit_len, key_len, last_hash)
        pre_fut = self._prelookup_futures.pop(pre_key, None)
        if pre_fut is not None and self._prelookup_rids.get(req.rid) == pre_key:
            self._prelookup_rids.pop(req.rid, None)

        pre_result = None
        if pre_fut is not None:
            try:
                pre_result = pre_fut.result()
            except BaseException:
                logger.debug(
                    "Background prelookup failed for rid=%s; falling back synchronously",
                    req.rid,
                    exc_info=True,
                )
                pre_result = None

        total_tail_pages = (key_len - device_hit_len) // page
        if total_tail_pages <= 0:
            if (
                not cache.tree_core.is_eagle
                and prompt_pages > 0
                and device_hit_len == prompt_pages * page
                and isinstance(last_hash, str)
                and len(last_hash) == 64
            ):
                req.decode_delta_prompt_tail_hash = last_hash
                req.decode_delta_prompt_tail_pages = prompt_pages
            return result

        if pre_result is not None:
            tail_hashes, restorable, local_full_pages = pre_result
            if not tail_hashes:
                return result
            by_pool = {}
            for component in self._lookup_components:
                transfer = component.build_external_linker_transfer(
                    LinkerTransferPhase.LOOKUP, None, tail_hashes
                )
                if transfer is None:
                    return result
                by_pool[transfer.name] = transfer
            self._bump_linker_stat("lookup_prelookup_hits", 1)
        else:
            # Fast-miss / short-delta head probe for long uncached tails (>64 pages = 16K
            # tokens): hash & probe ONLY the leading `probe_pages` pages first (~0.2 ms).
            # Cold prompts (page 0 missing) and short Decode-delta hits on long user turns
            # finish in one tiny RPC without hashing or transmitting 64..3000 tail keys.
            probe_pages = max(16, self._swa_replay_pages + 4)
            if total_tail_pages > max(64, probe_pages * 2):
                probe_end = device_hit_len + probe_pages * page
                probe_hashes = get_storage_hash_str(
                    key[device_hit_len:probe_end],
                    last_hash,
                    page_size=page,
                )
                if not probe_hashes:
                    return result
                probe_transfers = []
                for component in self._lookup_components:
                    transfer = component.build_external_linker_transfer(
                        LinkerTransferPhase.LOOKUP, None, probe_hashes
                    )
                    if transfer is None:
                        return result
                    probe_transfers.append(transfer)
                probe_restorable, probe_full_pages = self._call_lookup(
                    req.rid, probe_transfers
                )
                # Confirm whether FULL continues past the probe window: if full_pages
                # wasn't returned by a custom linker (0 while exact hits exist), infer
                # from max(probe_restorable).
                effective_probe_len = max(
                    probe_full_pages, max(probe_restorable, default=0)
                )
                if effective_probe_len < len(probe_hashes):
                    self._bump_linker_stat("lookup_fast_miss_probes", 1)
                    tail_hashes = probe_hashes
                    by_pool = {t.name: t for t in probe_transfers}
                    restorable = probe_restorable
                    local_full_pages = probe_full_pages
                else:
                    # Deep L2 hit: hash only the remaining suffix starting from
                    # probe_hashes[-1] (zero redundant SHA256 of the head probe).
                    tail_end = device_hit_len + total_tail_pages * page
                    suffix_hashes = get_storage_hash_str(
                        key[probe_end:tail_end],
                        probe_hashes[-1],
                        page_size=page,
                    )
                    tail_hashes = probe_hashes + suffix_hashes
                    lookup_transfers = []
                    for component in self._lookup_components:
                        transfer = component.build_external_linker_transfer(
                            LinkerTransferPhase.LOOKUP, None, tail_hashes
                        )
                        if transfer is None:
                            return result
                        lookup_transfers.append(transfer)
                    by_pool = {t.name: t for t in lookup_transfers}
                    restorable, local_full_pages = self._call_lookup(
                        req.rid, lookup_transfers
                    )
            else:
                tail_hashes = self._tail_hashes(key, result, device_hit_len)
                if not tail_hashes:
                    return result

                lookup_transfers = []
                for component in self._lookup_components:
                    transfer = component.build_external_linker_transfer(
                        LinkerTransferPhase.LOOKUP, None, tail_hashes
                    )
                    if transfer is None:
                        return result
                    lookup_transfers.append(transfer)
                by_pool = {transfer.name: transfer for transfer in lookup_transfers}
                restorable, local_full_pages = self._call_lookup(
                    req.rid, lookup_transfers
                )

        # Cache the last full-page prompt hash on `req` for zero-cost P->D handoff
        # when `tail_hashes` covers the full prompt tail (99%+ of requests).
        if (
            not cache.tree_core.is_eagle
            and prompt_pages > 0
            and len(tail_hashes) == total_tail_pages
            and device_hit_len + len(tail_hashes) * page == prompt_pages * page
        ):
            tail_h = tail_hashes[-1]
            if isinstance(tail_h, str) and len(tail_h) == 64:
                req.decode_delta_prompt_tail_hash = tail_h
                req.decode_delta_prompt_tail_pages = prompt_pages

        # Tail-relative: page 0 of `tail_hashes` is the first uncached page.
        # Always size the consensus mask to `total_tail_pages` so TP ranks match
        # even if one rank short-circuited via the head probe.
        exact_pages = self._sync_restorable_prefix(
            restorable,
            num_pages=total_tail_pages,
            device_hit_pages=0,
        )

        use_swa_replay = False
        hit_pages = exact_pages
        swa_branch_seqlen = None
        if self._enable_swa_branch_replay and local_full_pages > 0:
            full_pages = self._sync_full_prefix_pages(local_full_pages)
            replay_hit_pages = full_pages - self._swa_replay_pages
            if replay_hit_pages > exact_pages:
                hit_pages = replay_hit_pages
                use_swa_replay = True
                swa_branch_seqlen = device_hit_len + full_pages * page
        elif self._enable_swa_branch_replay:
            # Every rank must enter the same collective.
            self._sync_full_prefix_pages(0)

        if hit_pages == 0:
            self.hit_markers.pop(req.rid, None)
            if len(self.miss_cache) >= 8192:
                self.miss_cache.pop(next(iter(self.miss_cache)))
            self.miss_cache[req.rid] = (device_hit_len, key_len)
            return result
        self.miss_cache.pop(req.rid, None)
        self._bump_linker_stat(
            "swa_branch_replays" if use_swa_replay else "exact_hits", 1
        )
        hit_tokens = hit_pages * page

        swa_transfer = by_pool.get(PoolName.SWA)
        swa_host_hit_length = (
            min(len(swa_transfer.keys), hit_pages) * page
            if (swa_transfer is not None and not use_swa_replay)
            else 0
        )
        # Mamba keeps a single state slot per node, so a hit is worth one slot.
        mamba_host_hit_length = 1 if PoolName.MAMBA in by_pool else 0

        self.hit_markers[req.rid] = ExternalCacheHitMarker(
            tail_hashes=list(tail_hashes[:hit_pages]),
            device_hit_len=device_hit_len,
            swa_branch_replay=use_swa_replay,
            swa_branch_seqlen=swa_branch_seqlen,
            key_len=key_len,
            swa_host_hit_length=swa_host_hit_length,
            mamba_host_hit_length=mamba_host_hit_length,
        )
        return result._replace(
            last_host_node=result.best_match_node,
            host_hit_length=hit_tokens,
            swa_host_hit_length=max(result.swa_host_hit_length, swa_host_hit_length),
            mamba_host_hit_length=max(
                result.mamba_host_hit_length, mamba_host_hit_length
            ),
            swa_branching_seqlen=(
                swa_branch_seqlen if use_swa_replay else result.swa_branching_seqlen
            ),
            swa_branch_replay=use_swa_replay,
        )

    def _sync_full_prefix_pages(self, full_pages: int) -> int:
        t = torch.tensor([int(full_pages)], dtype=torch.int)
        self.cache._all_reduce_attn_groups(t, torch.distributed.ReduceOp.MIN)
        return int(t.item())

    def _sync_restorable_prefix(
        self, restorable: list[int], *, num_pages: int, device_hit_pages: int
    ) -> int:
        """Intersect the per-rank sets of restorable prefix lengths and return the
        longest one, or 0 when the ranks share none beyond the device prefix."""
        mask = torch.zeros(num_pages + 1, dtype=torch.int)
        for pages in restorable:
            if device_hit_pages < pages <= num_pages:
                mask[pages] = 1
        self.cache._all_reduce_attn_groups(mask, torch.distributed.ReduceOp.MIN)
        common = mask.nonzero()
        if common.numel() == 0:
            return 0
        return int(common[-1].item())

    def _call_lookup(
        self, rid: str, lookup_transfers: list[PoolTransfer]
    ) -> tuple[list[int], int]:
        lookup_with_full = getattr(self.cache_linker, "lookup_with_full_prefix", None)
        if self._skip_external_swa_store:
            # SWA is intentionally not persisted in L2; treat every FULL hit as
            # an SWA-branch-replay candidate (replays ceil(W/P) = 1 page).
            if lookup_with_full is not None:
                restorable, full_pages = lookup_with_full(rid, lookup_transfers)
                return [], max(full_pages, max(restorable, default=0))
            restorable = self.cache_linker.lookup(rid, lookup_transfers)
            return [], max(restorable, default=0)
        if lookup_with_full is not None:
            tail_win = (
                (self._swa_replay_pages + 2) if self._enable_swa_branch_replay else 0
            )
            if tail_win > 0:
                try:
                    return lookup_with_full(
                        rid, lookup_transfers, trailing_tail_window=tail_win
                    )
                except TypeError:
                    pass
            return lookup_with_full(rid, lookup_transfers)
        return self.cache_linker.lookup(rid, lookup_transfers), 0

    def _peek_device_prefix(self, key: RadixKey) -> tuple[int, Optional[str]]:
        """Read-only walk of the local L1 device tree returning ``(device_hit_len, last_hash)``
        without splitting or mutating any tree nodes."""
        tree_core = self.cache.tree_core
        page = self.cache.page_size
        swa_comp = self._swa_component
        node = tree_core.root_node
        key_offset = 0
        best_len = 0
        best_hash: Optional[str] = None
        while key_offset + page <= len(key):
            child_key = key.child_key_at(key_offset, page)
            child = node.children.get(child_key)
            if child is None or child.evicted:
                break
            prefix_len = child.key.match_at(key, key_offset, page_size=page)
            if prefix_len <= 0:
                break
            full_ok = child.component_data[ComponentType.FULL].value is not None
            swa_ok = (
                swa_comp is None
                or self._skip_swa
                or child.component_data[ComponentType.SWA].value is not None
            )
            if full_ok and swa_ok:
                if prefix_len == len(child.key):
                    best_len = key_offset + prefix_len
                    best_hash = child.get_last_hash_value()
                else:
                    pages = prefix_len // page
                    if pages > 0 and child.hash_value and len(child.hash_value) >= pages:
                        best_len = key_offset + pages * page
                        best_hash = child.hash_value[pages - 1]
                    break
            if prefix_len < len(child.key):
                break
            node = child
            key_offset += prefix_len
        return best_len, best_hash

    def _run_prelookup(
        self,
        rid: str,
        tail_key: RadixKey,
        last_hash: Optional[str],
        page: int,
    ) -> tuple[list[str], list[int], int]:
        total_tail_pages = len(tail_key) // page
        if total_tail_pages <= 0:
            return [], [], 0
        probe_pages = max(16, self._swa_replay_pages + 4)
        if total_tail_pages > max(64, probe_pages * 2):
            probe_end = probe_pages * page
            probe_hashes = get_storage_hash_str(
                tail_key[:probe_end], last_hash, page_size=page
            )
            if not probe_hashes:
                return [], [], 0
            probe_transfers = []
            for component in self._lookup_components:
                transfer = component.build_external_linker_transfer(
                    LinkerTransferPhase.LOOKUP, None, probe_hashes
                )
                if transfer is None:
                    return [], [], 0
                probe_transfers.append(transfer)
            probe_restorable, probe_full = self._call_lookup(rid, probe_transfers)
            if max(probe_full, max(probe_restorable, default=0)) < len(probe_hashes):
                self._bump_linker_stat("lookup_fast_miss_probes", 1)
                return probe_hashes, probe_restorable, probe_full
            suffix_hashes = get_storage_hash_str(
                tail_key[probe_end:], probe_hashes[-1], page_size=page
            )
            tail_hashes = probe_hashes + suffix_hashes
        else:
            tail_hashes = get_storage_hash_str(tail_key, last_hash, page_size=page)
            if not tail_hashes:
                return [], [], 0
        lookup_transfers = []
        for component in self._lookup_components:
            transfer = component.build_external_linker_transfer(
                LinkerTransferPhase.LOOKUP, None, tail_hashes
            )
            if transfer is None:
                return [], [], 0
            lookup_transfers.append(transfer)
        restorable, local_full_pages = self._call_lookup(rid, lookup_transfers)
        return tail_hashes, restorable, local_full_pages

    def prelookup_waiting_requests(
        self,
        waiting_queue: Sequence[Any],
        *,
        max_scan: int = 24,
        max_submit: int = 8,
    ) -> int:
        """Asynchronously pre-warm Mooncake ExistKey lookups for upcoming waiting
        requests in GPU forward shadow (0 ms scheduler-thread RPC wait).

        Zero tree mutation and zero TP collectives run on the background worker;
        ``match()`` validates ``(rid, device_hit_len, key_len, last_hash)`` and
        still runs the exact same TP consensus collectives synchronously.
        """
        if not waiting_queue or max_submit <= 0:
            return 0
        from decoupled_engine.srt.mem_cache.common import _req_radix_key

        page = self.cache.page_size
        is_eagle = self.cache.tree_core.is_eagle
        submitted = 0
        for idx, req in enumerate(waiting_queue):
            if idx >= max_scan or submitted >= max_submit:
                break
            rid = getattr(req, "rid", None)
            if not rid:
                continue
            # O(1) fast-skip before touching token_ids or constructing RadixKey:
            # avoids copying 130K+ Python ints per waiting request on every step.
            if (
                rid in self._prelookup_rids
                or rid in self._prelookup_skip
                or rid in self.hit_markers
                or rid in self.miss_cache
                or rid in self.ready_prefetches
                or rid in self.staging_prefetches
                or rid in self.inflight_prefetches
            ):
                continue
            if (
                req.finished()
                or getattr(req, "pending_bootstrap", False)
                or getattr(req, "beam_group", None) is not None
                or getattr(req, "positional_embed_overrides", None) is not None
            ):
                continue
            token_ids = getattr(req, "full_untruncated_fill_ids", None)
            if not token_ids:
                if hasattr(req, "is_dllm") and req.is_dllm():
                    continue
                if hasattr(req, "refresh_fill_ids"):
                    req.refresh_fill_ids()
                token_ids = getattr(req, "full_untruncated_fill_ids", None)
                if not token_ids:
                    continue
            try:
                max_prefix_len = (
                    req._compute_max_prefix_len(len(token_ids))
                    if hasattr(req, "_compute_max_prefix_len")
                    else None
                )
                key = _req_radix_key(self.cache, req, token_ids, max_prefix_len)
                key, _ = key.maybe_to_bigram_view(is_eagle)
                key_len = len(key)
                if key_len < page:
                    if len(self._prelookup_skip) < 8192:
                        self._prelookup_skip.add(rid)
                    continue
                device_hit_len, last_hash = self._peek_device_prefix(key)
            except Exception:
                logger.debug(
                    "Skipping background prelookup for rid=%s due to peek error",
                    rid,
                    exc_info=True,
                )
                continue
            if device_hit_len >= key_len or (device_hit_len > 0 and last_hash is None):
                if len(self._prelookup_skip) < 8192:
                    self._prelookup_skip.add(rid)
                continue
            tail_len = (key_len - device_hit_len) // page * page
            if tail_len == 0:
                if len(self._prelookup_skip) < 8192:
                    self._prelookup_skip.add(rid)
                continue
            pre_key = (rid, device_hit_len, key_len, last_hash)
            if pre_key in self._prelookup_futures:
                continue
            if len(self._prelookup_futures) >= 2048:
                oldest_key = next(iter(self._prelookup_futures))
                self._prelookup_futures.pop(oldest_key, None)
                if self._prelookup_rids.get(oldest_key[0]) == oldest_key:
                    self._prelookup_rids.pop(oldest_key[0], None)
            if self._prelookup_executor is None:
                self._prelookup_executor = ThreadPoolExecutor(
                    max_workers=2, thread_name_prefix="linker-prelookup"
                )
            tail_key = key[device_hit_len : device_hit_len + tail_len]
            fut = self._prelookup_executor.submit(
                self._run_prelookup, rid, tail_key, last_hash, page
            )
            self._prelookup_futures[pre_key] = fut
            self._prelookup_rids[rid] = pre_key
            submitted += 1
        return submitted

    def _tail_hashes(
        self, key: RadixKey, result: MatchResult, device_hit_len: int
    ) -> list[str]:
        """Per-page storage hashes for the device-uncached tail of the prefix."""
        last_hash = None
        if device_hit_len > 0:
            last_hash = self.cache.get_last_hash_value(result.last_device_node)
            if last_hash is None:
                return []
        page = self.cache.page_size
        tail_len = (len(key) - device_hit_len) // page * page
        if tail_len == 0:
            return []
        return get_storage_hash_str(
            key[device_hit_len : device_hit_len + tail_len],
            last_hash,
            page_size=page,
        )

    # ---- shared transfer allocation helper ----

    def _allocate_load_transfers(
        self, req: Req, hit: ExternalCacheHitMarker
    ) -> Optional[tuple[list[tuple[TreeComponent, PoolTransfer]], int]]:
        cache = self.cache
        prefix_len = hit.device_hit_len + len(hit.tail_hashes) * cache.page_size
        components = (
            tuple(
                c for c in self._components if c.component_type != ComponentType.SWA
            )
            if hit.swa_branch_replay
            else self._components
        )
        component_transfers: list[tuple[TreeComponent, PoolTransfer]] = []
        for component in components:
            transfer = component.build_external_linker_transfer(
                LinkerTransferPhase.LOAD, None, hit.tail_hashes
            )
            if transfer is None:
                self._update_load(
                    ExternalLinkerLoadPhase.ABORT,
                    req,
                    component_transfers,
                    prefix_len,
                )
                return None
            component_transfers.append((component, transfer))
        return component_transfers, prefix_len

    def _apply_load_prepare_metadata(
        self,
        req: Req,
        component_transfers: list[tuple[TreeComponent, PoolTransfer]],
        prefix_len: int,
        *,
        swa_branch_replay: bool,
        swa_branch_seqlen: Optional[int],
    ) -> None:
        self._update_load(
            ExternalLinkerLoadPhase.PREPARE,
            req,
            component_transfers,
            prefix_len,
        )
        if self._skip_swa or swa_branch_replay:
            if req.kv is None:
                from decoupled_engine.srt.managers.schedule_batch import ReqKvInfo

                req.kv = ReqKvInfo(kv_allocated_len=prefix_len)
            req.kv.set_evicted_seqlen(
                ComponentType.SWA,
                max(req.kv.get_evicted_seqlen(ComponentType.SWA), prefix_len),
            )
        if req.kv is not None:
            # Record the external-load SWA boundary so export_table's
            # swa_branch_window_open never rewinds swa_evicted_seqlen into
            # unmapped [0, floor) slots whose full->swa mapping is 0.
            req.swa_external_evicted_floor = max(
                int(getattr(req, "swa_external_evicted_floor", 0) or 0),
                int(req.kv.get_evicted_seqlen(ComponentType.SWA)),
            )
        if swa_branch_replay:
            req.swa_valid_start = prefix_len
            req.swa_branch_replay = True
            req.swa_branching_seqlen = swa_branch_seqlen
        elif (
            req.swa_branching_seqlen is not None
            and req.swa_branching_seqlen <= prefix_len
        ):
            req.swa_branching_seqlen = None

    # ---- init_load_back: remote -> request-private device slots ----

    def load_back(self, req: Req) -> tuple[int, NodeId]:
        """Queue the external hit into device slots owned by ``req``, or adopt
        an already-landed lookahead prefetch in 0.0 ms."""
        # Fast path: lookahead async prefetch already landed into GPU HBM!
        ready = self.ready_prefetches.pop(req.rid, None)
        if ready is not None:
            self.hit_markers.pop(req.rid, None)
            self._apply_load_prepare_metadata(
                req,
                ready.component_transfers,
                ready.prefix_len,
                swa_branch_replay=ready.swa_branch_replay,
                swa_branch_seqlen=ready.swa_branch_seqlen,
            )
            self.private_load_indices[req.rid] = ready.full_indices
            self.loaded_prefix_lens[req.rid] = ready.prefix_len
            self.prefetched_admitted_rids.append(req.rid)
            return len(ready.full_indices), req.last_node

        hit = self.hit_markers.pop(req.rid, None)
        if hit is None:
            return 0, req.last_node

        allocated = self._allocate_load_transfers(req, hit)
        if allocated is None:
            return 0, req.last_node
        component_transfers, prefix_len = allocated

        full_transfer = component_transfers[0][1]
        assert full_transfer.name == PoolName.KV
        try:
            queued = self.cache_linker.load(
                req.rid, [transfer for _, transfer in component_transfers]
            )
        except BaseException:
            self._update_load(
                ExternalLinkerLoadPhase.ABORT, req, component_transfers, prefix_len
            )
            raise
        if not queued:
            self._update_load(
                ExternalLinkerLoadPhase.ABORT, req, component_transfers, prefix_len
            )
            return 0, req.last_node

        self._apply_load_prepare_metadata(
            req,
            component_transfers,
            prefix_len,
            swa_branch_replay=hit.swa_branch_replay,
            swa_branch_seqlen=hit.swa_branch_seqlen,
        )
        self.private_load_indices[req.rid] = full_transfer.device_indices
        self.loaded_prefix_lens[req.rid] = prefix_len
        self.inflight_load_rids.append(req.rid)
        return len(full_transfer.device_indices), req.last_node

    # ---- Lookahead Async Prefetch API (driven by NextBatchHostPrefetch) ----

    def stage_prefetch(self, req: Req) -> int:
        """Allocate private GPU slots and stage lookahead RDMA for ``req``.

        Returns the number of staged tokens (0 if not eligible or allocation failed).
        """
        if req.rid in self.staging_prefetches or req.rid in self.ready_prefetches:
            return 0
        hit = self.hit_markers.pop(req.rid, None)
        if hit is None:
            return 0
        stage_fn = getattr(self.cache_linker, "stage_prefetch", None)
        if stage_fn is None:
            return 0
        allocated = self._allocate_load_transfers(req, hit)
        if allocated is None:
            return 0
        component_transfers, prefix_len = allocated
        full_transfer = component_transfers[0][1]
        assert full_transfer.name == PoolName.KV
        if not stage_fn(req.rid, [transfer for _, transfer in component_transfers]):
            self._update_load(
                ExternalLinkerLoadPhase.ABORT, req, component_transfers, prefix_len
            )
            return 0
        hit_tokens = len(hit.tail_hashes) * self.cache.page_size
        swa_hit = 0
        for comp, xfer in component_transfers:
            if comp.component_type == ComponentType.SWA and xfer.device_indices is not None:
                swa_hit = len(xfer.device_indices)
        mamba_hit = (
            1
            if any(c.component_type == ComponentType.MAMBA for c, _ in component_transfers)
            else 0
        )
        self.staging_prefetches[req.rid] = _PrefetchedEntry(
            rid=req.rid,
            device_hit_len=hit.device_hit_len,
            prefix_len=prefix_len,
            hit_tokens=hit_tokens,
            swa_host_hit_length=swa_hit,
            mamba_host_hit_length=mamba_hit,
            swa_branch_replay=hit.swa_branch_replay,
            swa_branch_seqlen=hit.swa_branch_seqlen,
            component_transfers=component_transfers,
            full_indices=full_transfer.device_indices,
            req=req,
        )
        return hit_tokens

    def capture_prefetch_fence(self) -> Any:
        fn = getattr(self.cache_linker, "capture_prefetch_fence", None)
        return fn() if fn is not None else None

    def submit_prefetch(self, ready_event: Any = None) -> bool:
        """Start lookahead RDMA transfers staged by :meth:`stage_prefetch`."""
        if not self.staging_prefetches:
            return False
        start_fn = getattr(self.cache_linker, "start_prefetch_loading", None)
        if start_fn is None:
            return False
        fut = start_fn(ready_event=ready_event)
        if fut is None:
            return False
        self.inflight_prefetches = self.staging_prefetches
        self.staging_prefetches = {}
        self._prefetch_future = fut
        return True

    def finish_prefetch(self) -> int:
        """Wait for the in-flight lookahead RDMA batch; promote successes to
        ``ready_prefetches`` and free failed entries cleanly. Returns ready token count."""
        fut = self._prefetch_future
        if fut is None:
            return 0
        self._prefetch_future = None
        entries = self.inflight_prefetches
        self.inflight_prefetches = {}
        ok = False
        try:
            ok = bool(fut.result())
        except BaseException:
            logger.exception("Lookahead external prefetch failed; falling back")
            ok = False
        landed = torch.tensor([int(ok)], dtype=torch.int)
        self.cache._all_reduce_attn_groups(landed, torch.distributed.ReduceOp.MIN)
        if not landed.item():
            for entry in entries.values():
                self._abort_prefetched_entry(entry)
            return 0
        ready_tokens = 0
        for rid, entry in entries.items():
            self.ready_prefetches[rid] = entry
            ready_tokens += entry.hit_tokens
        return ready_tokens

    def release_unadmitted_prefetches(self, admitted_rids: set[str]) -> int:
        """Free GPU slots of prefetched requests that were NOT admitted."""
        released = 0
        for rid in list(self.ready_prefetches):
            if rid not in admitted_rids:
                self._abort_prefetched_entry(self.ready_prefetches.pop(rid))
                released += 1
        for rid in list(self.staging_prefetches):
            if rid not in admitted_rids:
                cancel_fn = getattr(self.cache_linker, "cancel_staged_prefetch", None)
                if cancel_fn is not None:
                    cancel_fn(rid)
                self._abort_prefetched_entry(self.staging_prefetches.pop(rid))
                released += 1
        return released

    def _abort_prefetched_entry(self, entry: _PrefetchedEntry) -> None:
        self._update_load(
            ExternalLinkerLoadPhase.ABORT,
            entry.req,
            entry.component_transfers,
            entry.prefix_len,
        )

    def _update_load(
        self,
        phase: ExternalLinkerLoadPhase,
        req: Req,
        component_transfers: list[tuple[TreeComponent, PoolTransfer]],
        prefix_len: int,
    ) -> list[PoolTransfer]:
        if not component_transfers:
            return []
        full = component_transfers[0][1]
        result = []
        transfers = (
            reversed(component_transfers)
            if phase == ExternalLinkerLoadPhase.ABORT
            else component_transfers
        )
        for component, transfer in transfers:
            transfer = component.update_external_linker_load(
                phase, req, full, transfer, prefix_len
            )
            if transfer is not None:
                result.append(transfer)
        return result

    # ---- offload: device -> remote, driven by the write-through chain ----

    def _swa_checkpoint_cover_tokens(self) -> int:
        page = self.cache.page_size
        swa = self._swa_component
        if swa is None or not swa.sliding_window_size:
            return 0
        if getattr(self.cache, "decoder_swa_bounded_replay", False):
            # Cover the 1-page split parent above a ΔR != 0 checkpoint so
            # matches capped by decoder_swa_bounded_replay hit exact SWA.
            return ((max(swa.sliding_window_size, page) + page - 1) // page) * page
        return max(0, swa.sliding_window_size - page)

    def offload_nodes(
        self,
        node_ids: Sequence[NodeId],
        *,
        external_stored_len: int = 0,
    ) -> None:
        """Persist a write-through chain, skipping nodes already in the store.

        When ``external_stored_len > 0``, prefix pages already loaded from the
        external store by this request are marked stored without re-offloading
        (single-copy write-through).
        """
        delta_r_swa = envs.SGLANG_SWA_DELTA_R_CHECKPOINT.get()
        soft_pin_roots = envs.SGLANG_MOONCAKE_SOFT_PIN_SHARED_ROOTS.get()
        soft_pin_max_depth = max(
            0, int(envs.SGLANG_MOONCAKE_SOFT_PIN_MAX_DEPTH_TOKENS.get())
        )
        tree_core = self.cache.tree_core
        page = self.cache.page_size
        cover_tokens = self._swa_checkpoint_cover_tokens() if delta_r_swa else 0
        needs_swa_fn = getattr(tree_core, "needs_swa_checkpoint_coverage", None)

        for node_id in node_ids:
            transfers = tree_core.build_external_linker_offload_transfers(node_id)
            if transfers is None:
                continue
            node = tree_core.node_by_id(node_id)
            node_start = 0
            node_end = 0
            span_computed = False
            if external_stored_len > 0:
                node_start, node_end = self._node_token_span(node)
                span_computed = True
                if node_end <= external_stored_len:
                    node.external_cache_stored = True
                    self._bump_linker_stat("skipped_reoffload_tokens", len(node.key))
                    continue
                if node_start < external_stored_len < node_end:
                    skip_tokens = external_stored_len - node_start
                    skip_pages = skip_tokens // page
                    if skip_pages > 0:
                        trimmed = []
                        for xfer in transfers:
                            if xfer.name == PoolName.KV:
                                if skip_pages < len(xfer.keys):
                                    trimmed.append(
                                        replace(
                                            xfer,
                                            keys=list(xfer.keys[skip_pages:]),
                                            device_indices=xfer.device_indices[
                                                skip_tokens:
                                            ],
                                        )
                                    )
                            else:
                                trimmed.append(xfer)
                        transfers = trimmed
                        self._bump_linker_stat("skipped_reoffload_tokens", skip_tokens)
                        if not transfers:
                            node.external_cache_stored = True
                            continue

            skip_swa = self._skip_swa or self._skip_external_swa_store
            if not skip_swa and delta_r_swa:
                keep_swa = (
                    needs_swa_fn(node, cover_tokens)
                    if needs_swa_fn is not None
                    else tree_core.is_swa_delta_r_checkpoint(node)
                )
                if not keep_swa:
                    skip_swa = True
            if skip_swa:
                transfers = [t for t in transfers if t.name != PoolName.SWA]
            if not transfers:
                continue
            soft_pin = False
            if soft_pin_roots:
                if not span_computed:
                    node_start, node_end = self._node_token_span(node)
                soft_pin = (
                    node_start < soft_pin_max_depth
                    or bool(getattr(node, "children", None))
                    or int(getattr(node, "hit_count", 0) or 0) > 0
                )
            self._offload_node(node_id, transfers, soft_pin=soft_pin)

    def _offload_node(
        self,
        node_id: NodeId,
        transfers: list[PoolTransfer],
        *,
        soft_pin: bool = False,
    ) -> None:
        cache = self.cache
        lock_params = cache.inc_lock_ref(node_id).to_dec_params()
        session_id = getattr(cache, "insert_session_id", None)
        try:
            if soft_pin:
                try:
                    queued = self.cache_linker.offload(
                        transfers, session_id=session_id, soft_pin=True
                    )
                except TypeError:
                    queued = self.cache_linker.offload(
                        transfers, session_id=session_id
                    )
            else:
                queued = self.cache_linker.offload(transfers, session_id=session_id)
        except BaseException:
            cache.dec_lock_ref(node_id, lock_params)
            raise
        if not queued:
            cache.dec_lock_ref(node_id, lock_params)
            return

        cache.tree_core.mark_external_linker_offload_pending(node_id)
        self.pending_offloads.append(_PendingOffload(node_id, lock_params, [node_id]))

    # ---- Decode Delta-Only Async Output Sharing (D -> Shared L2 -> P) ----

    def offload_decode_delta(
        self,
        req: Req,
        prompt_len: int,
        owned_kv_len: int,
    ) -> Optional[tuple[int, int]]:
        """Asynchronously offload ONLY the newly generated output pages
        ``[prompt_pages * page_size, total_pages * page_size)`` + trailing live SWA
        from Decode GPU HBM into Mooncake Shared L2.

        Returns ``(delta_start, delta_end)`` whose GPU slots are now owned by the
        async offload (caller must NOT free that range synchronously), or ``None``
        when there are no full newly completed output pages to share.
        """
        offload_delta_fn = getattr(self.cache_linker, "offload_delta_pages", None)
        if offload_delta_fn is None:
            return None
        cache = self.cache
        page = cache.page_size
        origin_ids = req.origin_input_ids
        output_ids = req.output_ids
        prompt_n = len(origin_ids)
        usable_len = min(owned_kv_len, prompt_n + len(output_ids))
        prompt_pages = max(0, prompt_len) // page
        total_pages = usable_len // page
        if total_pages <= prompt_pages:
            return None

        delta_start = prompt_pages * page
        delta_end = total_pages * page
        num_delta_pages = total_pages - prompt_pages
        delta_tokens = delta_end - delta_start

        # Snapshot the GPU FULL indices for [delta_start, delta_end).
        row = cache.req_to_token_pool.req_to_token[req.kv.req_pool_idx]
        full_indices = row[delta_start:delta_end].clone().to(torch.int64)

        # Build placeholder page keys (resolved on background offload thread so
        # hashing never stalls Decode's scheduler thread!).
        placeholder_keys = [f"__delta_{i}__" for i in range(num_delta_pages)]
        transfers = [
            PoolTransfer(
                name=PoolName.KV,
                device_indices=full_indices,
                keys=placeholder_keys,
                hit_policy=PoolHitPolicy.ALL_PAGES,
            )
        ]

        # Attach trailing live SWA window if present on this request!
        swa_evicted = int(req.kv.get_evicted_seqlen(ComponentType.SWA))
        swa_comp = self._swa_component
        swa_tail_pages = 0
        if (
            swa_comp is not None
            and not self._skip_swa
            and not self._skip_external_swa_store
            and self._swa_replay_pages > 0
            and delta_end > swa_evicted
        ):
            # Include trailing SWA window pages covered by [delta_start, delta_end)
            # that have live (non-evicted) SWA slots on Decode. Attach one extra
            # trailing page under decoder_swa_bounded_replay so short Turn-2
            # continuations still hit exact SWA without branch replay.
            swa_cover_pages = self._swa_replay_pages + int(
                bool(getattr(cache, "decoder_swa_bounded_replay", False))
            )
            swa_start = max(
                delta_start, swa_evicted, delta_end - swa_cover_pages * page
            )
            swa_start = (swa_start + page - 1) // page * page
            if swa_start < delta_end:
                swa_tail_pages = (delta_end - swa_start) // page
                swa_full_slice = full_indices[swa_start - delta_start :]
                swa_dev_indices = cache.token_to_kv_pool_allocator.translate_swa_indices_for_transfer(
                    swa_full_slice
                ).to(torch.int64)
                # Keep Decode's scheduler thread 100% CUDA-sync-free: validate
                # non-zero SWA slots inside `_resolve_hashes` on the background
                # offload thread after `event.synchronize()`.
                if swa_dev_indices.numel() > 0:
                    transfers.append(
                        PoolTransfer(
                            name=PoolName.SWA,
                            device_indices=swa_dev_indices,
                            keys=placeholder_keys[-swa_tail_pages:],
                            hit_policy=PoolHitPolicy.TRAILING_PAGES,
                        )
                    )

        # Slice ONLY [delta_start, delta_end) when Prefill provided the prompt-tail
        # hash anchor (zero 130K list concat/copy on the scheduler thread and zero
        # 130K array('q') GIL unboxing on the background thread!).
        from array import array as _py_array

        anchor_hash = getattr(req, "decode_delta_prompt_tail_hash", None)
        anchor_pages = getattr(req, "decode_delta_prompt_tail_pages", None)
        is_eagle = cache.tree_core.is_eagle
        extra_key = req.extra_key
        cache_salt = req.cache_salt
        use_anchor = (
            anchor_hash is not None
            and not is_eagle
            and (anchor_pages is None or anchor_pages == prompt_pages)
        )
        if use_anchor:
            # O(delta_tokens) copy into compact C array('q') so native_hash takes
            # its zero-copy buffer path without Python int unboxing under the GIL.
            p_lo = min(delta_start, prompt_n)
            p_hi = min(delta_end, prompt_n)
            o_lo = max(0, delta_start - prompt_n)
            o_hi = max(0, delta_end - prompt_n)
            token_slice = _py_array("q", origin_ids[p_lo:p_hi])
            if o_hi > o_lo:
                token_slice.extend(output_ids[o_lo:o_hi])
            fallback_origin = None
            fallback_output = None
            prefix_anchor = anchor_hash
        else:
            # Rare fallback (cold prompt > 64 uncached pages or legacy owner):
            # avoid concatenating 130K tokens on the scheduler thread; keep a
            # shallow ref to immutable origin_ids and copy only the output slice.
            token_slice = None
            fallback_origin = origin_ids
            o_hi = max(0, delta_end - prompt_n)
            fallback_output = (
                _py_array("q", output_ids[:o_hi]) if o_hi > 0 else _py_array("q")
            )
            prefix_anchor = None

        def _resolve_hashes(expanded: list[PoolTransfer]) -> list[PoolTransfer]:
            if prefix_anchor is not None:
                tokens_for_hash = token_slice
            else:
                buf = _py_array("q", fallback_origin[: min(delta_end, prompt_n)])
                if len(fallback_output) > 0:
                    buf.extend(fallback_output)
                tokens_for_hash = buf
            rk = RadixKey(
                tokens_for_hash,
                extra_key=extra_key,
                is_bigram=is_eagle,
                cache_salt=cache_salt,
            )
            rk, _ = rk.maybe_to_bigram_view(is_eagle)
            if prefix_anchor is not None:
                delta_hashes = get_storage_hash_str(
                    rk, prefix_anchor, page_size=page
                )
            else:
                all_hashes = get_storage_hash_str(rk, None, page_size=page)
                delta_hashes = all_hashes[prompt_pages:total_pages]
            if len(delta_hashes) != num_delta_pages:
                return []
            # Validate trailing SWA-derived transfers off the scheduler thread;
            # if any SWA slot is unmapped (<= 0), drop all SWA-derived pools
            # together while still persisting FULL KV delta pages.
            swa_valid = True
            for xfer in expanded:
                if (
                    xfer.name == PoolName.SWA
                    or xfer.hit_policy == PoolHitPolicy.TRAILING_PAGES
                ):
                    idx = xfer.host_indices
                    if idx is None or idx.numel() == 0:
                        swa_valid = False
                        break
                    slots = (
                        idx
                        if (idx.device.type == "cpu" and idx.dtype == torch.int64)
                        else idx.detach().to(device="cpu", dtype=torch.int64)
                    )
                    if not bool((slots > 0).all()):
                        swa_valid = False
                        break
            resolved = []
            for xfer in expanded:
                is_swa_derived = (
                    xfer.name == PoolName.SWA
                    or xfer.hit_policy == PoolHitPolicy.TRAILING_PAGES
                )
                if is_swa_derived:
                    if not swa_valid:
                        continue
                    xfer.keys = list(delta_hashes[-len(xfer.keys) :])
                else:
                    xfer.keys = list(delta_hashes)
                resolved.append(xfer)
            return resolved

        release_payload = _DeltaReleasePayload(
            full_indices=full_indices,
            swa_dead_lo=int(req.kv.cache_protected_len),
            swa_evicted_seqlen=swa_evicted,
            delta_start=delta_start,
            delta_end=delta_end,
        )
        queued = offload_delta_fn(
            transfers,
            release_payload=release_payload,
            tokens=delta_tokens,
            session_id=getattr(req, "session_id", None),
            hash_resolver=_resolve_hashes,
        )
        if not queued:
            return None
        return delta_start, delta_end

    def drain_completed_delta_offloads(self) -> int:
        """Free GPU slots whose async Decode delta-only offload has completed."""
        pop_fn = getattr(self.cache_linker, "pop_completed_delta_offloads", None)
        if pop_fn is None:
            return 0
        done = pop_fn()
        if not done:
            return 0
        from decoupled_engine.srt.mem_cache.common import free_kv_row_segments

        allocator = self.cache.token_to_kv_pool_allocator
        allocator.free_group_begin()
        try:
            for _ok, payload in done:
                if isinstance(payload, _DeltaReleasePayload):
                    free_kv_row_segments(
                        allocator,
                        [(payload.full_indices, payload.delta_start)],
                        swa_evicted_seqlen=payload.swa_evicted_seqlen,
                        swa_dead_lo=payload.swa_dead_lo,
                    )
        finally:
            allocator.free_group_end()
        return len(done)

    def has_inflight_delta_offloads(self) -> bool:
        fn = getattr(self.cache_linker, "has_inflight_delta_offloads", None)
        return bool(fn()) if fn is not None else False

    def replace_pending_offload_node(
        self, ack_id: NodeId, old_node_id: NodeId, new_node_ids: list[NodeId]
    ) -> None:
        for index, pending in enumerate(self.pending_offloads):
            if pending.lock_node_id != ack_id:
                continue
            publish_node_ids = []
            for node_id in pending.publish_node_ids:
                if node_id == old_node_id:
                    publish_node_ids.extend(new_node_ids)
                else:
                    publish_node_ids.append(node_id)
            self.pending_offloads[index] = pending._replace(
                publish_node_ids=publish_node_ids
            )
            return

    def num_completed_offloads(self) -> int:
        return min(
            self.cache_linker.num_completed_offloads(), len(self.pending_offloads)
        )

    def take_completed_offloads(self, finish_count: int) -> list[bool]:
        assert finish_count <= len(self.pending_offloads)
        return [self.cache_linker.pop_completed_offload() for _ in range(finish_count)]

    def commit_completed_offloads(self, successes: Sequence[bool]) -> None:
        assert len(successes) <= len(self.pending_offloads)
        for success in successes:
            pending = self.pending_offloads.pop(0)
            self.cache.tree_core.finish_external_linker_offload(
                pending.publish_node_ids, pending.lock_node_id, success
            )
            self.cache.dec_lock_ref(pending.lock_node_id, pending.lock_params)

    def start_layer_wise_loading(self) -> int:
        self.inflight_load_index = self.cache_linker.start_layer_wise_loading()
        return self.inflight_load_index

    def finish_loads(self) -> list[str]:
        """Wait for the loads of the batch that just ran; return the rids whose
        KV did not land, identically on every rank."""
        # Clean up lookahead-prefetched requests that were already landed before forward.
        if self.prefetched_admitted_rids:
            for rid in self.prefetched_admitted_rids:
                self.private_load_indices.pop(rid, None)
            self.prefetched_admitted_rids.clear()

        rids, self.inflight_load_rids = self.inflight_load_rids, []
        if not rids:
            return []
        index, self.inflight_load_index = self.inflight_load_index, -1
        landed = torch.tensor(
            [int(self.cache_linker.finish_layer_wise_loading(index))],
            dtype=torch.int,
        )
        self.cache._all_reduce_attn_groups(landed, torch.distributed.ReduceOp.MIN)
        for rid in rids:
            self.private_load_indices.pop(rid, None)
        if landed.item():
            return []
        logger.error(
            "External linker load failed; aborting %d request(s): %s", len(rids), rids
        )
        return rids

    # ---- lifecycle ----

    def reset(self) -> None:
        self.finish_prefetch()
        self.release_unadmitted_prefetches(set())
        self._prelookup_futures.clear()
        self._prelookup_rids.clear()
        self._prelookup_skip.clear()
        self.cache_linker.reset()
        self.drain_completed_delta_offloads()
        self.hit_markers.clear()
        self.miss_cache.clear()
        self.inflight_load_rids.clear()
        self.prefetched_admitted_rids.clear()
        self.private_load_indices.clear()
        self.loaded_prefix_lens.clear()
        self.inflight_load_index = -1
        self._release_pending_offloads()

    def _release_pending_offloads(self) -> None:
        for pending in self.pending_offloads:
            self.cache.tree_core.finish_external_linker_offload(
                pending.publish_node_ids, pending.lock_node_id, False
            )
            self.cache.dec_lock_ref(pending.lock_node_id, pending.lock_params)
        self.pending_offloads.clear()

    def release_request(self, rid: str) -> None:
        self.hit_markers.pop(rid, None)
        self.miss_cache.pop(rid, None)
        self.loaded_prefix_lens.pop(rid, None)
        self._prelookup_skip.discard(rid)
        pre_key = self._prelookup_rids.pop(rid, None)
        if pre_key is not None:
            self._prelookup_futures.pop(pre_key, None)
        if rid in self.ready_prefetches:
            self._abort_prefetched_entry(self.ready_prefetches.pop(rid))
        if rid in self.staging_prefetches:
            cancel_fn = getattr(self.cache_linker, "cancel_staged_prefetch", None)
            if cancel_fn is not None:
                cancel_fn(rid)
            self._abort_prefetched_entry(self.staging_prefetches.pop(rid))
        if rid in self.prefetched_admitted_rids:
            self.prefetched_admitted_rids.remove(rid)
            self.private_load_indices.pop(rid, None)
        # A queued load targets slots the request owns and is about to free.
        # A started one is finished by finish_loads before anything is freed.
        if rid in self.inflight_load_rids and self.cache_linker.cancel_queued_load(rid):
            self.inflight_load_rids.remove(rid)
            self.private_load_indices.pop(rid, None)

    def close(self) -> None:
        self.finish_prefetch()
        self.release_unadmitted_prefetches(set())
        self._prelookup_futures.clear()
        self._prelookup_rids.clear()
        self._prelookup_skip.clear()
        if self._prelookup_executor is not None:
            self._prelookup_executor.shutdown(wait=True, cancel_futures=True)
            self._prelookup_executor = None
        self.cache_linker.close()
        self.drain_completed_delta_offloads()
        self.inflight_load_rids.clear()
        self.prefetched_admitted_rids.clear()
        self.private_load_indices.clear()
        self.loaded_prefix_lens.clear()
        self.miss_cache.clear()
        self._release_pending_offloads()
