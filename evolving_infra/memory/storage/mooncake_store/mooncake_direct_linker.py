from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from concurrent.futures import Future
from copy import deepcopy
from dataclasses import dataclass
from queue import Empty, Queue
from typing import Any, Callable, Optional

import torch

from decoupled_engine.srt.environ import envs
from decoupled_engine.srt.mem_cache.cache_init_params import CacheInitParams
from decoupled_engine.srt.mem_cache.hicache_storage import (
    HiCacheStorageConfig,
    HiCacheStorageExtraInfo,
    PoolName,
    PoolTransfer,
)
from decoupled_engine.srt.mem_cache.hybrid_cache.linker_pool_assembler import (
    resolve_hybrid_device_pool_group,
)
from decoupled_engine.srt.mem_cache.storage.mooncake_store.mooncake_store import (
    MOONCAKE_MR_LIMIT_BYTES,
    register_tensor_row_chunked,
)
from decoupled_engine.srt.mem_cache.unified_cache.linker_mla_dedup import (
    LinkerMLADedupBroadcaster,
)
from decoupled_engine.srt.mem_cache.unified_cache.unified_cache_linker import (
    LayerWiseLoadCounter,
    UnifiedCacheLinker,
)
from decoupled_engine.srt.runtime_context import (
    get_model,
    get_parallel,
)
from decoupled_engine.srt.utils import freeze_gc, get_device_module

logger = logging.getLogger(__name__)
device_module = get_device_module()


def _storage_suffix(
    *, rank_replicated: bool, tp_rank: int, attn_cp_rank: int, pp_rank: int
) -> str:
    parts = []
    if not rank_replicated:
        parts.append(f"tp{tp_rank}")
    parts.extend((f"cp{attn_cp_rank}", f"pp{pp_rank}"))
    return "_".join(parts)


def _resolve_local_gpu_id() -> int:
    try:
        gpu_id = getattr(get_parallel(), "gpu_id", None)
        if gpu_id is not None:
            return int(gpu_id)
    except Exception:
        pass
    try:
        if torch.cuda.is_available():
            return int(torch.cuda.current_device())
    except Exception:
        pass
    return 0


@dataclass
class _DeltaOffloadTask:
    """Async decode-delta offload job executed completely off the scheduler thread."""

    transfers: list[PoolTransfer]
    tokens: int
    ready_events: list[Any]
    release_payload: Any
    session_id: Optional[str] = None
    hash_resolver: Optional[Callable[[list[PoolTransfer]], list[PoolTransfer]]] = None
    # Non-blocking side-stream pinned CPU index copies keyed by transfer index
    # -> (pooled_pinned_buf, numel, shape) plus source GPU tensor refs held until
    # copy_done synchronizes. Eliminates Legacy Stream-0 D2H syncs on offload thread.
    staged_cpu_copies: Optional[dict[int, tuple[torch.Tensor, int, tuple[int, ...]]]] = None
    staged_gpu_refs: Optional[list[torch.Tensor]] = None


class MooncakeDirectLinker(UnifiedCacheLinker):
    """Direct GPU-HBM <-> Mooncake Shared L2 linker over GPUDirect RDMA.

    Replaces the GIL-bound Python PeerKVServicer + Host->Host bounce with:
    - C++ ``mooncake_master`` metadata lookup (<1 ms),
    - Row-aligned <4 GiB MR-safe GPU buffer registration for Linux 6.17 GB300,
    - Single-RPC whole-batch ``batch_get_v2`` GPUDirect RDMA into private GPU slots,
    - Dedicated async lookahead prefetch channel (hiding ~8-15 ms loads behind
      the running prefill forward), and
    - Non-blocking Decode delta-only output offload into the cluster-wide pool.
    """

    def __init__(
        self,
        server_args,
        params: CacheInitParams,
        *,
        components,
        extra_config=None,
        storage=None,
        forward_stream=None,
    ):
        os.environ.setdefault("MC_MAX_MR_SIZE", str(MOONCAKE_MR_LIMIT_BYTES))
        self.forward_stream = forward_stream
        self.page_size = params.page_size
        kvcache = params.token_to_kv_pool_allocator.get_kvcache()
        self.pool_group = resolve_hybrid_device_pool_group(
            kvcache=kvcache,
            page_size=self.page_size,
            params=params,
            components=components,
        )
        self.pools = self.pool_group.entry_map
        self.num_layers = self.pool_group.num_layers

        tp_rank = 0
        tp_size = get_parallel().tp_size
        tp_group = params.attn_tp_cache_group or params.tp_cache_group
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            tp_rank = torch.distributed.get_rank(group=tp_group)
            tp_size = torch.distributed.get_world_size(group=tp_group)
        local_gpu_id = _resolve_local_gpu_id()
        rank_replicated = self.pool_group.rank_replicated
        self.offload_owner = not rank_replicated or tp_rank == 0

        extra_config = deepcopy(extra_config or {})
        extra_config.setdefault("local_gpu_id", local_gpu_id)
        # Keep a dedicated TransferEngine so direct GPU MR registrations never
        # collide (ERR_ADDRESS_OVERLAPPED) with P->D KV transfer registrations.
        extra_config.setdefault("reuse_transfer_engine", False)
        self.whole_batch_load = bool(
            extra_config.get(
                "whole_batch_load",
                envs.SGLANG_MOONCAKE_LINKER_WHOLE_BATCH_LOAD.get(),
            )
        )
        # TODO: unlike `HiCacheController._generate_storage_config`, this sets no
        # `dp_rank`. Keeping storage keys DP-independent lets all DP ranks across
        # every node share one unified Mooncake Shared L2 namespace.
        storage_config = HiCacheStorageConfig(
            tp_rank=tp_rank,
            tp_size=tp_size,
            pp_rank=params.pp_rank,
            pp_size=params.pp_size,
            attn_cp_rank=params.attn_cp_rank,
            attn_cp_size=params.attn_cp_size,
            is_mla_model=rank_replicated,
            enable_storage_metrics=False,
            is_page_first_layout=False,
            model_name=get_model().model_path,
            extra_config=extra_config,
        )
        if storage is None:
            from decoupled_engine.srt.mem_cache.storage.mooncake_store.mooncake_store import (
                MooncakeStore,
            )

            self.storage = MooncakeStore(storage_config, mem_pool=None)
        else:
            self.storage = storage
        self.storage.mem_pool_host = self.pool_group
        self.storage.registered_pools = self.pools
        storage_suffix = _storage_suffix(
            rank_replicated=rank_replicated,
            tp_rank=tp_rank,
            attn_cp_rank=params.attn_cp_rank,
            pp_rank=params.pp_rank,
        )
        self.storage.mla_suffix = storage_suffix
        self.storage.mha_suffix = storage_suffix
        logger.info(
            "Mooncake direct linker storage topology: "
            "rank_replicated=%s, tp_rank=%d/%d, gpu_id=%d, offload_owner=%s, "
            "whole_batch_load=%s, suffix=%s",
            rank_replicated,
            tp_rank,
            tp_size,
            local_gpu_id,
            self.offload_owner,
            self.whole_batch_load,
            storage_suffix,
        )

        self.register_buffers()
        self.mla_broadcaster = None
        self.tp_group = tp_group
        self.broadcast_loads = {}
        if server_args.enable_linker_mla_dedup and rank_replicated and tp_size > 1:
            self.mla_broadcaster = LinkerMLADedupBroadcaster.build(
                self.pool_group, params.tp_cache_group, params.attn_tp_cache_group
            )
            logger.info(
                "MLA linker rank-0 loading enabled: tp_rank=%d/%d", tp_rank, tp_size
            )
        self.layer_done_counter = LayerWiseLoadCounter(
            self.num_layers,
            self._broadcast_loaded_layers if self.mla_broadcaster else None,
        )
        if PoolName.MAMBA in self.pools:
            params.req_to_token_pool.register_layer_transfer_counter(
                self.layer_done_counter
            )
        self.pending_loads: dict[str, list[PoolTransfer]] = {}
        self.staged_prefetches: dict[str, list[PoolTransfer]] = {}
        self.gc_frozen = False
        self.load_queue: Queue[
            tuple[int, dict[str, list[PoolTransfer]], object] | None
        ] = Queue()
        self.prefetch_queue: Queue[
            tuple[dict[str, list[PoolTransfer]], object, Future] | None
        ] = Queue()
        self.offload_queue: Queue[
            tuple[list[PoolTransfer], int, list[object], str | None, bool]
            | _DeltaOffloadTask
            | None
        ] = Queue()
        self.offload_results: Queue[bool] = Queue()
        self.completed_delta_offloads: Queue[tuple[bool, Any]] = Queue()
        self._inflight_delta_count = 0
        self._delta_copy_stream = self._maybe_create_delta_copy_stream()
        self._delta_pin_memory = bool(self._delta_copy_stream is not None and torch.cuda.is_available())
        self._delta_pinned_pool: list[torch.Tensor] = []
        self._delta_pool_lock = threading.Lock()
        self._delta_max_batch = 16
        self.stats = {
            "lookup": 0,
            "lookup_ms": 0.0,
            "lookup_memo_hits": 0,
            "lookup_memo_misses": 0,
            "lookup_prelookup_hits": 0,
            "lookup_fast_miss_probes": 0,
            "exact_hits": 0,
            "swa_branch_replays": 0,
            "load": 0,
            "load_tokens": 0,
            "load_ms": 0.0,
            "prefetch": 0,
            "prefetch_tokens": 0,
            "prefetch_ms": 0.0,
            "offload": 0,
            "offload_tokens": 0,
            "offload_ms": 0.0,
            "offload_soft_pinned": 0,
            "skipped_reoffload_tokens": 0,
            "delta_offload": 0,
            "delta_offload_tokens": 0,
            "delta_offload_ms": 0.0,
        }
        self._last_stats_log_t = time.monotonic()

        self.load_thread = threading.Thread(
            target=self.load_thread_func,
            daemon=True,
            name=f"mooncake-load-gpu{local_gpu_id}",
        )
        self.load_thread.start()
        self.prefetch_thread = threading.Thread(
            target=self.prefetch_thread_func,
            daemon=True,
            name=f"mooncake-prefetch-gpu{local_gpu_id}",
        )
        self.prefetch_thread.start()
        self.offload_thread = threading.Thread(
            target=self.offload_thread_func,
            daemon=True,
            name=f"mooncake-offload-gpu{local_gpu_id}",
        )
        self.offload_thread.start()

    def register_buffers(self) -> None:
        seen = set()
        total_bytes = 0
        total_regions = 0
        for pool in self.pools.values():
            for buffer in pool.get_hybrid_pool_buffer():
                storage = buffer.untyped_storage()
                allocation = (int(storage.data_ptr()), int(storage.nbytes()))
                if allocation in seen:
                    continue
                seen.add(allocation)
                regions = register_tensor_row_chunked(self.storage.store, buffer)
                total_regions += regions
                total_bytes += int(buffer.numel() * buffer.element_size())
        logger.info(
            "Mooncake direct linker registered %.2f GiB across %d GPU buffers (%d MRs)",
            total_bytes / (1 << 30),
            len(seen),
            total_regions,
        )

    def lookup_with_full_prefix(
        self,
        rid: str,
        transfers: list[PoolTransfer],
        *,
        trailing_tail_window: int = 0,
    ) -> tuple[list[int], int]:
        """Query Mooncake Shared L2 once and return ``(exact_restorable_pages, full_prefix_pages)``."""
        expanded = self.pool_group.resolve_transfers(transfers, allow_partial=True)
        if not expanded:
            return [], 0
        kv = next(transfer for transfer in transfers if transfer.name == PoolName.KV)
        page_keys = list(kv.keys)
        if not page_keys:
            return [], 0
        t0 = time.perf_counter()
        if trailing_tail_window > 0:
            try:
                result = self.storage.batch_exists_v2(
                    page_keys, expanded, trailing_tail_window=trailing_tail_window
                )
            except TypeError:
                result = self.storage.batch_exists_v2(page_keys, expanded)
        else:
            result = self.storage.batch_exists_v2(page_keys, expanded)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        restorable = result.restorable_prefix_pages or []
        full_prefix = int(getattr(result, "full_prefix_pages", 0) or 0)
        self.stats["lookup"] += 1
        self.stats["lookup_ms"] += elapsed_ms
        if restorable or full_prefix:
            logger.debug(
                "Mooncake direct linker lookup: rid=%s exact_pages=%d full_pages=%d ms=%.2f",
                rid,
                restorable[-1] if restorable else 0,
                full_prefix,
                elapsed_ms,
            )
        return restorable, full_prefix

    def lookup(self, rid: str, transfers: list[PoolTransfer]) -> list[int]:
        restorable, _ = self.lookup_with_full_prefix(rid, transfers)
        return restorable

    def load(self, rid: str, transfers: list[PoolTransfer]) -> bool:
        # Query establishes a boundary at which every component is restorable;
        # insert then removes pages already resident in L1. Loading is therefore
        # intentionally partial and may contain only a side pool such as SWA,
        # or only FULL pools under SWA branch replay.
        expanded = self.pool_group.resolve_transfers(
            transfers, allow_partial=True, allow_missing_kv=True
        )
        if not expanded:
            return False
        if rid in self.pending_loads:
            raise RuntimeError(f"Mooncake load for rid={rid} is already queued.")
        self.pending_loads[rid] = expanded
        return True

    def cancel_queued_load(self, rid: str) -> bool:
        return self.pending_loads.pop(rid, None) is not None

    # ---- Lookahead Async Prefetch Channel ----

    def stage_prefetch(self, rid: str, transfers: list[PoolTransfer]) -> bool:
        """Stage a lookahead direct-to-GPU RDMA load for an upcoming batch."""
        expanded = self.pool_group.resolve_transfers(
            transfers, allow_partial=True, allow_missing_kv=True
        )
        if not expanded:
            return False
        if rid in self.staged_prefetches:
            return False
        self.staged_prefetches[rid] = expanded
        return True

    def cancel_staged_prefetch(self, rid: str) -> bool:
        return self.staged_prefetches.pop(rid, None) is not None

    def capture_prefetch_fence(self) -> Any:
        """Record an event BEFORE launching the current batch's forward so
        lookahead RDMA waits only for older forwards, never the current one."""
        ev = device_module.Event()
        ev.record()
        return ev

    def start_prefetch_loading(self, ready_event: Any = None) -> Optional[Future]:
        """Kick off staged lookahead RDMA transfers on the background prefetch thread."""
        if not self.staged_prefetches:
            return None
        self.freeze_gc_once()
        staged = self.staged_prefetches
        self.staged_prefetches = {}
        if ready_event is None:
            ready_event = self.capture_prefetch_fence()
        fut: Future = Future()
        self.prefetch_queue.put((staged, ready_event, fut))
        return fut

    def prefetch_thread_func(self) -> None:
        while True:
            task = self.prefetch_queue.get()
            try:
                if task is None:
                    return
                staged, ready_event, fut = task
                try:
                    if ready_event is not None:
                        ready_event.synchronize()
                    t0 = time.perf_counter()
                    merged, tokens = self._merge_request_transfers(list(staged.values()))
                    results = self.storage.batch_get_v2(merged)
                    ok = bool(results) and all(
                        all(pool_res) for pool_res in results.values()
                    )
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    self.stats["prefetch"] += len(staged)
                    self.stats["prefetch_tokens"] += tokens
                    self.stats["prefetch_ms"] += elapsed_ms
                    fut.set_result(ok)
                except BaseException as error:
                    logger.exception("Mooncake lookahead prefetch batch failed")
                    if not fut.done():
                        fut.set_exception(error)
            finally:
                self.prefetch_queue.task_done()

    # ---- Foreground Load Channel ----

    def finish_layer_wise_loading(self, counter_index: int) -> bool:
        # An MLA dedup peer's layers complete at start; its data arrives through
        # the broadcast on the forward stream, ordered before any later reuse.
        return self.layer_done_counter.finish(counter_index)

    def freeze_gc_once(self) -> None:
        if self.gc_frozen:
            return
        # Transfer metadata creates many short-lived lists. Keep the mature
        # model graph out of cyclic GC scans before load or offload traffic.
        freeze_gc("Mooncake direct linker")
        self.gc_frozen = True

    def start_layer_wise_loading(self) -> int:
        broadcaster = self.mla_broadcaster
        if broadcaster is not None:
            # Compare the logical load order (not local slots), including empty
            # batches, before deciding collectively whether this batch can
            # broadcast.
            plan = [
                (rid, [(t.name, list(t.keys)) for t in transfers])
                for rid, transfers in self.pending_loads.items()
            ]
            digest = hashlib.sha256(repr(plan).encode()).digest()
            digests = [None] * torch.distributed.get_world_size(self.tp_group)
            torch.distributed.all_gather_object(digests, digest, group=self.tp_group)
            if any(other != digest for other in digests):
                logger.warning("MLA linker load plans differ; using all-rank reads.")
                broadcaster = None
        if not self.pending_loads:
            return -1
        self.freeze_gc_once()
        pending = self.pending_loads
        self.pending_loads = {}

        counter_index = self.layer_done_counter.update_producer()
        if broadcaster is not None:
            indices = {}
            for transfers in pending.values():
                for transfer in transfers:
                    indices.setdefault(transfer.name, []).append(transfer.host_indices)
            prepared = broadcaster.prepare_broadcast(
                {name: torch.cat(parts) for name, parts in indices.items()},
                device_module.current_stream(),
            )
            if not broadcaster.is_src:
                for layer in range(self.num_layers):
                    self.layer_done_counter.complete(counter_index, layer)
        ready_event = device_module.Event()
        ready_event.record()
        if broadcaster is not None:
            self.broadcast_loads[counter_index] = (0, prepared, ready_event)
        if broadcaster is None or broadcaster.is_src:
            self.load_queue.put((counter_index, pending, ready_event))
        self.stats["load"] += len(pending)
        return counter_index

    def _broadcast_loaded_layers(self, index: int, threshold: int) -> None:
        batch = self.broadcast_loads.get(index)
        if batch is None:
            return
        first, prepared, ready_event = batch
        if first == 0:
            device_module.current_stream().wait_event(ready_event)
        # KV access may wait several times per layer, or skip sparse layers.
        # Launch each broadcast exactly once, in order, on the forward stream.
        for layer in range(first, threshold + 1):
            self.mla_broadcaster.broadcast_loaded_layer(layer, prepared)
        if threshold == self.num_layers - 1:
            del self.broadcast_loads[index]
        else:
            self.broadcast_loads[index] = (
                max(first, threshold + 1),
                prepared,
                ready_event,
            )

    def _merge_request_transfers(
        self, request_transfers: list[list[PoolTransfer]]
    ) -> tuple[list[PoolTransfer], int]:
        """Coalesce per-request transfers by physical pool into one batch_get_v2 call."""
        by_pool: dict[PoolName, tuple[list[str], list[torch.Tensor], PoolTransfer]] = {}
        max_pages = 0
        for transfers in request_transfers:
            req_pages = 0
            for transfer in transfers:
                if not transfer.keys or transfer.host_indices is None:
                    continue
                req_pages = max(req_pages, len(transfer.keys))
                if transfer.name not in by_pool:
                    by_pool[transfer.name] = (
                        list(transfer.keys),
                        [transfer.host_indices],
                        transfer,
                    )
                else:
                    keys, idxs, _ = by_pool[transfer.name]
                    keys.extend(transfer.keys)
                    idxs.append(transfer.host_indices)
            max_pages += req_pages
        merged = [
            PoolTransfer(
                name=name,
                keys=keys,
                host_indices=idxs[0] if len(idxs) == 1 else torch.cat(idxs),
                hit_policy=proto.hit_policy,
            )
            for name, (keys, idxs, proto) in by_pool.items()
        ]
        return merged, max_pages * self.page_size

    def load_thread_func(self) -> None:
        while True:
            task = self.load_queue.get()
            try:
                if task is None:
                    return
                counter_index, pending, ready_event = task
                try:
                    ready_event.synchronize()
                    if self.whole_batch_load and self.mla_broadcaster is None:
                        self.load_whole_batch(counter_index, list(pending.values()))
                    else:
                        self.load_layer_wise(counter_index, list(pending.values()))
                except BaseException as error:
                    self.layer_done_counter.fail(counter_index, error)
                    logger.exception("Mooncake direct load batch failed")
            finally:
                self.load_queue.task_done()

    def _refresh_transfer_leases(self, transfers: list[PoolTransfer]) -> bool:
        """Re-issue ``batch_is_exist`` on failed transfer keys to refresh Mooncake leases."""
        if not transfers:
            return False
        tagged_keys: list[str] = []
        get_comp = getattr(self.storage, "_get_hybrid_page_component_keys", None)
        tag_fn = getattr(self.storage, "_tag_keys", None)
        for transfer in transfers:
            if not transfer.keys:
                continue
            if callable(get_comp):
                comp_keys, _ = get_comp(list(transfer.keys), transfer)
            else:
                comp_keys = list(transfer.keys)
            if callable(tag_fn):
                comp_keys = tag_fn(comp_keys)
            tagged_keys.extend(comp_keys)
        if not tagged_keys:
            return False
        batch_exist = getattr(self.storage, "_batch_exist", None)
        if not callable(batch_exist):
            store = getattr(self.storage, "store", None)
            batch_exist = getattr(store, "batch_is_exist", None)
        if not callable(batch_exist):
            return False
        exist_res = batch_exist(tagged_keys)
        return bool(exist_res) and all(state == 1 for state in exist_res)

    @staticmethod
    def _subset_failed_transfers(
        transfers: list[PoolTransfer],
        results: Optional[dict],
    ) -> list[PoolTransfer]:
        """Extract only the failed page slices from ``transfers`` for a targeted retry."""
        if not results:
            return list(transfers)
        retry_transfers: list[PoolTransfer] = []
        for transfer in transfers:
            pool_res = results.get(transfer.name)
            if pool_res is None or len(pool_res) != len(transfer.keys):
                retry_transfers.append(transfer)
                continue
            failed_pages = [i for i, ok in enumerate(pool_res) if not ok]
            if not failed_pages:
                continue
            if len(failed_pages) == len(transfer.keys):
                retry_transfers.append(transfer)
                continue
            page_size = len(transfer.host_indices) // len(transfer.keys)
            idx_2d = transfer.host_indices.reshape(len(transfer.keys), page_size)
            retry_transfers.append(
                PoolTransfer(
                    name=transfer.name,
                    keys=[transfer.keys[i] for i in failed_pages],
                    host_indices=idx_2d[failed_pages].reshape(-1),
                    hit_policy=transfer.hit_policy,
                )
            )
        return retry_transfers

    def load_whole_batch(
        self, counter_index: int, request_transfers: list[list[PoolTransfer]]
    ) -> None:
        """Execute a single batched ``batch_get_v2`` GPUDirect RDMA read across all pools."""
        t0 = time.perf_counter()
        merged, tokens = self._merge_request_transfers(request_transfers)
        if not merged:
            for layer in range(self.num_layers):
                self.layer_done_counter.complete(counter_index, layer)
            return

        def _all_ok(res: Optional[dict]) -> bool:
            return bool(res) and all(all(pool_res) for pool_res in res.values())

        results = None
        first_err: Optional[BaseException] = None
        try:
            results = self.storage.batch_get_v2(merged)
        except RuntimeError as err:
            msg = str(err)
            if "LEASE_EXPIRED" in msg or "-706" in msg:
                first_err = err
            else:
                raise

        if first_err is not None or not _all_ok(results):
            retry_transfers = self._subset_failed_transfers(merged, results)
            refreshed = False
            try:
                refreshed = self._refresh_transfer_leases(retry_transfers)
            except Exception:
                logger.warning(
                    "Mooncake lease-refresh batch_is_exist failed", exc_info=True
                )
            if refreshed:
                logger.warning(
                    "Mooncake whole-batch direct RDMA get hit transient failure "
                    "(err=%s); refreshed leases for %d pool(s) and retrying once",
                    first_err,
                    len(retry_transfers),
                )
                retry_results = self.storage.batch_get_v2(retry_transfers)
                if _all_ok(retry_results):
                    results = {t.name: [True] * len(t.keys) for t in merged}
                else:
                    results = retry_results
            elif first_err is not None:
                raise first_err

        if not _all_ok(results):
            failed_pools = [
                str(name)
                for name, pool_res in (results or {}).items()
                if not all(pool_res)
            ]
            raise RuntimeError(
                f"Mooncake whole-batch direct RDMA get failed: pools={failed_pools}, "
                f"tokens={tokens}"
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.stats["load_tokens"] += tokens
        self.stats["load_ms"] += elapsed_ms
        for layer in range(self.num_layers):
            self.layer_done_counter.complete(counter_index, layer)
        self._maybe_log_stats()

    def load_layer_wise(
        self, counter_index: int, request_transfers: list[list[PoolTransfer]]
    ) -> None:
        started = []
        try:
            t0 = time.perf_counter()
            batches: dict[PoolName, tuple[list[str], list[int]]] = {}
            for transfers in request_transfers:
                for transfer in transfers:
                    keys, locations = batches.setdefault(transfer.name, ([], []))
                    component_keys, _ = self.storage._get_hybrid_page_component_keys(
                        list(transfer.keys), transfer
                    )
                    keys.extend(self.storage._tag_keys(component_keys))
                    locations.extend(
                        self.pools[transfer.name].prepare_locations(
                            transfer.host_indices
                        )
                    )
            for keys, _ in batches.values():
                result = self.storage.store.batch_get_session_start(keys)
                if list(result) != [0] * len(keys):
                    raise RuntimeError(
                        f"Mooncake get session start failed: keys={len(keys)}, "
                        f"results={result}"
                    )
                started.append(keys)

            for layer in range(self.num_layers):
                for name, (keys, locations) in batches.items():
                    meta = self.pools[name].get_prepared_layer_range_meta(
                        locations, layer
                    )
                    if meta is None:
                        continue
                    ptrs, sizes, offsets = meta
                    result = self.storage.store.batch_get_into_multi_buffer_ranges(
                        keys,
                        ptrs,
                        sizes,
                        offsets,
                    )
                    expected = [sum(item) for item in sizes]
                    if (
                        result is None
                        or isinstance(result, int)
                        or list(result) != expected
                    ):
                        raise RuntimeError(
                            f"Mooncake range get failed for pool={name}, "
                            f"layer={layer}: transferred={result}, "
                            f"expected={expected}"
                        )
                self.layer_done_counter.complete(counter_index, layer)
            self.stats["load_ms"] += (time.perf_counter() - t0) * 1000.0
        except BaseException as error:
            self.layer_done_counter.fail(counter_index, error)
            logger.exception("Mooncake layer-wise load batch failed")
        finally:
            for keys in started:
                try:
                    self.storage.store.batch_get_session_end(keys)
                except BaseException as error:
                    self.layer_done_counter.fail(counter_index, error)
                    logger.exception("Mooncake layer-wise load session cleanup failed")

    # ---- Offload & Decode Delta-Only Async Sharing Channel ----

    def offload(
        self,
        transfers: list[PoolTransfer],
        session_id: str | None = None,
        *,
        soft_pin: bool = False,
    ) -> bool:
        expanded = self.pool_group.resolve_transfers(transfers, allow_partial=True)
        if not expanded:
            return False
        self.freeze_gc_once()
        if not self.offload_owner:
            self.offload_results.put(True)
            return True
        kv = next((t for t in transfers if t.name == PoolName.KV), None)
        tokens = (
            len(kv.keys) * self.page_size
            if kv is not None
            else max((len(t.keys) for t in transfers), default=0) * self.page_size
        )
        ready_events = self.record_offload_ready()
        self.offload_queue.put(
            (expanded, tokens, ready_events, session_id, bool(soft_pin))
        )
        return True

    def offload_delta_pages(
        self,
        transfers: list[PoolTransfer],
        *,
        release_payload: Any,
        tokens: int,
        session_id: str | None = None,
        hash_resolver: Optional[
            Callable[[list[PoolTransfer]], list[PoolTransfer]]
        ] = None,
    ) -> bool:
        """Queue a non-blocking Decode delta-only output offload into Mooncake Shared L2.

        Unlike tree-node offloads, ``transfers`` cover ONLY newly generated output
        pages (+ trailing SWA) detached from a finished Decode request. The caller
        owns ``release_payload`` (the detached GPU KV slots) and frees them once
        returned by :meth:`pop_completed_delta_offloads`.
        """
        expanded = self.pool_group.resolve_transfers(
            transfers, allow_partial=True, allow_missing_kv=False
        )
        if not expanded:
            return False
        self.freeze_gc_once()
        self._inflight_delta_count += 1
        if not self.offload_owner:
            self.completed_delta_offloads.put((True, release_payload))
            return True
        ready_events, staged_copies, staged_gpu_refs = self._stage_delta_indices_async(
            expanded
        )
        self.offload_queue.put(
            _DeltaOffloadTask(
                transfers=expanded,
                tokens=tokens,
                ready_events=ready_events,
                release_payload=release_payload,
                session_id=session_id,
                hash_resolver=hash_resolver,
                staged_cpu_copies=staged_copies,
                staged_gpu_refs=staged_gpu_refs,
            )
        )
        return True

    def pop_completed_delta_offloads(self) -> list[tuple[bool, Any]]:
        done = []
        while True:
            try:
                item = self.completed_delta_offloads.get_nowait()
                self._inflight_delta_count = max(0, self._inflight_delta_count - 1)
                done.append(item)
            except Empty:
                break
        return done

    def has_inflight_delta_offloads(self) -> bool:
        return self._inflight_delta_count > 0

    @staticmethod
    def _maybe_create_delta_copy_stream() -> Any:
        stream_cls = getattr(device_module, "Stream", None)
        stream_ctx = getattr(device_module, "stream", None)
        if stream_cls is None or stream_ctx is None:
            return None
        try:
            if not torch.cuda.is_available():
                return None
            return stream_cls()
        except Exception:
            return None

    def _acquire_delta_pinned_buf(self, numel: int, dtype: torch.dtype) -> torch.Tensor:
        with self._delta_pool_lock:
            for i in range(len(self._delta_pinned_pool) - 1, -1, -1):
                buf = self._delta_pinned_pool[i]
                if buf.dtype == dtype and buf.numel() >= numel:
                    return self._delta_pinned_pool.pop(i)
        cap = max(int(numel), 4096)
        return torch.empty((cap,), dtype=dtype, device="cpu", pin_memory=self._delta_pin_memory)

    def _release_delta_pinned_buf(self, buf: torch.Tensor) -> None:
        with self._delta_pool_lock:
            if len(self._delta_pinned_pool) < 64:
                self._delta_pinned_pool.append(buf)

    def _stage_delta_indices_async(
        self, expanded: list[PoolTransfer]
    ) -> tuple[
        list[Any],
        Optional[dict[int, tuple[torch.Tensor, int, tuple[int, ...]]]],
        Optional[list[torch.Tensor]],
    ]:
        """Stage GPU delta ``host_indices`` to pinned CPU memory on a dedicated
        non-blocking CUDA side stream so the background offload thread never
        executes Legacy Stream-0 synchronous ``cudaMemcpy D2H`` inside
        ``batch_set_v2``."""
        copy_stream = self._delta_copy_stream
        stream_ctx = getattr(device_module, "stream", None)
        if copy_stream is None or stream_ctx is None:
            return self.record_offload_ready(), None, None
        unique_gpu: dict[int, torch.Tensor] = {}
        transfer_map: list[tuple[int, int]] = []
        for idx_pos, xfer in enumerate(expanded):
            hi = xfer.host_indices
            if hi is not None and hi.is_cuda and hi.numel() > 0:
                tid = id(hi)
                unique_gpu.setdefault(tid, hi)
                transfer_map.append((idx_pos, tid))
        if not unique_gpu:
            return self.record_offload_ready(), None, None

        # GPU-side dependency only (zero CPU sync, zero Legacy Stream-0 barrier):
        # copy_stream waits for both the index-producing stream and forward_stream
        # (KV writes), so one copy_done event guarantees KV + CPU indices ready.
        cur_evt = device_module.Event()
        cur_evt.record()
        copy_stream.wait_event(cur_evt)
        if self.forward_stream is not None:
            kv_evt = device_module.Event()
            kv_evt.record(self.forward_stream)
            copy_stream.wait_event(kv_evt)

        staged_by_id: dict[int, tuple[torch.Tensor, int, tuple[int, ...]]] = {}
        gpu_refs: list[torch.Tensor] = []
        with stream_ctx(copy_stream):
            for tid, gpu_t in unique_gpu.items():
                flat = gpu_t.detach().reshape(-1)
                n = int(flat.numel())
                pinned = self._acquire_delta_pinned_buf(n, flat.dtype)
                pinned[:n].copy_(flat, non_blocking=True)
                staged_by_id[tid] = (pinned, n, tuple(gpu_t.shape))
                gpu_refs.append(flat)
            copy_done = device_module.Event()
            copy_done.record(copy_stream)

        staged_copies = {idx_pos: staged_by_id[tid] for idx_pos, tid in transfer_map}
        return [copy_done], staged_copies, gpu_refs

    def offload_thread_func(self) -> None:
        no_deferred = object()
        deferred_next: Any = no_deferred
        while True:
            if deferred_next is not no_deferred:
                task = deferred_next
                deferred_next = no_deferred
            else:
                task = self.offload_queue.get()
            if task is None:
                self.offload_queue.task_done()
                return
            if isinstance(task, _DeltaOffloadTask):
                batch: list[_DeltaOffloadTask] = [task]
                while len(batch) < self._delta_max_batch:
                    try:
                        nxt = self.offload_queue.get_nowait()
                    except Empty:
                        break
                    if isinstance(nxt, _DeltaOffloadTask):
                        batch.append(nxt)
                    else:
                        deferred_next = nxt
                        break
                try:
                    self._run_delta_offload_batch(batch)
                except BaseException:
                    logger.exception("Mooncake delta offload batch failed")
                finally:
                    for _ in batch:
                        self.offload_queue.task_done()
                continue
            try:
                expanded, tokens, ready_events, session_id, soft_pin = task
                for event in ready_events:
                    event.synchronize()
                extra_dict: dict[str, Any] = {}
                if session_id:
                    extra_dict["session_id"] = session_id
                if soft_pin:
                    extra_dict["soft_pin"] = True
                extra_info = (
                    HiCacheStorageExtraInfo(extra_info=extra_dict)
                    if extra_dict
                    else None
                )
                t0 = time.perf_counter()
                results = self.storage.batch_set_v2(expanded, extra_info)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                success = all(all(pool_results) for pool_results in results.values())
                if success:
                    self.stats["offload"] += 1
                    self.stats["offload_tokens"] += tokens
                    self.stats["offload_ms"] += elapsed_ms
                    if soft_pin:
                        self.stats["offload_soft_pinned"] += 1
                    if self.stats["offload"] == 1:
                        logger.info(
                            "Mooncake direct linker offload: tokens=%d ms=%.2f",
                            tokens,
                            elapsed_ms,
                        )
                self.offload_results.put(success)
                self._maybe_log_stats()
            except BaseException:
                logger.exception("Mooncake offload failed")
                if isinstance(task, _DeltaOffloadTask):
                    self.completed_delta_offloads.put((False, task.release_payload))
                else:
                    self.offload_results.put(False)
            finally:
                self.offload_queue.task_done()

    def _materialize_delta_cpu_indices(self, task: _DeltaOffloadTask) -> None:
        """Wait for non-blocking side-stream copy & swap CPU tensors onto transfers."""
        try:
            for event in task.ready_events:
                event.synchronize()
        finally:
            task.staged_gpu_refs = None
        staged = task.staged_cpu_copies
        if not staged:
            return
        task.staged_cpu_copies = None
        # Deduplicate pinned buffers (C1/C2/INDEXER share one pinned copy).
        materialized: dict[int, torch.Tensor] = {}
        unique_bufs: dict[int, torch.Tensor] = {}
        try:
            for idx_pos, (pinned, n, shape) in staged.items():
                bid = id(pinned)
                unique_bufs.setdefault(bid, pinned)
                cpu_t = materialized.get(bid)
                if cpu_t is None:
                    cpu_t = pinned[:n].reshape(shape).to(dtype=torch.int64, copy=True)
                    materialized[bid] = cpu_t
                task.transfers[idx_pos].host_indices = cpu_t
        finally:
            for buf in unique_bufs.values():
                self._release_delta_pinned_buf(buf)

    def _run_delta_offload(self, task: _DeltaOffloadTask) -> None:
        self._run_delta_offload_batch([task])

    def _run_delta_offload_batch(self, tasks: list[_DeltaOffloadTask]) -> None:
        # Prepare each task individually (materialize CPU indices + O(delta) hash),
        # then coalesce consecutive compatible tasks into one batched batch_set_v2 RPC.
        ready_items: list[tuple[_DeltaOffloadTask, list[PoolTransfer]]] = []
        for task in tasks:
            try:
                self._materialize_delta_cpu_indices(task)
                transfers = task.transfers
                if task.hash_resolver is not None:
                    transfers = task.hash_resolver(transfers)
                if not transfers or not self.offload_owner:
                    self.completed_delta_offloads.put((True, task.release_payload))
                    continue
                ready_items.append((task, transfers))
            except BaseException:
                logger.exception("Mooncake delta offload prep failed")
                self.completed_delta_offloads.put((False, task.release_payload))

        if not ready_items:
            return

        # Partition into coalesced RPC groups: same session_id and disjoint keys per pool.
        groups: list[list[tuple[_DeltaOffloadTask, list[PoolTransfer]]]] = []
        cur_group: list[tuple[_DeltaOffloadTask, list[PoolTransfer]]] = []
        cur_session: Optional[str] = None
        cur_seen_keys: dict[PoolName, set[str]] = {}
        for item in ready_items:
            task, transfers = item
            conflict = False
            if cur_group:
                if task.session_id != cur_session:
                    conflict = True
                else:
                    for xfer in transfers:
                        seen = cur_seen_keys.get(xfer.name)
                        if seen and any(k in seen for k in xfer.keys):
                            conflict = True
                            break
            if conflict:
                groups.append(cur_group)
                cur_group = []
                cur_seen_keys = {}
            if not cur_group:
                cur_session = task.session_id
            cur_group.append(item)
            for xfer in transfers:
                cur_seen_keys.setdefault(xfer.name, set()).update(xfer.keys)
        if cur_group:
            groups.append(cur_group)

        for group in groups:
            if len(group) == 1:
                task, transfers = group[0]
                try:
                    extra_info = (
                        HiCacheStorageExtraInfo(extra_info={"session_id": task.session_id})
                        if task.session_id
                        else None
                    )
                    t0 = time.perf_counter()
                    results = self.storage.batch_set_v2(transfers, extra_info)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    success = all(all(pool_results) for pool_results in results.values())
                    if success:
                        self.stats["delta_offload"] += 1
                        self.stats["delta_offload_tokens"] += task.tokens
                        self.stats["delta_offload_ms"] += elapsed_ms
                    self.completed_delta_offloads.put((success, task.release_payload))
                except BaseException:
                    logger.exception("Mooncake delta offload failed")
                    self.completed_delta_offloads.put((False, task.release_payload))
                continue

            # Coalesced multi-request delta offload: merge by PoolName -> ONE batch_set_v2 RPC!
            try:
                by_pool: dict[
                    PoolName, tuple[list[str], list[torch.Tensor], PoolTransfer]
                ] = {}
                slices: list[list[tuple[PoolName, int, int]]] = []
                for _task, transfers in group:
                    task_slices: list[tuple[PoolName, int, int]] = []
                    for xfer in transfers:
                        if not xfer.keys or xfer.host_indices is None:
                            continue
                        if xfer.name not in by_pool:
                            by_pool[xfer.name] = (
                                list(xfer.keys),
                                [xfer.host_indices],
                                xfer,
                            )
                            task_slices.append((xfer.name, 0, len(xfer.keys)))
                        else:
                            keys, idxs, _ = by_pool[xfer.name]
                            start = len(keys)
                            keys.extend(xfer.keys)
                            idxs.append(xfer.host_indices)
                            task_slices.append((xfer.name, start, len(keys)))
                    slices.append(task_slices)
                merged = [
                    PoolTransfer(
                        name=name,
                        keys=keys,
                        host_indices=(
                            idxs[0] if len(idxs) == 1 else torch.cat(idxs)
                        ),
                        hit_policy=proto.hit_policy,
                    )
                    for name, (keys, idxs, proto) in by_pool.items()
                ]
                session_id = group[0][0].session_id
                extra_info = (
                    HiCacheStorageExtraInfo(extra_info={"session_id": session_id})
                    if session_id
                    else None
                )
                t0 = time.perf_counter()
                results = self.storage.batch_set_v2(merged, extra_info)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                per_task_ms = elapsed_ms / len(group)
                for (task, _transfers), task_slices in zip(group, slices):
                    ok = True
                    for pool_name, start, end in task_slices:
                        pool_res = results.get(pool_name)
                        if pool_res is None or not all(pool_res[start:end]):
                            ok = False
                            break
                    if ok:
                        self.stats["delta_offload"] += 1
                        self.stats["delta_offload_tokens"] += task.tokens
                        self.stats["delta_offload_ms"] += per_task_ms
                    self.completed_delta_offloads.put((ok, task.release_payload))
            except BaseException:
                logger.exception("Mooncake coalesced delta offload failed")
                for task, _transfers in group:
                    self.completed_delta_offloads.put((False, task.release_payload))
        self._maybe_log_stats()

    def _maybe_log_stats(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_stats_log_t < 60.0:
            return
        self._last_stats_log_t = now
        s = self.get_stats()
        logger.info(
            "MOONCAKE_L2_STATS lookup=%d (%.2fms memo_h=%d memo_m=%d pre_h=%d fast_p=%d exact=%d swa_replay=%d) "
            "load=%d (%dtok %.2fms) prefetch=%d (%dtok %.2fms) "
            "offload=%d (%dtok %.2fms pin=%d skip_reoffload=%dtok) "
            "delta_offload=%d (%dtok %.2fms)",
            s["lookup"],
            s["lookup_mean_ms"],
            s["lookup_memo_hits"],
            s["lookup_memo_misses"],
            s["lookup_prelookup_hits"],
            s["lookup_fast_miss_probes"],
            s["exact_hits"],
            s["swa_branch_replays"],
            s["load"],
            s["load_tokens"],
            s["load_mean_ms"],
            s["prefetch"],
            s["prefetch_tokens"],
            s["prefetch_mean_ms"],
            s["offload"],
            s["offload_tokens"],
            s["offload_mean_ms"],
            s["offload_soft_pinned"],
            s["skipped_reoffload_tokens"],
            s["delta_offload"],
            s["delta_offload_tokens"],
            s["delta_offload_mean_ms"],
        )

    def get_stats(self) -> dict[str, Any]:
        s = dict(self.stats)
        s["lookup_mean_ms"] = s["lookup_ms"] / s["lookup"] if s["lookup"] else 0.0
        s["load_mean_ms"] = s["load_ms"] / s["load"] if s["load"] else 0.0
        s["prefetch_mean_ms"] = (
            s["prefetch_ms"] / s["prefetch"] if s["prefetch"] else 0.0
        )
        s["offload_mean_ms"] = s["offload_ms"] / s["offload"] if s["offload"] else 0.0
        s["delta_offload_mean_ms"] = (
            s["delta_offload_ms"] / s["delta_offload"] if s["delta_offload"] else 0.0
        )
        return s

    def num_completed_offloads(self) -> int:
        return self.offload_results.qsize()

    def pop_completed_offload(self) -> bool:
        return self.offload_results.get_nowait()

    def reset(self) -> None:
        self.pending_loads.clear()
        self.staged_prefetches.clear()
        self.load_queue.join()
        self.prefetch_queue.join()
        self.offload_queue.join()
        self.broadcast_loads.clear()
        while True:
            try:
                self.offload_results.get_nowait()
            except Empty:
                break
        self.pop_completed_delta_offloads()
        self.layer_done_counter.reset()

    def close(self) -> None:
        self.reset()
        self.load_queue.put(None)
        self.prefetch_queue.put(None)
        self.offload_queue.put(None)
        self.load_thread.join()
        self.prefetch_thread.join()
        self.offload_thread.join()
        self._maybe_log_stats(force=True)
        self.storage.close()
        if self.mla_broadcaster is not None:
            self.mla_broadcaster.destroy()
