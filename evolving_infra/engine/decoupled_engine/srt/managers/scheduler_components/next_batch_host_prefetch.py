"""Lookahead async prefetch for upcoming prefill batches without changing admission order.

Supports both:
1. External-linker direct GPUDirect RDMA lookahead (e.g., Mooncake Shared L2 ->
   request-private GPU HBM slots), and
2. HiCache host-tier H2D lookahead (DSA and DeepSeek-V4.1 hybrid-SWA pools).

Prepare runs after the current batch owns its KV and BEFORE launching its forward,
capturing the load fence covering older forwards only. Submit runs immediately
after the current batch launches onto the forward stream so the ~5-15 ms RDMA /
H2D transfer overlaps completely with the ~190-340 ms prefill forward (~0 ms
exposed load latency), without pinning deep-queue GPU HBM.
"""

from __future__ import annotations

import logging
import os
import time

import torch

from decoupled_engine.srt.environ import envs
from decoupled_engine.srt.managers.scheduler_components.phase_timers import phase
from decoupled_engine.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)


class NextBatchHostPrefetch:
    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.cache = scheduler.tree_cache
        self.pins = []
        self.completion = None
        self.prepared = None
        self.prepared_fence = None
        self.max_tokens = envs.SGLANG_HICACHE_PREFETCH_MAX_TOKENS.get()
        self.lookahead_batches = max(
            1, envs.SGLANG_HICACHE_PREFETCH_LOOKAHEAD_BATCHES.get()
        )
        from decoupled_engine.srt.mem_cache.deepseek_v4_memory_pool import (
            DeepSeekV4TokenToKVPool,
        )
        from decoupled_engine.srt.mem_cache.memory_pool import DSATokenToKVPool
        from decoupled_engine.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        self.is_linker_mode = bool(
            getattr(scheduler, "enable_unified_cache_external_linker", False)
            and isinstance(self.cache, UnifiedRadixCache)
            and self.cache.linker is not None
        )
        self._linker_submitted = False

        if self.is_linker_mode:
            if not (
                scheduler.enable_overlap
                and not scheduler.is_hybrid_ssm
                and not scheduler.enable_lora
                and get_parallel().pp_size == 1
                and get_parallel().attn_cp_size == 1
                and scheduler.chunked_prefill_size
                and self.max_tokens > 0
            ):
                raise ValueError(
                    "Next-batch external-linker prefetch requires overlap UnifiedRadixCache"
                )
            logger.info(
                "Next-batch lookahead prefetch enabled (external linker mode): "
                "lookahead_batches=%d max_tokens=%d",
                self.lookahead_batches,
                self.max_tokens,
            )
            return

        kvcache = scheduler.token_to_kv_pool_allocator.get_kvcache()
        if not (
            scheduler.enable_overlap
            and scheduler.enable_hierarchical_cache
            and isinstance(self.cache, UnifiedRadixCache)
            and self.cache.buffer_pipeline is None
            and isinstance(kvcache, (DSATokenToKVPool, DeepSeekV4TokenToKVPool))
            and not scheduler.is_hybrid_ssm
            and not scheduler.enable_lora
            and get_parallel().pp_size == 1
            and get_parallel().attn_cp_size == 1
            and scheduler.chunked_prefill_size
            and self.max_tokens > 0
        ):
            raise ValueError(
                "Next-batch host prefetch requires overlap DSA/DeepSeek-V4 HiCache"
            )
        # Only enforce NCCL implicit ordering when an NCCL host-dedup fan-out is
        # actually active (DP-attention has host_dedup=None; IPC fan-out uses no NCCL).
        dedup = getattr(self.cache.cache_controller, "host_dedup", None)
        uses_nccl_fanout = (
            dedup is not None and getattr(dedup, "ipc_fanout", None) is None
        )
        if uses_nccl_fanout and (
            os.environ.get("NCCL_LAUNCH_ORDER_IMPLICIT") != "1"
            or torch.cuda.nccl.version() < (2, 26, 0)
        ):
            raise ValueError("Next-batch host prefetch requires NCCL implicit ordering")
        logger.info(
            "Next-batch lookahead prefetch enabled (host-tier mode): "
            "is_hybrid_swa=%s lookahead_batches=%d max_tokens=%d",
            scheduler.is_hybrid_swa,
            self.lookahead_batches,
            self.max_tokens,
        )

    def finish(self):
        if self.is_linker_mode:
            if not self._linker_submitted:
                return
            started = time.perf_counter()
            with phase("prefetch.finish"):
                ready_tokens = self.cache.linker.finish_prefetch()
            self._linker_submitted = False
            logger.debug(
                "Next-batch external-linker prefetch ready: requests=%d tokens=%d tail_wait_ms=%.3f",
                len(self.pins),
                ready_tokens,
                (time.perf_counter() - started) * 1000.0,
            )
            return

        if self.completion is None:
            return
        started = time.perf_counter()
        # A local query is insufficient: every TP rank must finish before the
        # normal collective loading_check publishes the GPU prefix as reusable.
        with phase("prefetch.finish"):
            self.completion.finish_event.synchronize()
            self.cache.loading_check()
        logger.debug(
            "Next-batch host prefetch ready: requests=%d tokens=%d tail_wait_ms=%.3f",
            len(self.pins),
            self.completion.num_tokens,
            (time.perf_counter() - started) * 1000.0,
        )
        self.completion = None

    def release(self, batch=None):
        """Normal admission now owns its locks; unchosen/canceled rows unpin too."""
        admitted = set(batch.reqs) if batch is not None else set()
        admitted_rids = {req.rid for req in admitted}
        for req, node, lock in self.pins:
            if lock is not None:
                self.cache.dec_lock_ref(node, lock)
            if req not in admitted:
                req.prefetched_host_hit_length = 0
        if self.is_linker_mode:
            self.cache.linker.release_unadmitted_prefetches(admitted_rids)
        if self.pins:
            logger.debug(
                "Next-batch lookahead prefetch consumed: next_batch=%d prepared=%d",
                sum(req in admitted for req, _, _ in self.pins),
                len(self.pins),
            )
        self.pins.clear()

    def prepare(self, batch):
        with phase("prefetch.prepare"):
            if self.is_linker_mode:
                self._prepare_linker(batch)
                return
            self._prepare_hicache(batch)

    def _prepare_linker(self, batch):
        s = self.scheduler
        linker = self.cache.linker
        assert not self._linker_submitted and self.prepared_fence is None and not self.pins
        if batch is None or linker.inflight_prefetches:
            return

        per_batch_budget = min(s.chunked_prefill_size, s.max_prefill_tokens)
        budget = per_batch_budget * self.lookahead_batches
        if s.chunked_req is not None:
            req = s.chunked_req
            budget -= min(
                budget,
                len(req.full_untruncated_fill_ids) - req.extend_end,
            )
        slots = s.req_to_token_pool.available_size()
        max_reqs = s.server_args.prefill_max_requests
        if max_reqs is not None:
            slots = min(
                slots,
                max_reqs * self.lookahead_batches - int(s.chunked_req is not None),
            )

        loaded = 0
        for req in s.waiting_queue:
            if budget <= 0 or slots <= 0:
                break
            if req.finished() or req.pending_bootstrap or req.beam_group is not None:
                continue
            req.init_next_round_input(self.cache)
            host_hit = req.host_hit_length
            uncached = max(
                1,
                len(req.full_untruncated_fill_ids) - req.prefix_len - host_hit,
            )
            budget -= min(
                budget, ((uncached + s.page_size - 1) // s.page_size) * s.page_size
            )
            slots -= 1
            if host_hit <= 0 or loaded + host_hit > self.max_tokens:
                continue
            if not linker.has_hit(req.rid) or req.rid in linker.ready_prefetches:
                continue
            # Preserve room for the next computation without pinning deep-queue GPU HBM.
            capacity = (
                s.token_to_kv_pool_allocator.available_size()
                + self.cache.evictable_size()
                - 2 * s.chunked_prefill_size
            )
            if host_hit > capacity:
                continue
            staged = linker.stage_prefetch(req)
            if staged > 0:
                anchor = req.last_node
                lock = (
                    self.cache.inc_lock_ref(anchor).to_dec_params()
                    if anchor is not None
                    else None
                )
                self.pins.append((req, anchor, lock))
                req.prefetched_host_hit_length = staged
                loaded += staged
        if not self.pins:
            return
        # Record fence BEFORE run_batch(batch) launches: waits only on older forwards.
        self.prepared_fence = linker.capture_prefetch_fence()

    def _prepare_hicache(self, batch):
        s = self.scheduler
        cc = self.cache.cache_controller
        assert self.completion is None and self.prepared is None and not self.pins
        # Admission may have a queued failed/partial load; never mix it into
        # lookahead or change the event belonging to the current batch.
        if batch is None or cc.load_queue:
            return
        per_batch_budget = min(s.chunked_prefill_size, s.max_prefill_tokens)
        budget = per_batch_budget * self.lookahead_batches
        if s.chunked_req is not None:
            req = s.chunked_req
            budget -= min(
                budget,
                len(req.full_untruncated_fill_ids) - req.extend_end,
            )
        slots = s.req_to_token_pool.available_size()
        max_reqs = s.server_args.prefill_max_requests
        if max_reqs is not None:
            slots = min(
                slots,
                max_reqs * self.lookahead_batches - int(s.chunked_req is not None),
            )
        loaded = 0
        for req in s.waiting_queue:
            if budget <= 0 or slots <= 0:
                break
            if req.finished() or req.pending_bootstrap or req.beam_group is not None:
                continue
            if s.enable_hicache_storage:
                if not self.cache.check_prefetch_progress(req.cache_request_handle):
                    continue
                storage_hit, storage_start = self.cache.pop_prefetch_loaded_span(
                    req.cache_request_handle
                )
                if storage_hit:
                    req.storage_hit_length = storage_hit
                    req.storage_hit_start = storage_start
                    req.host_hit_is_storage = False
            req.init_next_round_input(self.cache)
            host_hit = req.host_hit_length
            uncached = max(
                1,
                len(req.full_untruncated_fill_ids) - req.prefix_len - host_hit,
            )
            budget -= min(
                budget, ((uncached + s.page_size - 1) // s.page_size) * s.page_size
            )
            slots -= 1
            if host_hit <= 0 or loaded + host_hit > self.max_tokens:
                continue
            capacity = (
                s.token_to_kv_pool_allocator.available_size()
                + self.cache.evictable_size()
                - 2 * s.chunked_prefill_size
            )
            if host_hit > capacity:
                continue
            node = req.best_match_node
            if node in self.cache.ongoing_load_back:
                continue
            if self.cache.load_back(node, mem_quota=capacity, req=req):
                lock = self.cache.inc_lock_ref(node).to_dec_params()
                self.pins.append((req, node, lock))
                req.prefetched_host_hit_length = host_hit
                loaded += host_hit
        if not self.pins:
            return
        self.prepared = cc.prepare_loading()

    def submit(self):
        with phase("prefetch.submit"):
            if self.is_linker_mode:
                if self.prepared_fence is not None:
                    fence = self.prepared_fence
                    self.prepared_fence = None
                    self._linker_submitted = self.cache.linker.submit_prefetch(fence)
                # Overlap waiting-queue Mooncake ExistKey lookups with the GPU forward
                # that just launched so admission & lookahead see ~0 ms match() latency.
                prelookup = getattr(
                    self.cache.linker, "prelookup_waiting_requests", None
                )
                if prelookup is not None and self.scheduler.waiting_queue:
                    prelookup(self.scheduler.waiting_queue)
                return

            if self.prepared is None:
                return
            cc = self.cache.cache_controller
            cc.submit_loading(self.prepared, wait_on_caller=False, defer_broadcast=True)
            self.prepared = None
            self.completion = cc.ack_load_queue[-1]
            logger.debug(
                "Next-batch host prefetch submitted: rids=%s tokens=%d bytes=%d",
                [req.rid for req, _, _ in self.pins],
                self.completion.num_tokens,
                self.completion.num_bytes,
            )
