# Copyright 2026 The evolving-infra Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
# Adapted from DeepInfer csrc/engine/mtp_varlen.hpp@a679bb8,
# deepinfer/worker/cuda_graph_runner.py@a679bb8, and
# deepinfer/worker/worker.py@a679bb8, modified for evolving-infra.
"""Online confidence-adaptive variable-length verification (MTP_VARLEN).

Combines three components:
1. Fine-grained verify CUDA graph token buckets (e.g. 16-token or 8-token spacing)
   eliminating coarse bs-step padding jumps at high batch sizes.
2. Startup CUDA-event profiling of captured verify buckets (``decode_perf_curve``)
   plus non-blocking online ``ForwardRuntimeEstimator`` (context-length slope) and
   ``SamplerRuntimeEstimator`` (draft + accept overhead per ``num_seqs``).
3. Throughput-maximizing verify budget selection using N-2 lagged confidence
   (zero host sync, mathematically independent of step N's draft tokens ->
   100% lossless under Proc 4 / Proc 3).
"""

from __future__ import annotations

import bisect
import math
from collections import deque
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import msgspec
import torch


class SamplerRuntimeEstimator:
    """Sliding-window estimator for non-verify step overhead (draft + accept)
    in milliseconds. Adapted from DeepInfer SamplerRuntimeEstimator (mtp_varlen.hpp).

    When ``quantile < 0.5`` (e.g. 0.15 over a 32-step window), tracks the lower
    quantile to reject non-negative EP24 MegaMoE L0 barrier-spin noise on top of
    pure GPU draft+accept execution time.
    """

    _WINDOW_SIZE = 9
    _MIN_SAMPLES = 5

    def __init__(
        self,
        *,
        window_size: int = _WINDOW_SIZE,
        min_samples: int = _MIN_SAMPLES,
        quantile: float = 0.5,
    ) -> None:
        self._window_size = max(1, int(window_size))
        self._min_samples = max(1, int(min_samples))
        self._quantile = max(0.0, min(1.0, float(quantile)))
        self._samples: List[float] = []
        self._next: int = 0
        self._median_ms: float = 0.0

    def update(self, value_ms: float) -> None:
        val = float(value_ms)
        if not (val >= 0.0) or val != val:  # guard NaN / negative
            return
        if len(self._samples) < self._window_size:
            self._samples.append(val)
        else:
            self._samples[self._next] = val
        self._next = (self._next + 1) % self._window_size
        s = sorted(self._samples)
        n = len(s)
        if self._quantile == 0.5:
            mid = n // 2
            self._median_ms = 0.5 * (s[mid - 1] + s[mid]) if (n % 2 == 0) else s[mid]
        else:
            q_idx = min(n - 1, max(0, int(self._quantile * (n - 1))))
            self._median_ms = s[q_idx]

    def get(self) -> Optional[float]:
        return self._median_ms if len(self._samples) >= self._min_samples else None


class ForwardRuntimeEstimator:
    """Two-level sliding-window median estimator for context-length-dependent
    verify forward slope ``(forward_ms - baseline_ms) / graph_size``.

    Adapted from DeepInfer ForwardRuntimeEstimator (mtp_varlen.hpp):
    maintains the last 5000 steps, computes per-graph-size medians for every
    graph size with >= 10 samples, and returns the equal-weighted median across
    qualified graph sizes.
    """

    _WINDOW_SIZE = 5000
    _MIN_SAMPLES = 10

    def __init__(self) -> None:
        self._window: Deque[Tuple[int, float]] = deque()
        self._samples_by_graph: Dict[int, List[float]] = {}
        self._graph_medians: List[float] = []

    @staticmethod
    def _median_sorted(arr: List[float]) -> float:
        n = len(arr)
        mid = n // 2
        return 0.5 * (arr[mid - 1] + arr[mid]) if (n % 2 == 0) else arr[mid]

    def _remove_median(self, val: float) -> None:
        idx = bisect.bisect_left(self._graph_medians, val)
        if idx < len(self._graph_medians) and self._graph_medians[idx] == val:
            self._graph_medians.pop(idx)

    def _update_graph(self, graph_size: int, value: float, insert: bool) -> None:
        samples = self._samples_by_graph.get(graph_size)
        if samples is None:
            if not insert:
                return
            samples = []
            self._samples_by_graph[graph_size] = samples

        if len(samples) >= self._MIN_SAMPLES:
            self._remove_median(self._median_sorted(samples))

        if insert:
            bisect.insort(samples, value)
        else:
            idx = bisect.bisect_left(samples, value)
            if idx < len(samples) and samples[idx] == value:
                samples.pop(idx)

        if len(samples) >= self._MIN_SAMPLES:
            bisect.insort(self._graph_medians, self._median_sorted(samples))
        elif len(samples) == 0:
            self._samples_by_graph.pop(graph_size, None)

    def update(self, graph_size: int, normalized_residual: float) -> None:
        val = float(normalized_residual)
        if val != val:  # NaN guard
            return
        if len(self._window) == self._WINDOW_SIZE:
            old_graph, old_value = self._window.popleft()
            self._update_graph(old_graph, old_value, insert=False)
        self._window.append((graph_size, val))
        self._update_graph(graph_size, val, insert=True)

    def get(self) -> float:
        if not self._graph_medians:
            return 0.0
        return self._median_sorted(self._graph_medians)


def tight_ragged_capture_slots(
    num_tokens: int,
    *,
    max_bs: int,
    req_width: int,
    min_avg_len: float = 3.0,
) -> int:
    """Monotone tight per-bucket capture slot count for online MTP_VARLEN.

    Avoids padding every bucket >= max_bs to max_bs dummy requests (which bloats
    attention/indexer/mamba work 2-3x inside the verify CUDA graph). Always
    monotone non-decreasing in ``num_tokens`` and guarantees ``slots >= bs``
    for every batch with average verify length >= ``min_avg_len`` (default 3.0).
    """
    t = int(num_tokens)
    cap = int(max_bs)
    if t <= 0 or cap <= 0:
        return 0
    w = max(1, int(req_width))
    min_pack = (t + w - 1) // w
    tight = int(math.ceil(t / max(1.0, float(min_avg_len))))
    return min(max(tight, min_pack), t, cap)


def build_online_mtp_varlen_token_buckets(
    *,
    capture_bs: Sequence[int],
    max_bs: int,
    req_width: int,
    interval: int = 16,
    high_threshold: int = 768,
) -> List[int]:
    """Build fine-grained verify CUDA graph token buckets for online MTP_VARLEN.

    Adapted from DeepInfer build_graph_batch_sizes (cuda_graph_runner.py@a679bb8):
    - Keeps exact ``bs * req_width`` for small batches (``bs <= 16``) so small
      batches remain zero-pad.
    - Uses ``interval`` (default 16, or 8 when configured) up to ``high_threshold``
      (768 tokens, covering up to bs=128 at full gamma=5).
    - Above ``high_threshold``, steps by ``max(interval * 2, 32)`` up to
      ``max_bs * req_width`` to keep total captured graph count compact.
    """
    max_tokens = int(max_bs) * int(req_width)
    if max_tokens <= 0:
        return []
    step = max(1, int(interval))
    high_step = max(step * 2, 32)
    buckets: set[int] = set()

    for bs in capture_bs:
        b = int(bs)
        if b <= 0:
            continue
        if b <= 16:
            t = b * int(req_width)
            if t <= max_tokens:
                buckets.add(t)

    start_fine = min(max_tokens, max(step, ((16 * int(req_width) + step - 1) // step) * step))
    mid_cap = min(max_tokens, int(high_threshold))
    t = start_fine
    while t <= mid_cap:
        buckets.add(t)
        t += step

    if max_tokens > mid_cap:
        t = ((mid_cap + high_step) // high_step) * high_step
        while t <= max_tokens:
            buckets.add(t)
            t += high_step

    buckets.add(max_tokens)
    return sorted(b for b in buckets if 0 < b <= max_tokens)


def interpolate_decode_perf_curve(
    *,
    anchors: Sequence[Tuple[int, float]],
    all_buckets: Sequence[int],
) -> List[Tuple[int, float]]:
    """Linearly interpolate startup-profiled anchor ``(graph_size, ms)`` pairs
    onto every captured verify bucket, preserving genuinely faster tile-aligned
    buckets (e.g. multiples of 128/256) without artificial upward clamping."""
    if not anchors or not all_buckets:
        return []
    pts_map: Dict[int, float] = {}
    for g, ms in anchors:
        pts_map[int(g)] = max(1e-4, float(ms))
    pts = sorted(pts_map.items())
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    out: List[Tuple[int, float]] = []
    for b in sorted(set(int(x) for x in all_buckets if x > 0)):
        if b <= xs[0]:
            ms = ys[0]
        elif b >= xs[-1]:
            ms = ys[-1]
        else:
            hi = bisect.bisect_left(xs, b)
            if xs[hi] == b:
                ms = ys[hi]
            else:
                lo = hi - 1
                frac = (b - xs[lo]) / float(xs[hi] - xs[lo])
                ms = ys[lo] + frac * (ys[hi] - ys[lo])
        out.append((b, max(1e-4, ms)))
    return out


class OnlineMtpDecision(msgspec.Struct, frozen=True):
    budget: int
    graph_num_tokens: int
    predicted_step_ms: float
    predicted_throughput_tok_per_ms: float


class OnlineMtpVarlenPlanner:
    """Online confidence-adaptive token-budget planner.

    Adapted from DeepInfer MTPVarlen (csrc/engine/mtp_varlen.hpp@a679bb8).
    Takes N-2 lagged survival probabilities on CPU and chooses the captured
    verify bucket maximizing ``expected_accepted / estimated_step_ms``.
    """

    def __init__(
        self,
        *,
        gamma: int,
        min_verify_ratio: float = 0.0,
        use_const_residual: bool = False,
        use_min_estimator: bool = False,
    ) -> None:
        self.gamma = int(gamma)
        self.min_verify_ratio = max(0.0, min(1.0, float(min_verify_ratio)))
        self.use_const_residual = bool(use_const_residual)
        self.use_min_estimator = bool(use_min_estimator)
        self._curve_sizes: List[int] = []
        self._curve_ms: List[float] = []
        self._curve_sizes_t: Optional[torch.Tensor] = None
        self._curve_ms_t: Optional[torch.Tensor] = None
        self._forward_time_slope = ForwardRuntimeEstimator()
        self._context_offset_by_num_seqs: Dict[int, SamplerRuntimeEstimator] = {}
        self._context_offset_fallback = self._new_sampler_estimator(quantile=0.20)
        self._sampler_time_by_num_seqs: Dict[int, SamplerRuntimeEstimator] = {}
        self._sampler_time_fallback = self._new_sampler_estimator(quantile=0.15)
        self.runtime_updates: int = 0

    def _new_sampler_estimator(self, *, quantile: float) -> SamplerRuntimeEstimator:
        if self.use_min_estimator:
            return SamplerRuntimeEstimator(
                window_size=32, min_samples=5, quantile=quantile
            )
        return SamplerRuntimeEstimator()

    @property
    def has_curve(self) -> bool:
        return bool(self._curve_sizes)

    def set_decode_perf_curve(self, curve: Sequence[Tuple[int, float]]) -> None:
        pts_map: Dict[int, float] = {}
        for g, ms in curve:
            pts_map[int(g)] = max(1e-4, float(ms))
        pts = sorted(pts_map.items())
        self._curve_sizes = [g for g, _ in pts]
        self._curve_ms = [ms for _, ms in pts]
        if self._curve_sizes:
            self._curve_sizes_t = torch.tensor(self._curve_sizes, dtype=torch.int64)
            self._curve_ms_t = torch.tensor(self._curve_ms, dtype=torch.float64)
        else:
            self._curve_sizes_t = None
            self._curve_ms_t = None

    def update_runtime(
        self,
        *,
        num_seqs: int,
        graph_size: int,
        forward_ms: float,
        sampler_ms: float,
        dp_max_graph_tokens: int = 0,
    ) -> None:
        if not self._curve_sizes or graph_size <= 0 or num_seqs <= 0:
            return
        idx = bisect.bisect_left(self._curve_sizes, graph_size)
        if idx >= len(self._curve_sizes):
            idx = len(self._curve_sizes) - 1
        baseline_ms = self._curve_ms[idx]
        # Skip tiny-bucket jitter (dividing 0.2ms jitter by graph_size=6 creates
        # bogus 0.033ms/tok slopes), extreme EPLB/GC pause outliers, and
        # non-busiest DP ranks whose forward_ms includes MegaMoE barrier wait
        # for a strictly larger peer bucket.
        is_dp_straggler_waiting = (
            dp_max_graph_tokens > 0 and graph_size < dp_max_graph_tokens
        )
        if (
            not is_dp_straggler_waiting
            and graph_size >= 64
            and forward_ms <= 2.5 * baseline_ms + 15.0
        ):
            residual_ms = forward_ms - baseline_ms
            self._forward_time_slope.update(
                graph_size, residual_ms / float(graph_size)
            )
            if self.use_const_residual:
                ctx_ms = max(0.0, residual_ms)
                c_est = self._context_offset_by_num_seqs.get(num_seqs)
                if c_est is None:
                    c_est = self._new_sampler_estimator(quantile=0.20)
                    self._context_offset_by_num_seqs[num_seqs] = c_est
                c_est.update(ctx_ms)
                self._context_offset_fallback.update(ctx_ms)
        if 0.0 <= sampler_ms <= 15.0:
            est = self._sampler_time_by_num_seqs.get(num_seqs)
            if est is None:
                est = self._new_sampler_estimator(quantile=0.15)
                self._sampler_time_by_num_seqs[num_seqs] = est
            est.update(sampler_ms)
            self._sampler_time_fallback.update(sampler_ms)
        self.runtime_updates += 1

    def current_slope_ms(self) -> float:
        return max(0.0, self._forward_time_slope.get())

    def current_context_offset_ms(self, num_seqs: int) -> float:
        est = self._context_offset_by_num_seqs.get(num_seqs)
        val = est.get() if est is not None else None
        if val is None:
            val = self._context_offset_fallback.get()
        return 0.0 if val is None else max(0.0, val)

    def current_sampler_ms(self, num_seqs: int) -> float:
        est = self._sampler_time_by_num_seqs.get(num_seqs)
        val = est.get() if est is not None else None
        if val is None:
            val = self._sampler_time_fallback.get()
        return 0.0 if val is None else val

    def select_budget(
        self,
        *,
        lagged_survival: torch.Tensor,
        max_verify_len: Optional[int] = None,
        survival_eps: float = 1e-6,
        bucket_slots: Optional[Dict[int, int]] = None,
    ) -> Optional[OnlineMtpDecision]:
        """Select optimal verify budget from N-2 lagged survival probabilities
        ``[num_seqs, gamma]`` (CPU float tensor, fresh rows filled with 1.0)."""
        if not self._curve_sizes:
            return None
        num_seqs = int(lagged_survival.shape[0])
        if num_seqs <= 0:
            return None
        cols = self.gamma if max_verify_len is None else min(self.gamma, int(max_verify_len))
        max_possible = num_seqs * (cols + 1)
        max_bucket = self._curve_sizes[-1]
        if num_seqs > max_bucket:
            return None

        # Flatten, filter, sort descending, and evaluate all candidate total_q
        # values in vectorized PyTorch (avoids Python .tolist() + O(bs*gamma) loop).
        flat = lagged_survival[:, :cols].reshape(-1).to(torch.float64)
        if survival_eps > 0.0:
            flat = torch.where(flat >= survival_eps, flat, torch.zeros_like(flat))
        sorted_probs = torch.sort(flat, descending=True).values
        max_extra = min(int(sorted_probs.numel()), max_bucket - num_seqs)
        if max_extra > 0:
            prefix = torch.cumsum(sorted_probs[:max_extra], dim=0)
            expected = torch.empty(max_extra + 1, dtype=torch.float64)
            expected[0] = float(num_seqs)
            expected[1:] = float(num_seqs) + prefix
        else:
            expected = torch.tensor([float(num_seqs)], dtype=torch.float64)

        total_qs = torch.arange(num_seqs, num_seqs + max_extra + 1, dtype=torch.int64)
        sizes_t = self._curve_sizes_t
        times_t = self._curve_ms_t
        assert sizes_t is not None and times_t is not None
        bucket_idx = torch.bucketize(total_qs, sizes_t, right=False)
        n_buckets = len(self._curve_sizes)
        valid_mask = bucket_idx < n_buckets

        min_total_q = num_seqs
        if self.min_verify_ratio > 0.0:
            min_total_q = max(
                num_seqs,
                min(max_possible, int(round(max_possible * self.min_verify_ratio))),
            )
            valid_mask = valid_mask & (total_qs >= min_total_q)

        if bucket_slots:
            # Constrain to captured buckets whose request slot count >= num_seqs.
            slot_floor_bucket = None
            for g in self._curve_sizes:
                if bucket_slots.get(g, g) >= num_seqs:
                    slot_floor_bucket = g
                    break
            if slot_floor_bucket is None:
                return None
            valid_mask = valid_mask & (
                sizes_t[bucket_idx.clamp(max=n_buckets - 1)] >= slot_floor_bucket
            )

        sampler_ms = self.current_sampler_ms(num_seqs)
        clamped_idx = bucket_idx.clamp(max=n_buckets - 1)
        if self.use_const_residual:
            ctx_ms = self.current_context_offset_ms(num_seqs)
            t_ms = times_t[clamped_idx] + ctx_ms + sampler_ms
            slope_ms = 0.0
        else:
            slope_ms = self.current_slope_ms()
            ctx_ms = 0.0
            g_sizes = sizes_t[clamped_idx].to(torch.float64)
            t_ms = times_t[clamped_idx] + slope_ms * g_sizes + sampler_ms
        valid_mask = valid_mask & (t_ms > 0.0)

        if bool(torch.any(valid_mask)):
            tput = torch.where(
                valid_mask,
                expected / t_ms.clamp(min=1e-12),
                torch.full_like(expected, -1.0),
            )
            best_i = int(torch.argmax(tput))
            best_bucket = int(sizes_t[int(clamped_idx[best_i])])
            best_time_ms = float(t_ms[best_i])
            best_throughput = float(tput[best_i])
        else:
            fallback_idx = min(bisect.bisect_left(self._curve_sizes, num_seqs), n_buckets - 1)
            if bucket_slots:
                while (
                    fallback_idx < n_buckets - 1
                    and bucket_slots.get(self._curve_sizes[fallback_idx], self._curve_sizes[fallback_idx])
                    < num_seqs
                ):
                    fallback_idx += 1
            best_bucket = self._curve_sizes[fallback_idx]
            best_time_ms = (
                self._curve_ms[fallback_idx]
                + (ctx_ms if self.use_const_residual else slope_ms * best_bucket)
                + sampler_ms
            )
            best_throughput = 0.0

        # Fill the entire chosen CUDA graph bucket (already paid for in time_ms,
        # capped at bs * (gamma + 1) so no request exceeds its drafted block).
        filled_total_q = min(best_bucket, max_possible)
        budget = max(0, filled_total_q - num_seqs)
        return OnlineMtpDecision(
            budget=budget,
            graph_num_tokens=best_bucket,
            predicted_step_ms=best_time_ms,
            predicted_throughput_tok_per_ms=max(0.0, best_throughput),
        )


class _PendingStepTiming(msgspec.Struct):
    num_seqs: int
    graph_size: int
    draft_start: object
    draft_end: object
    verify_start: object
    verify_end: object
    accept_start: object
    accept_end: object
    dp_max_graph_tokens: int = 0


class OnlineRuntimeProbe:
    """Zero-sync CUDA event ring feeding completed step timings into
    ``OnlineMtpVarlenPlanner.update_runtime()``.

    Adapted from DeepInfer Worker CUDA-event timing (worker.py@a679bb8).
    Never calls synchronize(); polls ``accept_end.query()`` non-blockingly.
    """

    def __init__(self, planner: OnlineMtpVarlenPlanner, *, max_pending: int = 8) -> None:
        self._planner = planner
        self._max_pending = max(2, int(max_pending))
        self._pending: Deque[_PendingStepTiming] = deque()
        self._pool: List[object] = []

    def _acquire_event(self) -> torch.cuda.Event:
        if self._pool:
            return self._pool.pop()  # type: ignore[return-value]
        return torch.cuda.Event(enable_timing=True)

    def _release_slot(self, slot: _PendingStepTiming) -> None:
        seen: set[int] = set()
        for evt in (
            slot.draft_start,
            slot.draft_end,
            slot.verify_start,
            slot.verify_end,
            slot.accept_start,
            slot.accept_end,
        ):
            if evt is not None and id(evt) not in seen and len(self._pool) < self._max_pending * 8:
                seen.add(id(evt))
                self._pool.append(evt)

    def drain_completed(self) -> int:
        drained = 0
        while self._pending:
            head = self._pending[0]
            if not head.accept_end.query():  # type: ignore[attr-defined]
                break
            self._pending.popleft()
            try:
                draft_ms = float(head.draft_start.elapsed_time(head.draft_end))  # type: ignore[attr-defined]
                verify_ms = float(head.verify_start.elapsed_time(head.verify_end))  # type: ignore[attr-defined]
                accept_ms = float(head.accept_start.elapsed_time(head.accept_end))  # type: ignore[attr-defined]
                if verify_ms > 0.0 and draft_ms >= 0.0 and accept_ms >= 0.0:
                    self._planner.update_runtime(
                        num_seqs=head.num_seqs,
                        graph_size=head.graph_size,
                        forward_ms=verify_ms,
                        sampler_ms=draft_ms + accept_ms,
                        dp_max_graph_tokens=head.dp_max_graph_tokens,
                    )
                    drained += 1
            except RuntimeError:
                pass
            finally:
                self._release_slot(head)
        return drained

    def record_step(
        self,
        *,
        num_seqs: int,
        graph_size: int,
        draft_start: torch.cuda.Event,
        draft_end: torch.cuda.Event,
        verify_start: torch.cuda.Event,
        verify_end: torch.cuda.Event,
        accept_start: torch.cuda.Event,
        accept_end: torch.cuda.Event,
        dp_max_graph_tokens: int = 0,
    ) -> None:
        if len(self._pending) >= self._max_pending:
            self._release_slot(self._pending.popleft())
        self._pending.append(
            _PendingStepTiming(
                num_seqs=int(num_seqs),
                graph_size=int(graph_size),
                draft_start=draft_start,
                draft_end=draft_end,
                verify_start=verify_start,
                verify_end=verify_end,
                accept_start=accept_start,
                accept_end=accept_end,
                dp_max_graph_tokens=int(dp_max_graph_tokens or 0),
            )
        )

    def make_event(self) -> torch.cuda.Event:
        return self._acquire_event()
