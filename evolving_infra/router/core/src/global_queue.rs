// SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
// SPDX-License-Identifier: Apache-2.0

//! The global queue of the placement cost function (`--global-queue`).
//!
//! The router holds prefill requests in one queue and keeps the waiting
//! queue of each prefill engine short. A prefill worker has room while its
//! queued work in the prefill work book (the work beyond the running pass,
//! [`queued_tokens`]) is below its depth, or while its progress view is
//! stale (fail-open). Each decision step walks the held requests in HRRN
//! order (highest (wait + service) / service first; starved requests
//! first) and releases the first request whose cheapest worker has room,
//! to that worker. The requests ahead of a request in the walk count as a
//! virtual backlog of the worker they go to.
//!
//! This module holds the configuration and the pure walk ([`walk`]);
//! [`crate::prefill_work::PrefillWorkBook::queue_step`] runs it under the
//! work-book lock and [`crate::scheduler::cost_function`] owns the queue.

use std::time::Duration;

use crate::scheduler::placement_cost::{
    break_cost_tie, select_min_cost, CostInput, PlacementCostParams, TieBreak, TieOutcome,
};

/// The longest hold of a request in the global queue: only a safety net (for
/// example a work book that does not move). It is far above the longest
/// hold in replays (about 60 s for requests of 64k or more uncached
/// tokens), so it does not change the order.
pub const DEFAULT_HRRN_MAX_WAIT_MS: u64 = 300_000;

/// Default aging time constant (ms) for `SptfAging` and `TieredSptf`
/// (`--global-queue-aging-tau-ms`): linear aging `(1 + waited / tau) / S`
/// gives strict SPTF on fresh arrivals (`1 / S`) while linearly boosting
/// waited requests so equilibrium wait scales as `max(0, tau * (K* * S - 1))`
/// — zero closed-loop barrier lock-in, massive `p50` reduction, and tightly
/// bounded `p99`.
pub const DEFAULT_AGING_TAU_MS: u64 = 2_000;

/// Tier service-time upper bounds (seconds) for [`GlobalQueuePolicy::TieredSptf`]:
/// Tier 0 <= 20 ms (ultra-fast), Tier 1 <= 60 ms (fast/median),
/// Tier 2 <= 200 ms (medium), Tier 3 > 200 ms (heavy).
pub const TIERED_SPTF_THRESHOLDS_S: [f64; 3] = [0.020, 0.060, 0.200];
/// Representative tier service-time weights (seconds) used by `TieredSptf`
/// (`(1 + waited / tau) / tier_scale`), capping outlier tail amplification
/// for extreme heavy prompts.
pub const TIERED_SPTF_SCALES_S: [f64; 4] = [0.014, 0.038, 0.110, 0.350];

/// Dispatch ordering policy of the global waiting queue (`--global-queue-policy`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GlobalQueuePolicy {
    /// Legacy Highest Response Ratio Next: `(waited + S) / S` (larger first).
    #[default]
    Hrrn,
    /// Shortest-Predicted-Prefill-Time-First with smooth exponential aging:
    /// ranks by `waited / aging_tau_s - ln(S)` (larger first), where `S` is
    /// `prefill_time_s(q, c)` when active.
    SptfAging,
    /// 4-tier service-time separated queues (`<=20ms`, `<=60ms`, `<=200ms`,
    /// `>200ms`) with aging promotion (1 tier per `aging_tau_s`) and SPTF
    /// tie-breaking inside each effective tier.
    TieredSptf,
}

impl GlobalQueuePolicy {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Hrrn => "hrrn",
            Self::SptfAging => "sptf-aging",
            Self::TieredSptf => "tiered-sptf",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "hrrn" => Some(Self::Hrrn),
            "sptf-aging" | "sptf_aging" | "sptf" => Some(Self::SptfAging),
            "tiered-sptf" | "tiered_sptf" | "tiered" => Some(Self::TieredSptf),
            _ => None,
        }
    }
}

/// Upper cap on the quadratic aging multiplier in the SPTF lane: allows normal
/// and heavy prompts up to 64x slower than warm hits to age smoothly to the
/// front in <= ~20s while preventing a massive 300x cold-start burst from
/// hijacking 100% of the SPTF lane (300x outliers drain smoothly through the
/// guaranteed compute-time FIFO share instead!).
pub const MAX_SPTF_AGE_BOOST: f64 = 64.0;

/// Guaranteed compute-time share reserved for oldest-first (FIFO) releases once
/// `oldest_wait >= aging_tau_s * FIFO_TRIGGER_TAU_MULT` (moderate wait tier
/// `18s..60s`) so occasional heavy cold prompts drain continuously while
/// leaving 75% of P-GPU compute for fast `q+c` SPTF.
pub const DEFAULT_FIFO_COMPUTE_SHARE: f64 = 0.25;

/// Boosted wait-driven FIFO compute-time share when any held entry approaches
/// `max_wait` (`>= 270s` or `>= 0.90 * max_wait_s`) under low/warm backlog
/// (`< 40M` tokens): strictly capped at `35%` (leaving `>= 65%` for SPTF) so
/// stale warm prompts after a cold wave flush rapidly without trapping
/// closed-loop CC in a FIFO hysteresis spiral.
pub const STARVED_FIFO_COMPUTE_SHARE: f64 = 0.35;

/// Multiple of `aging_tau_s` after which the wait-based compute-time FIFO
/// fair-share lane engages (`9.0 * 2.0s = 18.0s` at default `tau`). Below this
/// wait threshold (and below [`COLD_WAVE_UNCACHED_TOKENS`]), 100% of slots run
/// pure linear-aged SPTF with zero interference on steady-state CC workloads
/// (where `p99 <= ~11s`).
pub const FIFO_TRIGGER_TAU_MULT: f64 = 9.0;

/// Minimum wait (seconds) before a massive queued uncached-token cold wave
/// triggers backlog-driven FIFO draining (keeps instant fresh arrivals snappy).
pub const COLD_WAVE_MIN_WAIT_S: f64 = 2.0;

/// Individual uncached-token size threshold (`128K` tokens) identifying a cold
/// prompt in the tail of a cold wave: once `oldest_wait >= 200s` AND the oldest
/// queued entry itself has `>= 128K` uncached tokens, keep `90%` FIFO active
/// until the very last cold prompt finishes — then immediately drop back to
/// `<= 35%` as soon as the queue head becomes a normal warm CC prompt!
pub const COLD_WAVE_OLDEST_UNCACHED_TOKENS: u64 = 128_000;

/// Queued uncached-token threshold triggering high-share (`95%`) cold-wave
/// draining (`250M` tokens; steady-state CC stays `< 60M` -> `0%` overhead).
pub const COLD_WAVE_UNCACHED_TOKENS: u128 = 250_000_000;

/// Medium cold-wave threshold (`100M` tokens) once `oldest_wait >= 120s`:
/// keeps draining a cold wave smoothly at `92%` through the `250M -> 100M`
/// transition without ever tripping on steady-state CC (`< 65M`) or brief bursts.
pub const MEDIUM_COLD_WAVE_UNCACHED_TOKENS: u128 = 100_000_000;

/// Minimum wall-clock GPU occupancy floor (seconds) credited per non-FIFO
/// dispatch (`40 ms`) during active cold-wave draining (`share >= 0.50`):
/// accounts for real L2 H2D restore + dispatch/chunk overhead on warm hits so
/// small predicted `service_s` (~15-24ms) never under-credits real GPU time.
pub const MIN_NON_FIFO_CREDIT_S: f64 = 0.040;

/// Bounds (seconds) on the compute-time deficit accumulator `fifo_credit_s`:
/// a tight `-15s` floor (~1-2 heavy prompts) prevents idle GPUs at `t=0` from
/// accumulating stale debt that delays cold-wave draining.
pub const FIFO_CREDIT_MIN_S: f64 = -15.0;
pub const FIFO_CREDIT_MAX_S: f64 = 15.0;

/// Progressive compute-time FIFO fair-share fraction (`0.0..=0.95`) for
/// Router v2 SPTF / explicit-quota policies (ALWAYS paired with
/// `allow_starved_room_bypass == false`, i.e., NEVER bypasses `room()`):
///
/// * **Steady-state CC** (`oldest_wait_s < 9 * aging_tau_s` AND
///   `held_uncached_tokens < 250M`): `0.0` (`100%` pure linear-aged SPTF).
/// * **Cold-wave ramp** (once `oldest_wait_s >= 2.0s`):
///   - `held_uncached >= 250M`: `0.95`
///   - `held_uncached >= 100M` and `oldest_wait >= 120s`: `0.92`
///   - `oldest_uncached >= 128K` and `oldest_wait >= 200s`: `0.90` (finishes
///     the very last cold prompts, then releases immediately once the queue
///     head is a normal warm CC request!)
/// * **Wait-driven tail protection** (when NO cold wave remains): strictly
///   capped `<= 0.35` (`0.20` at `18..60s`, `0.25` at `60..270s`, `0.35` at
///   `>= 270s`) so stale warm prompts waiting after a cold wave flush rapidly
///   under `>= 65%` SPTF without ever trapping closed-loop CC in FIFO!
pub fn fifo_compute_share(
    oldest_wait_s: f64,
    held_uncached_tokens: u128,
    oldest_uncached_tokens: u64,
    aging_tau_s: f64,
    max_wait_s: f64,
) -> f64 {
    let trigger_s = (aging_tau_s * FIFO_TRIGGER_TAU_MULT).max(1e-3);
    let emergency_s = (max_wait_s * 0.90).min(270.0).max(trigger_s + 1.0);
    let backlog_share = if oldest_wait_s >= COLD_WAVE_MIN_WAIT_S {
        if held_uncached_tokens >= COLD_WAVE_UNCACHED_TOKENS {
            0.95
        } else if held_uncached_tokens >= MEDIUM_COLD_WAVE_UNCACHED_TOKENS
            && oldest_wait_s >= 120.0
        {
            0.92
        } else if oldest_uncached_tokens >= COLD_WAVE_OLDEST_UNCACHED_TOKENS
            && oldest_wait_s >= 200.0
        {
            0.90
        } else {
            0.0
        }
    } else {
        0.0
    };
    let wait_share = if oldest_wait_s >= emergency_s {
        STARVED_FIFO_COMPUTE_SHARE
    } else if oldest_wait_s >= 60.0 {
        DEFAULT_FIFO_COMPUTE_SHARE
    } else if oldest_wait_s >= trigger_s {
        0.20
    } else {
        0.0
    };
    wait_share.max(backlog_share)
}

/// Walk policy & work-stealing options passed to [`walk_with_options`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlobalQueueWalkOptions {
    pub policy: GlobalQueuePolicy,
    /// Aging time constant in seconds for `SptfAging` and `TieredSptf`.
    pub aging_tau_s: f64,
    /// Exponent `p` on `(waited / tau)^p` (`1.0` = linear aging; `> 1.0` =
    /// superlinear bounded-tail aging).
    pub aging_power: f64,
    /// Optional piecewise quadratic tail-rescue knee in seconds: for
    /// `waited <= knee`, aging follows pure `(1 + (waited / tau)^p)`; for
    /// `waited > knee`, adds `((waited - knee) / 2.0)^2`, preserving maximum
    /// `TTFT p50` gains on fast/median requests while hard-bounding steady-state
    /// `TTFT p99` and smoothly draining cold-start waves without `95%` FIFO!
    pub aging_knee_s: Option<f64>,
    /// Optional lower floor (seconds) on effective service time `S_eff` in
    /// `SptfAging`.
    pub service_floor_s: Option<f64>,
    /// Optional upper cap (seconds) on effective service time `S_eff` in
    /// `SptfAging` (bounds `S_max / S_min` ratio).
    pub service_cap_s: Option<f64>,
    /// Optional explicit override for the compute-time cold-wave FIFO
    /// fair-share lane. `None` (auto) disables the `95%` FIFO hammer whenever
    /// bounded-tail aging (`aging_knee_s`, `aging_power > 1.0`, or
    /// `service_cap_s`) is active, and keeps it on for legacy unbounded linear
    /// `SptfAging` / `TieredSptf`.
    pub cold_wave_fifo: Option<bool>,
    /// Work-stealing across all P ranks: if Pass 1 finds no held request whose
    /// preferred rank has room while at least one P rank DOES have room,
    /// release the highest-priority eligible held request to the lowest-cost P
    /// rank among those with room (respecting `copy_price` when dual-copy).
    pub work_stealing: bool,
    /// When `true` (set by the compute-time deficit scheduler when
    /// `oldest_wait >= aging_tau_s` and FIFO credit is available), prioritize
    /// strictly oldest-first for this pick so heavy prompts drain smoothly.
    pub fifo_turn: bool,
}

impl GlobalQueueWalkOptions {
    /// True when any bounded-tail aging upgrade is active (`aging_knee_s`,
    /// superlinear `aging_power > 1.0`, or `service_cap_s`).
    #[inline]
    pub fn has_bounded_tail_aging(self) -> bool {
        self.aging_knee_s.is_some()
            || self.aging_power > 1.0 + 1e-9
            || self.service_cap_s.is_some()
    }

    /// Whether the compute-time cold-wave / wait FIFO fair-share lane is active.
    #[inline]
    pub fn use_cold_wave_fifo(self) -> bool {
        self.cold_wave_fifo
            .unwrap_or(!self.has_bounded_tail_aging())
    }
}

impl Default for GlobalQueueWalkOptions {
    fn default() -> Self {
        Self {
            policy: GlobalQueuePolicy::Hrrn,
            aging_tau_s: DEFAULT_AGING_TAU_MS as f64 / 1000.0,
            aging_power: 1.0,
            aging_knee_s: None,
            service_floor_s: None,
            service_cap_s: None,
            cold_wave_fifo: None,
            work_stealing: false,
            fifo_turn: false,
        }
    }
}

/// Returns `true` ONLY for legacy HRRN without explicit in-flight quotas,
/// where `waited >= max_wait` is allowed to bypass `room()` as a last-resort
/// escape. Under explicit in-flight quotas or SPTF policies (`SptfAging`,
/// `TieredSptf`), starvation NEVER bypasses `room()` — work-conserving
/// `active_requests == 0` guarantees deadlock-free progress without dumping
/// hundreds of prompts onto saturated ranks simultaneously.
pub fn allow_starved_room_bypass(rows: &[QueueRow], options: GlobalQueueWalkOptions) -> bool {
    options.policy == GlobalQueuePolicy::Hrrn
        && rows
            .iter()
            .all(|r| r.max_inflight_tokens.is_none() && r.max_inflight_prefill_s.is_none())
}

/// One engine pass: the chunked-prefill size of the GB300 GLM-5.2 deployments
/// (`--chunked-prefill-size` = `--max-prefill-tokens` = 8192). It is the
/// look-ahead pass of the `auto` depth and the running pass that the queued
/// work leaves out ([`queued_tokens`]). The router has the engine chunk only
/// from the `prefill_routing` snapshot of `--prefill-wait forecast`,
/// which the queue does not support.
pub const CHUNK_TOKENS: u64 = 8192;

/// The dispatch delay of the depth (ms): the time from a release to the
/// request in the waiting queue of the prefill engine (the HTTP request,
/// bootstrap and engine tokenization), before the first measurement of the
/// reaction time. Replays measured a p90 of about 0.6 s for it.
pub const AUTO_DISPATCH_DELAY_MS: u64 = 500;

/// A progress view is stale after this many poll intervals ...
const STALE_AFTER_POLLS: u64 = 10;
/// ... and never before this time.
const STALE_AFTER_MIN: Duration = Duration::from_secs(1);

/// `--global-queue-room`: how the queue decides that a P has
/// room.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GlobalQueueRoom {
    /// Queued tokens in the work book below the depth.
    #[default]
    Tokens,
    /// Also when the forecast drain time of the P (the forecast wait of a
    /// cold one-chunk probe, with either `--prefill-wait`) is at most the
    /// lead = depth / R; the walk then also prices the P's wait as
    /// R x drain. A P without a usable forecast keeps the token rule.
    Forecast,
}

impl GlobalQueueRoom {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Tokens => "tokens",
            Self::Forecast => "forecast",
        }
    }
}

/// The queued work of a P: the work beyond its running pass. `unlaunched`:
/// the uncached tokens routed to the P whose first prefill chunk is not in a
/// progress snapshot yet (transit, bootstrap queue, engine waiting queue).
/// `launched`: the remaining work of its launched requests (the engine
/// reports it after each chunk). One pass of `pass_tokens` of the launched
/// work is the running pass; the rest is the look-ahead batch and the rest
/// of a chunked request, which the requests released now wait for.
pub fn queued_tokens(unlaunched: u128, launched: u128, pass_tokens: u64) -> u128 {
    unlaunched.saturating_add(launched.saturating_sub(u128::from(pass_tokens)))
}

/// The two largest values of `hits` (0 when missing): h1 >= h2.
pub fn top_two(hits: &[u64]) -> (u64, u64) {
    let (mut first, mut second) = (0u64, 0u64);
    for &hit in hits {
        if hit > first {
            second = first;
            first = hit;
        } else if hit > second {
            second = hit;
        }
    }
    (first, second)
}

/// `--global-queue`: true when the request is bound to its cache owner: the
/// largest local hit over the pool exceeds the second largest by at least
/// `chunk` tokens (one engine pass), h1 - h2 >= C. Moving such a request
/// costs at least one full pass of recomputation, or a pull at the copy
/// price, so the router never holds it; cost-function decides it at arrival. A cold
/// request (no hit) or one whose prefix is on two P within one chunk is free.
/// One P (or none): bound only when its hit is at least `chunk`.
pub fn bound_to_owner(local_hits: &[u64], chunk: u64) -> bool {
    let (first, second) = top_two(local_hits);
    first - second >= chunk
}

/// The age after which a P's progress view is stale (fail-open):
/// max(1 s, 10 x the poll interval).
pub fn stale_after(load_poll_ms: u64) -> Duration {
    Duration::from_millis(load_poll_ms.saturating_mul(STALE_AFTER_POLLS)).max(STALE_AFTER_MIN)
}

/// Why a request left the queue for a P.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueueRelease {
    /// Its cost argmin P had room (fresh view, queued below the depth or quota).
    Room,
    /// Its cost argmin P had no fresh progress view (fail-open).
    StaleView,
    /// It was held for the max wait and its P had no room.
    Starved,
    /// `--global-queue-room forecast`: the P's forecast drain time was at
    /// most the lead.
    Forecast,
    /// `--global-queue-work-stealing`: its preferred P was full, so an
    /// under-quota peer P stole the highest-priority held request.
    WorkSteal,
}

impl QueueRelease {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Room => "room",
            Self::StaleView => "stale_view",
            Self::Starved => "starved",
            Self::Forecast => "forecast",
            Self::WorkSteal => "work_steal",
        }
    }
}

/// One P of a decision step, in pool order.
#[derive(Debug, Clone, PartialEq)]
pub struct QueueRow {
    /// The cost-function backlog of P from the work book (as a cost-function decision uses it).
    pub backlog: u128,
    /// The queued work of P ([`queued_tokens`]).
    pub queued: u128,
    pub depth: u64,
    /// A progress snapshot of P was applied and is not stale.
    pub fresh: bool,
    /// `room = forecast`: the P's predicted drain time (s) from a usable
    /// forecast; None for the token rule alone (room `tokens`, or a P without
    /// a usable forecast: fail-open to the token rule).
    pub drain_s: Option<f64>,
    /// `room = forecast`: the lead (s); a P with a forecast has room while
    /// its drain is at most the lead.
    pub lead_s: f64,
    /// Predicted total in-flight prefill seconds on this P (from
    /// `pending_prefill_us`, or `backlog / R` when `max_inflight_prefill_s`
    /// is configured without `PrefillTimeModel`).
    pub backlog_s: Option<f64>,
    /// Active requests currently reserved/dispatched on this P. Used to
    /// guarantee work-conservation (`active_requests == 0` always has room).
    pub active_requests: u64,
    /// Explicit per-rank in-flight uncached token quota (`--global-queue-max-inflight-tokens`).
    pub max_inflight_tokens: Option<u64>,
    /// Explicit per-rank in-flight prefill time quota in seconds
    /// (`--global-queue-max-inflight-prefill-ms`).
    pub max_inflight_prefill_s: Option<f64>,
}

impl QueueRow {
    /// Why P can take a request now; None without room.
    pub fn room(&self) -> Option<QueueRelease> {
        if self.max_inflight_tokens.is_some() || self.max_inflight_prefill_s.is_some() {
            // Explicit per-rank in-flight quota mode with strict work-conservation:
            // an idle rank (0 active requests) ALWAYS accepts a request immediately.
            if self.active_requests == 0 {
                return Some(QueueRelease::Room);
            }
            let tokens_ok = self
                .max_inflight_tokens
                .is_none_or(|cap| self.backlog < u128::from(cap));
            let time_ok = self
                .max_inflight_prefill_s
                .is_none_or(|cap_s| self.backlog_s.unwrap_or(0.0) < cap_s);
            return if tokens_ok && time_ok {
                Some(QueueRelease::Room)
            } else {
                None
            };
        }
        // The forecast may release earlier than the work book, never later: a
        // drain within the lead gives room; otherwise the token rule (the
        // work-conserving floor) still decides.
        if self.drain_s.is_some_and(|d| d <= self.lead_s) {
            return Some(QueueRelease::Forecast);
        }
        if !self.fresh {
            Some(QueueRelease::StaleView)
        } else if self.queued < u128::from(self.depth) {
            Some(QueueRelease::Room)
        } else {
            None
        }
    }
}

/// The cost-function terms of one held request on one P (clamped as a cost-function
/// decision clamps them; see [`terms_of`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct QueueTerms {
    pub local_hit: u64,
    /// u(P): tokens P computes after the hinted pull.
    pub uncached: u64,
    pub pulled: u64,
    /// Earlier pulls still queued on the pull's source servicer (tokens).
    pub pull_queued: u64,
    /// Total cached prefix tokens `c = local_hit + pulled` reused on this P.
    pub cached: u64,
    /// Observed hot GPU L1 hit tokens on this P (`None` = unknown/legacy).
    pub gpu_hit: Option<u64>,
}

/// The terms of a candidate with `local_hit` and `expected_hit` (own hit,
/// plus the pull when a hint is sent) for a request of `input_tokens`.
pub fn terms_of(local_hit: u64, expected_hit: u64, input_tokens: u64) -> QueueTerms {
    let local_hit = local_hit.min(input_tokens);
    let expected_hit = expected_hit.min(input_tokens);
    QueueTerms {
        local_hit,
        uncached: input_tokens - expected_hit,
        pulled: expected_hit.saturating_sub(local_hit),
        pull_queued: 0,
        cached: expected_hit,
        gpu_hit: None,
    }
}

/// One held request of a decision step, in queue (arrival) order.
#[derive(Debug, Clone)]
pub struct QueueHeldInput<'a> {
    /// One entry per row.
    pub terms: &'a [QueueTerms],
    /// Seconds in the queue.
    pub waited_s: f64,
    /// Held for at least the max wait.
    pub starved: bool,
}

/// The request that a step releases.
#[derive(Debug, Clone, PartialEq)]
pub struct QueuePick {
    /// Index of the request in the held list.
    pub index: usize,
    /// Row of its P: the cost argmin with the virtual backlog.
    pub worker: usize,
    pub release: QueueRelease,
    /// Held for at least the max wait (it went first).
    pub starved: bool,
    /// Its position in the walk order.
    pub rank: usize,
    pub key: f64,
    pub service_s: f64,
    /// Row of its plain choice (no virtual backlog).
    pub plain_worker: usize,
    /// The virtual backlog per row at this request.
    pub virtual_tokens: Vec<u128>,
    /// The virtual prefill-seconds backlog per row at this request (used when
    /// `PrefillTimeModel::is_active()`).
    pub virtual_prefill_s: Vec<f64>,
    /// True when this pick came from work-stealing Pass 2 (cost argmin over
    /// room-available ranks only).
    pub work_steal: bool,
    /// `--global-queue`: the tie-break of its cost-function choice (None
    /// without it).
    pub tie: Option<TieOutcome>,
}

/// The result of one walk.
#[derive(Debug, Clone, PartialEq)]
pub struct QueueWalk {
    /// The plain choice (row) of every held request.
    pub plain: Vec<usize>,
    /// The service seconds of every held request on its plain choice.
    pub service_s: Vec<f64>,
    /// The released request; None holds every request.
    pub pick: Option<QueuePick>,
}

/// The release key of a request under legacy HRRN: `(waited + S) / S` with `S`
/// at least `floor_s` (larger first).
pub fn key(waited_s: f64, service_s: f64, floor_s: f64) -> f64 {
    let s = service_s.max(floor_s);
    (waited_s.max(0.0) + s) / s
}

/// Base service-time tier (`0..=3`, fastest first) for [`GlobalQueuePolicy::TieredSptf`].
pub fn service_tier(service_s: f64) -> usize {
    for (idx, &limit) in TIERED_SPTF_THRESHOLDS_S.iter().enumerate() {
        if service_s <= limit {
            return idx;
        }
    }
    TIERED_SPTF_THRESHOLDS_S.len()
}

/// Priority score (larger goes first) for `policy` with legacy default aging
/// options (`aging_power = 1.0`, no knee, no service cap).
pub fn policy_key(
    policy: GlobalQueuePolicy,
    waited_s: f64,
    service_s: f64,
    floor_s: f64,
    aging_tau_s: f64,
) -> f64 {
    policy_key_with_options(
        GlobalQueueWalkOptions {
            policy,
            aging_tau_s,
            ..Default::default()
        },
        waited_s,
        service_s,
        floor_s,
    )
}

/// Priority score (larger goes first) parameterized by full
/// [`GlobalQueueWalkOptions`]:
///
/// * `Hrrn`: legacy `(waited + S) / S`.
/// * `SptfAging`: `(1 + (w / tau)^p + rescue(w)) / S_eff`, where
///   `S_eff = S.clamp(service_floor, service_cap)`.
/// * `TieredSptf`: 4-tier service-time separation (`<=20ms`, `<=60ms`,
///   `<=200ms`, `>200ms`) keyed on true `prefill_time_s(q, c)` with
///   `(1 + (w / tau)^p + rescue(w)) / tier_scale + 1e-4 / S`.
///
/// When `options.aging_knee_s = Some(k)` is configured, `rescue(w) = ((w - k) / 2)^2`
/// for `w > k` (0 for `w <= k`), preserving pure fast-path `TTFT p50` gains
/// while mathematically bounding steady-state `TTFT p99` and smoothly draining
/// `1.42B`-token cold waves without a `95%` FIFO choke.
#[inline]
pub fn policy_key_with_options(
    options: GlobalQueueWalkOptions,
    waited_s: f64,
    service_s: f64,
    floor_s: f64,
) -> f64 {
    let w = waited_s.max(0.0);
    let s_raw = service_s.max(floor_s);
    match options.policy {
        GlobalQueuePolicy::Hrrn => (w + s_raw) / s_raw,
        GlobalQueuePolicy::SptfAging | GlobalQueuePolicy::TieredSptf => {
            let tau = options.aging_tau_s.max(1e-3);
            let age = w / tau;
            let age_term = if (options.aging_power - 1.0).abs() <= 1e-9 {
                age
            } else {
                age.powf(options.aging_power.max(1e-3)).min(1e30)
            };
            let rescue = match options.aging_knee_s {
                Some(knee) if w > knee => {
                    let over = (w - knee) * 0.5;
                    (over * over).min(1e30)
                }
                _ => 0.0,
            };
            let raw_boost = 1.0 + age_term + rescue;
            let boost = if options.has_bounded_tail_aging() {
                raw_boost.min(1e30)
            } else {
                raw_boost.min(MAX_SPTF_AGE_BOOST)
            };
            match options.policy {
                GlobalQueuePolicy::SptfAging => {
                    let min_s = options.service_floor_s.map_or(floor_s, |f| f.max(floor_s));
                    let s_eff = match options.service_cap_s {
                        Some(cap) => service_s.clamp(min_s, cap.max(min_s)),
                        None => service_s.max(min_s),
                    };
                    boost / s_eff
                }
                GlobalQueuePolicy::TieredSptf => {
                    let tier = service_tier(s_raw);
                    let scale = TIERED_SPTF_SCALES_S[tier];
                    boost / scale + 1e-4 / s_raw
                }
                GlobalQueuePolicy::Hrrn => unreachable!(),
            }
        }
    }
}

/// Economic gate for Pass-2 work-stealing:
/// * When `--l2-single-copy` is ON or `--copy-price == 0` (`effective_copy_price == 0`),
///   stealing across ranks incurs zero duplicate CPU copy cost -> always allowed.
/// * When `starved == true`, always allowed into an available `room()` rank so
///   oldest requests never deadlock behind a busy owner (still never bypasses `room()`).
/// * On legacy dual-copy L2 (`effective_copy_price > 0`), only steal entries
///   whose duplicate copy penalty `copy_price * pulled` does not exceed the
///   rank wait savings `R * max(0, wait_owner - wait_room)` (so cold/low-hit
///   requests steal freely while heavy cached prefixes stay intact on their owner).
fn pass2_work_steal_allowed(
    params: &PlacementCostParams,
    all_inputs: &[CostInput<'_>],
    plain_worker: usize,
    chosen_room_worker: usize,
    starved: bool,
) -> bool {
    if params.effective_copy_price() <= 0.0 || starved {
        return true;
    }
    let all_sel = select_min_cost(params, all_inputs);
    let room_cost = &all_sel.costs[chosen_room_worker];
    if room_cost.copy_tokens <= 0.0 {
        return true;
    }
    let owner_cost = &all_sel.costs[plain_worker];
    let wait_savings_tokens =
        (owner_cost.wait_s - room_cost.wait_s).max(0.0) * params.prefill_rate_tokens_per_s;
    room_cost.copy_tokens <= wait_savings_tokens
}

fn cost_inputs<'a>(
    urls: &'a [String],
    rows: &[QueueRow],
    terms: &[QueueTerms],
    virtual_tokens: &[u128],
    virtual_prefill_s: &[f64],
) -> Vec<CostInput<'a>> {
    rows.iter()
        .zip(terms)
        .enumerate()
        .map(|(i, (row, t))| CostInput {
            worker: urls[i].as_str(),
            backlog: row.backlog.saturating_add(virtual_tokens[i]),
            local_hit: t.local_hit,
            uncached: t.uncached,
            pulled: t.pulled,
            pull_queued: t.pull_queued,
            wait: None,
            bound_s: None,
            forecast_off: false,
            cached: t.cached,
            gpu_hit: t.gpu_hit,
            backlog_s: row.backlog_s.map(|b| b + virtual_prefill_s[i]),
        })
        .collect()
}

/// `--global-queue`: the release tie-break inputs of one step (one entry
/// per row; see [`break_cost_tie`]).
#[derive(Debug, Clone, Copy)]
pub struct QueueTie<'a> {
    /// Outstanding requests on each P (the work book's in-flight count).
    pub outstanding: &'a [u64],
    /// The URL of the last tie-broken release.
    pub last: Option<&'a str>,
}

/// The cost-function choice of one request in a step: [`select_min_cost`], and with
/// `tie` its exact ties broken by [`break_cost_tie`] (room, own hit,
/// outstanding requests, rotation). Returns the row, its service (s) and,
/// with `tie`, the tie-break outcome.
fn choose(
    params: &PlacementCostParams,
    inputs: &[CostInput<'_>],
    rows: &[QueueRow],
    tie: Option<&QueueTie<'_>>,
) -> (usize, f64, Option<TieOutcome>) {
    let selection = select_min_cost(params, inputs);
    let (chosen, outcome) = match tie {
        Some(tie) => {
            let room: Vec<bool> = rows.iter().map(|r| r.room().is_some()).collect();
            let breaker = TieBreak {
                room: &room,
                outstanding: tie.outstanding,
                last: tie.last,
            };
            let outcome = break_cost_tie(&selection, inputs, &breaker);
            (outcome.chosen, Some(outcome))
        }
        None => (selection.chosen, None),
    };
    (chosen, selection.costs[chosen].service_s, outcome)
}

/// [`walk`] with the `--global-queue` tie-break (`tie`; None = the
/// plain [`select_min_cost`] ties, as the cost function queue uses them),
/// using legacy HRRN policy and no work-stealing.
pub fn walk_with(
    params: &PlacementCostParams,
    urls: &[String],
    rows: &[QueueRow],
    held: &[QueueHeldInput<'_>],
    tie: Option<&QueueTie<'_>>,
) -> QueueWalk {
    walk_with_options(
        params,
        urls,
        rows,
        held,
        tie,
        GlobalQueueWalkOptions::default(),
    )
}

/// Full global-queue walk supporting configurable dispatch policies (`Hrrn`,
/// `SptfAging`, `TieredSptf`), true prefill-time virtual backlog, and
/// work-stealing across all P ranks when any rank is under quota.
pub fn walk_with_options(
    params: &PlacementCostParams,
    urls: &[String],
    rows: &[QueueRow],
    held: &[QueueHeldInput<'_>],
    tie: Option<&QueueTie<'_>>,
    options: GlobalQueueWalkOptions,
) -> QueueWalk {
    assert!(!rows.is_empty() && urls.len() == rows.len());
    if let Some(tie) = tie {
        assert_eq!(
            tie.outstanding.len(),
            rows.len(),
            "one outstanding count per P"
        );
    }
    let zero = vec![0u128; rows.len()];
    let zero_s = vec![0.0f64; rows.len()];
    let mut plain = Vec::with_capacity(held.len());
    let mut service_s = Vec::with_capacity(held.len());
    for h in held {
        assert_eq!(h.terms.len(), rows.len(), "one term per P");
        let inputs = cost_inputs(urls, rows, h.terms, &zero, &zero_s);
        let (chosen, service, _) = choose(params, &inputs, rows, tie);
        plain.push(chosen);
        service_s.push(service);
    }
    let bypass_room = allow_starved_room_bypass(rows, options);
    let any_room = rows.iter().any(|r| r.room().is_some());
    if held.is_empty() || !(any_room || (bypass_room && held.iter().any(|h| h.starved))) {
        return QueueWalk {
            plain,
            service_s,
            pick: None,
        };
    }
    let floor_s = 1.0 / params.prefill_rate_tokens_per_s;
    let keys: Vec<f64> = held
        .iter()
        .zip(&service_s)
        .map(|(h, s)| policy_key_with_options(options, h.waited_s, *s, floor_s))
        .collect();
    let mut order: Vec<usize> = (0..held.len()).collect();
    if options.fifo_turn {
        // Compute-time FIFO fair-share turn: strictly oldest-first (starved
        // first, then largest waited_s, then earliest arrival index) so heavy
        // cold prompts drain continuously without hijacking the SPTF lane.
        order.sort_by(|&a, &b| {
            held[b]
                .starved
                .cmp(&held[a].starved)
                .then_with(|| held[b].waited_s.total_cmp(&held[a].waited_s))
                .then_with(|| a.cmp(&b))
        });
    } else if bypass_room {
        // Legacy HRRN without explicit quotas: starved requests go first.
        order.sort_by(|&a, &b| {
            held[b]
                .starved
                .cmp(&held[a].starved)
                .then_with(|| {
                    if held[a].starved {
                        std::cmp::Ordering::Equal
                    } else {
                        keys[b].total_cmp(&keys[a])
                    }
                })
                .then_with(|| a.cmp(&b))
        });
    } else {
        // Router v2 SPTF / explicit-quota lane: rank strictly by bounded
        // quadratic-aged SPTF key so a 300x cold-start burst hitting max_wait
        // never hijacks 100% of SPTF slots (FIFO fair-share drains them).
        order.sort_by(|&a, &b| keys[b].total_cmp(&keys[a]).then_with(|| a.cmp(&b)));
    }
    let mut virtual_tokens = vec![0u128; rows.len()];
    let mut virtual_prefill_s = vec![0.0f64; rows.len()];
    for (rank, &i) in order.iter().enumerate() {
        let h = &held[i];
        let inputs = cost_inputs(urls, rows, h.terms, &virtual_tokens, &virtual_prefill_s);
        let (chosen, chosen_service_s, tie_outcome) = choose(params, &inputs, rows, tie);
        let release = match (rows[chosen].room(), h.starved) {
            (Some(release), _) => Some(release),
            (None, true) if bypass_room => Some(QueueRelease::Starved),
            _ => None,
        };
        if let Some(release) = release {
            return QueueWalk {
                pick: Some(QueuePick {
                    index: i,
                    worker: chosen,
                    release,
                    starved: h.starved,
                    rank,
                    key: keys[i],
                    service_s: service_s[i],
                    plain_worker: plain[i],
                    virtual_tokens,
                    virtual_prefill_s,
                    work_steal: false,
                    tie: tie_outcome,
                }),
                plain,
                service_s,
            };
        }
        virtual_tokens[chosen] =
            virtual_tokens[chosen].saturating_add(u128::from(h.terms[chosen].uncached));
        virtual_prefill_s[chosen] += chosen_service_s;
    }
    // Pass 2 — Economic work-stealing across P ranks with room:
    // * When `options.work_stealing` is ON: scan `order` for the highest-priority
    //   entry whose cross-rank steal is allowed by `pass2_work_steal_allowed`
    //   (always true under `--l2-single-copy` / `--copy-price=0`; under legacy
    //   dual-copy L2, respects `copy_price` so cached prefixes are never thrashed).
    // * Even when `options.work_stealing` is OFF, if `!bypass_room` and a starved
    //   entry is waiting while another rank has `room()`, release the starved
    //   entry into an available `room()` rank rather than bypassing `room()`.
    let allow_pass2 =
        any_room && (options.work_stealing || (!bypass_room && held.iter().any(|h| h.starved)));
    if allow_pass2 {
        let room_indices: Vec<usize> = rows
            .iter()
            .enumerate()
            .filter_map(|(idx, r)| r.room().is_some().then_some(idx))
            .collect();
        let room_rows: Vec<QueueRow> = room_indices.iter().map(|&idx| rows[idx].clone()).collect();
        let room_outstanding: Vec<u64> = tie
            .map(|t| room_indices.iter().map(|&idx| t.outstanding[idx]).collect())
            .unwrap_or_default();
        let room_tie = tie.map(|t| QueueTie {
            outstanding: &room_outstanding,
            last: t.last,
        });
        for (rank, &i) in order.iter().enumerate() {
            let h = &held[i];
            if !options.work_stealing && !h.starved {
                continue;
            }
            let all_inputs = cost_inputs(urls, rows, h.terms, &zero, &zero_s);
            let room_inputs: Vec<CostInput<'_>> =
                room_indices.iter().map(|&idx| all_inputs[idx]).collect();
            let (local_chosen, _, tie_outcome) =
                choose(params, &room_inputs, &room_rows, room_tie.as_ref());
            let chosen = room_indices[local_chosen];
            if !pass2_work_steal_allowed(params, &all_inputs, plain[i], chosen, h.starved) {
                continue;
            }
            return QueueWalk {
                pick: Some(QueuePick {
                    index: i,
                    worker: chosen,
                    release: QueueRelease::WorkSteal,
                    starved: h.starved,
                    rank,
                    key: keys[i],
                    service_s: service_s[i],
                    plain_worker: plain[i],
                    virtual_tokens: zero,
                    virtual_prefill_s: zero_s,
                    work_steal: true,
                    tie: tie_outcome,
                }),
                plain,
                service_s,
            };
        }
    }
    QueueWalk {
        plain,
        service_s,
        pick: None,
    }
}

/// Fast single-pick walk over an already-ranked subset of held requests,
/// skipping full-queue `plain` calculation and returning immediately in `O(P)`
/// when no rank has room (and no legacy HRRN room-bypass candidate is starved).
///
/// Used by [`crate::prefill_work::PrefillWorkBook::queue_step_batch`] to
/// batch-release across all under-quota ranks in `< 5 ms` even at `Q = 8,000+`,
/// using the exact same Pass-1 cost/virtual-backlog and Pass-2 work-stealing
/// rules as [`walk_with_options`] (`walk_mismatch == 0`).
#[allow(clippy::too_many_arguments)]
pub fn pick_from_ranked(
    params: &PlacementCostParams,
    urls: &[String],
    rows: &[QueueRow],
    ranked: &[(usize, f64, bool, f64, f64)], // (orig_idx, waited_s, starved, key, service_s)
    terms_fn: impl Fn(usize, &mut Vec<QueueTerms>),
    tie: Option<&QueueTie<'_>>,
    options: GlobalQueueWalkOptions,
) -> Option<QueuePick> {
    assert!(!rows.is_empty() && urls.len() == rows.len());
    let bypass_room = allow_starved_room_bypass(rows, options);
    let any_room = rows.iter().any(|r| r.room().is_some());
    if ranked.is_empty() || !(any_room || (bypass_room && ranked.iter().any(|r| r.2))) {
        return None;
    }
    let n_rows = rows.len();
    let mut virtual_tokens = vec![0u128; n_rows];
    let mut virtual_prefill_s = vec![0.0f64; n_rows];
    let mut scratch_terms = Vec::with_capacity(n_rows);
    let zero = vec![0u128; n_rows];
    let zero_s = vec![0.0f64; n_rows];

    for (rank, &(orig_idx, _waited_s, starved, key_val, svc_s)) in ranked.iter().enumerate() {
        terms_fn(orig_idx, &mut scratch_terms);
        debug_assert_eq!(scratch_terms.len(), n_rows);
        let inputs = cost_inputs(urls, rows, &scratch_terms, &virtual_tokens, &virtual_prefill_s);
        let (chosen, chosen_service_s, tie_outcome) = choose(params, &inputs, rows, tie);
        let release = match (rows[chosen].room(), starved) {
            (Some(release), _) => Some(release),
            (None, true) if bypass_room => Some(QueueRelease::Starved),
            _ => None,
        };
        if let Some(release) = release {
            let plain_worker = if rank == 0 {
                chosen
            } else {
                let plain_inputs = cost_inputs(urls, rows, &scratch_terms, &zero, &zero_s);
                choose(params, &plain_inputs, rows, tie).0
            };
            return Some(QueuePick {
                index: orig_idx,
                worker: chosen,
                release,
                starved,
                rank,
                key: key_val,
                service_s: svc_s,
                plain_worker,
                virtual_tokens,
                virtual_prefill_s,
                work_steal: false,
                tie: tie_outcome,
            });
        }
        virtual_tokens[chosen] =
            virtual_tokens[chosen].saturating_add(u128::from(scratch_terms[chosen].uncached));
        virtual_prefill_s[chosen] += chosen_service_s;
    }

    let allow_pass2 =
        any_room && (options.work_stealing || (!bypass_room && ranked.iter().any(|r| r.2)));
    if allow_pass2 {
        let room_indices: Vec<usize> = rows
            .iter()
            .enumerate()
            .filter_map(|(idx, r)| r.room().is_some().then_some(idx))
            .collect();
        let room_rows: Vec<QueueRow> = room_indices.iter().map(|&idx| rows[idx].clone()).collect();
        let room_outstanding: Vec<u64> = tie
            .map(|t| room_indices.iter().map(|&idx| t.outstanding[idx]).collect())
            .unwrap_or_default();
        let room_tie = tie.map(|t| QueueTie {
            outstanding: &room_outstanding,
            last: t.last,
        });
        for (rank, &(orig_idx, _waited_s, starved, key_val, svc_s)) in ranked.iter().enumerate() {
            if !options.work_stealing && !starved {
                continue;
            }
            terms_fn(orig_idx, &mut scratch_terms);
            let all_inputs = cost_inputs(urls, rows, &scratch_terms, &zero, &zero_s);
            let plain_worker = choose(params, &all_inputs, rows, tie).0;
            let room_inputs: Vec<CostInput<'_>> =
                room_indices.iter().map(|&idx| all_inputs[idx]).collect();
            let (local_chosen, _, tie_outcome) =
                choose(params, &room_inputs, &room_rows, room_tie.as_ref());
            let chosen = room_indices[local_chosen];
            if !pass2_work_steal_allowed(params, &all_inputs, plain_worker, chosen, starved) {
                continue;
            }
            return Some(QueuePick {
                index: orig_idx,
                worker: chosen,
                release: QueueRelease::WorkSteal,
                starved,
                rank,
                key: key_val,
                service_s: svc_s,
                plain_worker,
                virtual_tokens: zero,
                virtual_prefill_s: zero_s,
                work_steal: true,
                tie: tie_outcome,
            });
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// [`walk_with`] without the tie break of `--global-queue`.
    fn walk(
        params: &PlacementCostParams,
        urls: &[String],
        rows: &[QueueRow],
        held: &[QueueHeldInput<'_>],
    ) -> QueueWalk {
        walk_with(params, urls, rows, held, None)
    }

    const R: f64 = 13_500.0;

    fn params(lambda: f64) -> PlacementCostParams {
        PlacementCostParams {
            copy_price: lambda,
            ..PlacementCostParams::default()
        }
    }

    fn urls(n: usize) -> Vec<String> {
        (0..n).map(|i| format!("http://p{i}")).collect()
    }

    fn row(backlog: u128, queued: u128, depth: u64) -> QueueRow {
        QueueRow {
            backlog,
            queued,
            depth,
            fresh: true,
            drain_s: None,
            lead_s: 0.0,
            backlog_s: None,
            active_requests: 0,
            max_inflight_tokens: None,
            max_inflight_prefill_s: None,
        }
    }

    /// A cold request of `u` uncached tokens on every P.
    fn cold(u: u64, n: usize) -> Vec<QueueTerms> {
        vec![terms_of(0, 0, u); n]
    }

    fn held(terms: &[QueueTerms], waited_s: f64) -> QueueHeldInput<'_> {
        QueueHeldInput {
            terms,
            waited_s,
            starved: false,
        }
    }

    /// Queued work: the unlaunched work plus the launched work beyond one
    /// pass (the look-ahead batch and the rest of a chunked request).
    #[test]
    fn queued_work_is_the_work_beyond_the_running_pass() {
        assert_eq!(queued_tokens(5000, 0, 8192), 5000);
        assert_eq!(queued_tokens(5000, 8192, 8192), 5000);
        assert_eq!(queued_tokens(0, 100_000, 8192), 91_808);
        assert_eq!(queued_tokens(2000, 12_000, 8192), 5808);
    }

    #[test]
    fn terms_match_the_cost_clamps() {
        assert_eq!(
            terms_of(1000, 5000, 8000),
            QueueTerms {
                local_hit: 1000,
                uncached: 3000,
                pulled: 4000,
                pull_queued: 0,
                cached: 5000,
                gpu_hit: None,
            }
        );
        // Hits above the request length are clamped to it.
        assert_eq!(
            terms_of(9000, 9500, 8000),
            QueueTerms {
                local_hit: 8000,
                uncached: 0,
                pulled: 0,
                pull_queued: 0,
                cached: 8000,
                gpu_hit: None,
            }
        );
    }

    #[test]
    fn nothing_is_released_while_no_p_has_room() {
        let urls = urls(2);
        let rows = [row(20_000, 20_000, 9542), row(15_000, 9542, 9542)];
        let a = cold(4000, 2);
        let w = walk(&params(9.2), &urls, &rows, &[held(&a, 1.0)]);
        assert!(w.pick.is_none());
        // The plain choice is still computed: the lower backlog.
        assert_eq!(w.plain, vec![1]);
        assert!((w.service_s[0] - 4000.0 / R).abs() < 1e-12);
    }

    #[test]
    fn hrrn_releases_a_long_waiting_big_request_before_a_new_small_one() {
        let urls = urls(1);
        let rows = [row(0, 0, 9542)];
        let (big, small) = (cold(50_000, 1), cold(2000, 1));
        let s_big = 50_000.0 / R;
        let s_small = 2000.0 / R;
        // Big waited 30 s: (30 + 3.7) / 3.7 = 9.1 > small (0.1 + 0.15) / 0.15 = 1.7.
        let w = walk(
            &params(9.2),
            &urls,
            &rows,
            &[held(&big, 30.0), held(&small, 0.1)],
        );
        let pick = w.pick.unwrap();
        assert_eq!(pick.index, 0);
        assert!((pick.key - (30.0 + s_big) / s_big).abs() < 1e-9);
        // Big waited 1 s: 1.27 < 1.67, the small request goes first.
        let w = walk(
            &params(9.2),
            &urls,
            &rows,
            &[held(&big, 1.0), held(&small, 0.1)],
        );
        let pick = w.pick.unwrap();
        assert_eq!(pick.index, 1);
        assert!((pick.key - (0.1 + s_small) / s_small).abs() < 1e-9);
        // A fully cached request (S = 0) uses one token of service: after
        // 10 ms its ratio is 0.01 x R + 1 = 136.
        let cached = [terms_of(2000, 2000, 2000)];
        let k = key(0.5, 0.0, 1.0 / R);
        assert!((k - (0.5 * R + 1.0)).abs() < 1e-6, "{k}");
        let w = walk(
            &params(9.2),
            &urls,
            &rows,
            &[held(&small, 0.1), held(&cached, 0.01)],
        );
        assert_eq!(w.pick.unwrap().index, 1);
    }

    #[test]
    fn equal_keys_release_the_older_request_first() {
        let urls = urls(1);
        let rows = [row(0, 0, 9542)];
        let a = cold(3000, 1);
        let w = walk(&params(9.2), &urls, &rows, &[held(&a, 2.0), held(&a, 1.0)]);
        assert_eq!(w.pick.unwrap().index, 0);
    }

    /// Late P binding: at arrival the cost-function choice is P0 (no room), so the
    /// request waits. When P1's backlog falls, the cost argmin at release is
    /// P1, which has room: the request goes to P1.
    #[test]
    fn late_binding_releases_to_the_cost_argmin_at_release_time() {
        let urls = urls(2);
        let a = cold(5000, 2);
        // P1 runs a big launched request: backlog 40k, nothing queued.
        let rows = [row(30_000, 30_000, 9542), row(40_000, 0, 9542)];
        let w = walk(&params(9.2), &urls, &rows, &[held(&a, 0.0)]);
        assert_eq!(w.plain, vec![0]);
        assert!(w.pick.is_none(), "P0 (35k) beats P1 (45k) but has no room");
        let rows = [row(30_000, 30_000, 9542), row(20_000, 0, 9542)];
        let w = walk(&params(9.2), &urls, &rows, &[held(&a, 0.8)]);
        let pick = w.pick.unwrap();
        assert_eq!((pick.worker, pick.plain_worker), (1, 1));
        assert_eq!(pick.release, QueueRelease::Room);
    }

    /// The queue never moves a request away from its cost argmin to a P
    /// with room: with the copy price, the cache owner without room keeps it.
    #[test]
    fn a_request_waits_for_its_cost_argmin_and_does_not_move_to_a_worse_p_with_room() {
        let urls = urls(2);
        // 62k prompt, 60k cached on P0; P1 would pull 60k.
        let x = [
            terms_of(60_000, 60_000, 62_000),
            terms_of(0, 60_000, 62_000),
        ];
        let rows = [row(20_000, 20_000, 9542), row(0, 0, 9542)];
        let w = walk(&params(18.4), &urls, &rows, &[held(&x, 1.0)]);
        assert_eq!(w.plain, vec![0]);
        assert!(
            w.pick.is_none(),
            "P1 has room, but the pull and copy cost more"
        );
        // Without a copy price, cost-function itself moves the request with a pull.
        let w = walk(&params(0.0), &urls, &rows, &[held(&x, 1.0)]);
        assert_eq!(w.pick.unwrap().worker, 1);
    }

    /// The held work ahead of a request (in release order) counts on the P
    /// it goes to. Two equal cold requests prefer P0 (no room); the second
    /// sees the first on P0 and goes to P1, which has room.
    #[test]
    fn the_virtual_backlog_spreads_held_requests() {
        let urls = urls(2);
        let a = cold(8000, 2);
        let rows = [row(10_000, 10_000, 9542), row(12_000, 0, 9542)];
        let w = walk(&params(9.2), &urls, &rows, &[held(&a, 1.0), held(&a, 0.5)]);
        assert_eq!(w.plain, vec![0, 0]);
        let pick = w.pick.unwrap();
        assert_eq!((pick.index, pick.worker, pick.rank), (1, 1, 1));
        assert_eq!(pick.virtual_tokens, vec![8000, 0]);
        assert_eq!(pick.plain_worker, 0, "late bound: plain P0, released to P1");
    }

    #[test]
    fn a_starved_request_goes_first_and_without_room() {
        let urls = urls(1);
        let (big, small) = (cold(50_000, 1), cold(1000, 1));
        let no_room = [row(30_000, 30_000, 9542)];
        let starved = QueueHeldInput {
            terms: &big,
            waited_s: 31.0,
            starved: true,
        };
        let w = walk(
            &params(9.2),
            &urls,
            &no_room,
            &[held(&small, 0.1), starved.clone()],
        );
        let pick = w.pick.unwrap();
        assert_eq!((pick.index, pick.rank), (1, 0));
        assert_eq!(pick.release, QueueRelease::Starved);
        assert!(pick.starved);
        // With room it still goes first, released for the room.
        let room = [row(0, 0, 9542)];
        let w = walk(&params(9.2), &urls, &room, &[held(&small, 0.1), starved]);
        let pick = w.pick.unwrap();
        assert_eq!(
            (pick.index, pick.release, pick.starved),
            (1, QueueRelease::Room, true)
        );
    }

    #[test]
    fn a_stale_or_missing_view_is_room() {
        let urls = urls(1);
        let a = cold(5000, 1);
        let mut stale = row(90_000, 90_000, 9542);
        stale.fresh = false;
        let w = walk(&params(9.2), &urls, &[stale], &[held(&a, 0.0)]);
        assert_eq!(w.pick.unwrap().release, QueueRelease::StaleView);
        assert_eq!(row(0, 9541, 9542).room(), Some(QueueRelease::Room));
        assert_eq!(row(0, 9542, 9542).room(), None);
    }

    /// `--global-queue` tie-break in the walk: a cold request on four
    /// idle P goes to the smallest URL without it (`walk`), to the P after
    /// the last rotation with it, to the P with the fewest outstanding
    /// requests first, and to a tied P that has room rather than one without
    /// (a held request ahead adds its virtual backlog as before).
    #[test]
    fn queue_auto_tie_break_spreads_cold_releases_over_idle_p() {
        let urls = urls(4);
        let idle = vec![row(0, 0, 16_293); 4];
        let a = cold(5000, 4);
        let plain = walk(&params(4.6), &urls, &idle, &[held(&a, 0.0)]);
        assert_eq!(
            plain.pick.unwrap().worker,
            0,
            "plain cost function: the smallest URL"
        );
        let pick = |rows: &[QueueRow], outstanding: &[u64], last: Option<&str>| {
            let tie = QueueTie { outstanding, last };
            walk_with(&params(4.6), &urls, rows, &[held(&a, 0.0)], Some(&tie))
                .pick
                .unwrap()
        };
        let mut last: Option<String> = None;
        let mut seen = Vec::new();
        for _ in 0..8 {
            let p = pick(&idle, &[0; 4], last.as_deref());
            assert_eq!(p.release, QueueRelease::Room);
            last = Some(urls[p.worker].clone());
            seen.push(p.worker);
        }
        assert_eq!(seen, [0, 1, 2, 3, 0, 1, 2, 3]);
        assert_eq!(
            pick(&idle, &[2, 1, 0, 1], None).worker,
            2,
            "fewest outstanding"
        );
        // Equal backlog, but p0 and p1 have no room (unlaunched work above the
        // depth): the tied P with room takes the release.
        let rows = [
            row(20_000, 20_000, 16_293),
            row(20_000, 20_000, 16_293),
            row(20_000, 11_808, 16_293),
            row(25_000, 0, 16_293),
        ];
        assert_eq!(pick(&rows, &[0; 4], None).worker, 2);
        // Two held requests, the HRRN order unchanged (b waited longer, rank
        // 0): the rotation after p0 would take p1, which has no room; b goes
        // to p0, the tied P with room.
        let b = cold(5000, 4);
        let tie = QueueTie {
            outstanding: &[0; 4],
            last: Some("http://p0"),
        };
        let full = [
            row(0, 0, 16_293),
            row(0, 20_000, 16_293),
            row(0, 20_000, 16_293),
            row(0, 20_000, 16_293),
        ];
        let w = walk_with(
            &params(4.6),
            &urls,
            &full,
            &[held(&a, 0.0), held(&b, 5.0)],
            Some(&tie),
        );
        let p = w.pick.unwrap();
        assert_eq!((p.index, p.worker, p.rank), (1, 0, 0), "{p:?}");
    }

    #[test]
    fn bound_needs_a_one_chunk_lead_of_the_owner() {
        // Cold, or the same prefix on two P: free.
        assert!(!bound_to_owner(&[0, 0, 0], 8192));
        assert!(!bound_to_owner(&[90_000, 90_000, 0], 8192));
        assert!(
            !bound_to_owner(&[90_000, 82_000, 0], 8192),
            "lead 8000 below one chunk"
        );
        // A lead of at least one chunk: bound (order does not matter).
        assert!(bound_to_owner(&[0, 90_000, 81_808], 8192));
        assert!(bound_to_owner(&[8192, 0, 0], 8192));
        assert!(!bound_to_owner(&[8191, 0, 0], 8192));
        assert!(bound_to_owner(&[50_000], 8192));
        assert!(!bound_to_owner(&[], 8192));
        assert_eq!(GlobalQueueRoom::default(), GlobalQueueRoom::Tokens);
        assert_eq!(GlobalQueueRoom::Forecast.as_str(), "forecast");
    }

    #[test]
    fn forecast_room_uses_the_drain_and_falls_back_to_the_token_rule() {
        let lead = 16_292.0 / R;
        let full = row(0, 50_000, 16_292);
        // A drain within the lead has room even with a full work book; a
        // longer drain leaves the decision to the token rule (the floor).
        let near = QueueRow {
            drain_s: Some(lead),
            lead_s: lead,
            ..full.clone()
        };
        assert_eq!(near.room(), Some(QueueRelease::Forecast));
        let far = QueueRow {
            drain_s: Some(lead + 0.01),
            lead_s: lead,
            ..full.clone()
        };
        assert_eq!(far.room(), None, "far and full: no room");
        let far_empty = QueueRow {
            queued: 0,
            ..far.clone()
        };
        assert_eq!(
            far_empty.room(),
            Some(QueueRelease::Room),
            "the token floor"
        );
        let far_stale = QueueRow {
            fresh: false,
            ..far.clone()
        };
        assert_eq!(far_stale.room(), Some(QueueRelease::StaleView));
        // No forecast: the token rule (fail-open on a stale view).
        assert_eq!(
            QueueRow {
                lead_s: lead,
                ..full.clone()
            }
            .room(),
            None
        );
        assert_eq!(
            QueueRow {
                queued: 0,
                lead_s: lead,
                ..full.clone()
            }
            .room(),
            Some(QueueRelease::Room)
        );
        assert_eq!(
            QueueRow {
                fresh: false,
                lead_s: lead,
                ..full
            }
            .room(),
            Some(QueueRelease::StaleView)
        );
        assert_eq!(QueueRelease::Forecast.as_str(), "forecast");
    }

    #[test]
    fn forecast_walk_sends_free_work_to_the_p_that_drains_first() {
        // Three P with equal work books; P1 is predicted to drain first. The
        // walk prices each P's wait as its backlog, which the step sets to
        // R x drain for P with a forecast: a cold request goes to P1.
        let lead = 16_292.0 / R;
        let mk = |drain: f64| QueueRow {
            backlog: (drain * R) as u128,
            drain_s: Some(drain),
            lead_s: lead,
            ..row(0, 30_000, 16_292)
        };
        let rows = vec![mk(2.0), mk(0.4), mk(1.0)];
        let terms = cold(20_000, 3);
        let w = walk(&params(18.4), &urls(3), &rows, &[held(&terms, 0.5)]);
        let pick = w.pick.expect("P1 has room");
        assert_eq!(pick.worker, 1);
        assert_eq!(pick.release, QueueRelease::Forecast);
        // Every drain above the lead: nothing is released.
        let rows = vec![mk(2.0), mk(1.3), mk(1.5)];
        let w = walk(&params(18.4), &urls(3), &rows, &[held(&terms, 0.5)]);
        assert!(w.pick.is_none());
    }

    #[test]
    fn sptf_aging_prioritizes_short_prefill_and_bounds_heavy_wait() {
        let urls = urls(1);
        let rows = [row(0, 0, 100_000)];
        let p = PlacementCostParams {
            prefill_rate_tokens_per_s: 85_000.0,
            l2_single_copy: true,
            prefill_time_model: crate::scheduler::placement_cost::PrefillTimeModel::v41_gb300(),
            ..PlacementCostParams::default()
        };
        let opts = GlobalQueueWalkOptions {
            policy: GlobalQueuePolicy::SptfAging,
            aging_tau_s: 2.0,
            work_stealing: false,
            ..Default::default()
        };
        // Heavy cold miss (60K uncached, ~506ms) waited 5s vs fresh short high-hit (~11ms):
        // heavy score = (1 + 2.5 + 3.125)/0.506 = 13.1 < short score = 1/0.011 = 91 -> short wins!
        let heavy = [terms_of(0, 0, 60_000)];
        let short = [terms_of(50_000, 50_000, 51_000)];
        let w1 = walk_with_options(
            &p,
            &urls,
            &rows,
            &[held(&heavy, 5.0), held(&short, 0.0)],
            None,
            opts,
        );
        assert_eq!(w1.pick.as_ref().unwrap().index, 1, "short request skips heavy miss");

        // Once the heavy request has waited long enough for linear aging to match
        // a fresh short request, it overtakes cleanly without starvation!
        let w2 = walk_with_options(
            &p,
            &urls,
            &rows,
            &[held(&heavy, 120.0), held(&short, 0.0)],
            None,
            opts,
        );
        assert_eq!(w2.pick.as_ref().unwrap().index, 0, "aged heavy request must not starve");
    }

    #[test]
    fn tiered_sptf_separates_tiers_and_promotes_waited_requests() {
        let urls = urls(1);
        let rows = [row(0, 0, 100_000)];
        let p = PlacementCostParams {
            prefill_rate_tokens_per_s: 85_000.0,
            l2_single_copy: true,
            prefill_time_model: crate::scheduler::placement_cost::PrefillTimeModel::v41_gb300(),
            ..PlacementCostParams::default()
        };
        let opts = GlobalQueueWalkOptions {
            policy: GlobalQueuePolicy::TieredSptf,
            aging_tau_s: 2.0,
            work_stealing: false,
            ..Default::default()
        };
        // Tier 3 (scale 0.350s) waited 4s -> (1+2)/0.350 = 8.6 < Tier 0 fresh (1/0.014 = 71.4).
        let tier3 = [terms_of(0, 0, 40_000)];
        let tier0 = [terms_of(10_000, 10_000, 11_000)];
        let w = walk_with_options(
            &p,
            &urls,
            &rows,
            &[held(&tier3, 4.0), held(&tier0, 0.0)],
            None,
            opts,
        );
        assert_eq!(w.pick.unwrap().index, 1);

        // Once Tier 3 has waited 55s -> (1+27.5)/0.350 = 81.4 > 71.4 -> Tier 3 wins!
        let w_promoted = walk_with_options(
            &p,
            &urls,
            &rows,
            &[held(&tier3, 55.0), held(&tier0, 0.0)],
            None,
            opts,
        );
        assert_eq!(w_promoted.pick.unwrap().index, 0);
    }

    #[test]
    fn quota_enforces_prefill_ms_and_tokens_with_work_conserving_idle_and_steal() {
        let urls = urls(2);
        let dual_copy = PlacementCostParams {
            prefill_rate_tokens_per_s: 85_000.0,
            fetch_fixed_ms: 8.0,
            fetch_ms_per_100k_tokens: 2.0,
            copy_price: 4.6, // legacy dual-copy L2
            l2_single_copy: false,
            ..PlacementCostParams::default()
        };
        // p0 has 1 active request and is OVER its 500ms prefill quota; p1 is IDLE (0 active).
        let rows = [
            QueueRow {
                backlog: 50_000,
                backlog_s: Some(0.600),
                active_requests: 1,
                max_inflight_tokens: Some(48_000),
                max_inflight_prefill_s: Some(0.500),
                ..row(50_000, 50_000, 8192)
            },
            QueueRow {
                backlog: 0,
                backlog_s: Some(0.0),
                active_requests: 0,
                max_inflight_tokens: Some(48_000),
                max_inflight_prefill_s: Some(0.500),
                ..row(0, 0, 8192)
            },
        ];
        assert!(rows[0].room().is_none(), "p0 is over quota");
        assert_eq!(rows[1].room(), Some(QueueRelease::Room), "idle p1 has room");

        // 100K-cached request on p0: on dual-copy L2 (copy_price=4.6), duplicate copy
        // penalty is 460K tokens vs only 50K wait savings on p0 -> work-stealing MUST
        // respect copy_price and refuse to thrash L2!
        let cached_req = [
            terms_of(100_000, 100_000, 102_000),
            terms_of(0, 100_000, 102_000),
        ];
        let dual_blocked = walk_with_options(
            &dual_copy,
            &urls,
            &rows,
            &[held(&cached_req, 0.1)],
            None,
            GlobalQueueWalkOptions {
                work_stealing: true,
                ..Default::default()
            },
        );
        assert!(
            dual_blocked.pick.is_none(),
            "dual-copy work-stealing must respect copy_price (460K copy > 50K wait savings)"
        );

        // If a starved entry is waiting on dual-copy L2, Pass 2 releases it into idle p1
        // (never bypassing room(), never deadlocking).
        let starved_cached = QueueHeldInput {
            terms: &cached_req,
            waited_s: 310.0,
            starved: true,
        };
        let dual_starved = walk_with_options(
            &dual_copy,
            &urls,
            &rows,
            &[starved_cached],
            None,
            GlobalQueueWalkOptions {
                work_stealing: true,
                ..Default::default()
            },
        );
        let pick = dual_starved
            .pick
            .expect("starved request steals into idle p1 rather than deadlocking");
        assert_eq!((pick.worker, pick.release), (1, QueueRelease::WorkSteal));

        // On shared single-copy L2 (`--l2-single-copy`, lambda = 0), even when L1
        // affinity makes Pass 1 prefer full p0, Pass 2 steals freely to idle p1!
        let single_copy = PlacementCostParams {
            l2_single_copy: true,
            l1_affinity_bonus_ms: 800.0,
            ..dual_copy
        };
        let cached_with_l1 = [
            QueueTerms {
                gpu_hit: Some(100_000),
                ..cached_req[0]
            },
            QueueTerms {
                gpu_hit: Some(0),
                ..cached_req[1]
            },
        ];
        let no_steal = walk_with_options(
            &single_copy,
            &urls,
            &rows,
            &[held(&cached_with_l1, 0.1)],
            None,
            GlobalQueueWalkOptions {
                work_stealing: false,
                ..Default::default()
            },
        );
        assert!(
            no_steal.pick.is_none(),
            "without work-stealing, L1-affine request waits for full p0"
        );
        let with_steal = walk_with_options(
            &single_copy,
            &urls,
            &rows,
            &[held(&cached_with_l1, 0.1)],
            None,
            GlobalQueueWalkOptions {
                work_stealing: true,
                ..Default::default()
            },
        );
        let pick = with_steal
            .pick
            .expect("single-copy work-stealing releases freely to idle p1");
        assert_eq!(pick.worker, 1);
        assert_eq!(pick.release, QueueRelease::WorkSteal);
        assert!(pick.work_steal);
    }

    #[test]
    fn explicit_quota_and_sptf_never_bypass_room_on_starvation_and_fifo_turn_drains_oldest() {
        let urls = urls(2);
        let p = PlacementCostParams {
            prefill_rate_tokens_per_s: 85_000.0,
            l2_single_copy: true,
            prefill_time_model: crate::scheduler::placement_cost::PrefillTimeModel::v41_gb300(),
            ..PlacementCostParams::default()
        };
        // Both ranks active and OVER 500ms quota -> NO rank has room.
        let full_rows = [
            QueueRow {
                backlog: 60_000,
                backlog_s: Some(0.800),
                active_requests: 1,
                max_inflight_tokens: None,
                max_inflight_prefill_s: Some(0.500),
                ..row(60_000, 60_000, 8192)
            },
            QueueRow {
                backlog: 60_000,
                backlog_s: Some(0.800),
                active_requests: 1,
                max_inflight_tokens: None,
                max_inflight_prefill_s: Some(0.500),
                ..row(60_000, 60_000, 8192)
            },
        ];
        let huge_cold = cold(1_000_000, 2); // ~10s prefill
        let tiny_warm = [
            terms_of(40_000, 40_000, 41_000),
            terms_of(0, 40_000, 41_000),
        ];
        let starved_huge = QueueHeldInput {
            terms: &huge_cold,
            waited_s: 400.0,
            starved: true,
        };
        let fresh_warm = held(&tiny_warm, 0.05);
        let sptf_opts = GlobalQueueWalkOptions {
            policy: GlobalQueuePolicy::SptfAging,
            aging_tau_s: 2.0,
            work_stealing: true,
            ..Default::default()
        };
        assert!(!allow_starved_room_bypass(&full_rows, sptf_opts));
        // Even with 400s starved huge prompts, NEVER bypass room()!
        let w_full = walk_with_options(
            &p,
            &urls,
            &full_rows,
            &[starved_huge.clone(), fresh_warm.clone()],
            None,
            sptf_opts,
        );
        assert!(
            w_full.pick.is_none(),
            "explicit-quota SPTF must NEVER dump starved requests onto full ranks"
        );
        let ranked_full = vec![(0, 400.0, true, 6.4, 10.0), (1, 0.05, false, 33.3, 0.03)];
        let p_full = pick_from_ranked(
            &p,
            &urls,
            &full_rows,
            &ranked_full,
            |idx, out| {
                out.clear();
                out.extend_from_slice(if idx == 0 { &huge_cold } else { &tiny_warm });
            },
            None,
            sptf_opts,
        );
        assert!(p_full.is_none(), "pick_from_ranked must also never bypass room()");

        // Once p1 opens room:
        let mut one_open = full_rows.clone();
        one_open[1].backlog = 0;
        one_open[1].backlog_s = Some(0.0);
        one_open[1].active_requests = 0;

        // On an SPTF turn (`fifo_turn = false`), the 300x starved cold prompt does NOT
        // hijack the SPTF lane: fast warm prompt (33.3 > 6.4) runs immediately on p1!
        let w_sptf = walk_with_options(
            &p,
            &urls,
            &one_open,
            &[starved_huge.clone(), fresh_warm.clone()],
            None,
            sptf_opts,
        );
        let pick_sptf = w_sptf.pick.expect("p1 has room");
        assert_eq!(pick_sptf.index, 1, "warm prompt stays fast on SPTF turn");
        assert_eq!(pick_sptf.worker, 1);

        // On a FIFO fair-share turn (`fifo_turn = true`), the oldest starved heavy
        // prompt drains smoothly into p1's open room slot!
        let w_fifo = walk_with_options(
            &p,
            &urls,
            &one_open,
            &[starved_huge, fresh_warm],
            None,
            GlobalQueueWalkOptions {
                fifo_turn: true,
                ..sptf_opts
            },
        );
        let pick_fifo = w_fifo.pick.expect("p1 has room");
        assert_eq!(pick_fifo.index, 0, "FIFO fair-share drains oldest heavy prompt");
        assert_eq!(pick_fifo.worker, 1);
        assert_eq!(pick_fifo.release, QueueRelease::Room);
    }

    #[test]
    fn prefill_time_model_orders_equal_uncached_by_cached_length() {
        let urls = urls(1);
        let rows = [row(0, 0, 100_000)];
        let p = PlacementCostParams {
            prefill_rate_tokens_per_s: 85_000.0,
            l2_single_copy: true,
            prefill_time_model: crate::scheduler::placement_cost::PrefillTimeModel::v41_gb300(),
            ..PlacementCostParams::default()
        };
        let opts = GlobalQueueWalkOptions {
            policy: GlobalQueuePolicy::SptfAging,
            aging_tau_s: 2.5,
            work_stealing: false,
            ..Default::default()
        };
        // Both have IDENTICAL uncached q = 2,000 tokens, but req0 has c = 500K cached
        // (~41ms) while req1 has c = 10K cached (~17ms). SPTF with prefill_time_s(q, c)
        // must pick req1 first!
        let big_c = [terms_of(500_000, 500_000, 502_000)];
        let small_c = [terms_of(10_000, 10_000, 12_000)];
        let w = walk_with_options(
            &p,
            &urls,
            &rows,
            &[held(&big_c, 0.0), held(&small_c, 0.0)],
            None,
            opts,
        );
        assert_eq!(
            w.pick.unwrap().index,
            1,
            "equal-q request with shorter cached prefix must run first under prefill_time_s(q, c)"
        );
    }

    #[test]
    fn fifo_compute_share_zero_in_steady_state_and_ramps_for_cold_waves() {
        // Steady-state CC (`oldest_wait < 18s`, `held_uncached < 250M`): strictly 0.0!
        assert_eq!(fifo_compute_share(0.0, 0, 0, 2.0, 300.0), 0.0);
        assert_eq!(fifo_compute_share(11.0, 55_000_000, 4_000, 2.0, 300.0), 0.0);
        assert_eq!(
            fifo_compute_share(17.9, 249_999_999, 200_000, 2.0, 300.0),
            0.0
        );
        // Wait-driven tail protection for normal warm CC (`< 100M`, oldest < 128K):
        // strictly <= 0.35 so stale warm prompts flush rapidly under >=65% SPTF!
        assert_eq!(fifo_compute_share(18.0, 10_000_000, 4_000, 2.0, 300.0), 0.20);
        assert_eq!(fifo_compute_share(60.0, 50_000_000, 8_000, 2.0, 300.0), 0.25);
        assert_eq!(
            fifo_compute_share(270.0, 60_000_000, 4_000, 2.0, 300.0),
            0.35
        );
        // Massive cold wave (`>= 250M` uncached) ramps immediately at t>=2s to 95%,
        // `>= 100M` at >=120s drains at 92%, and cold tail (`oldest >= 128K` at >=200s)
        // finishes at 90% before snapping back to warm SPTF!
        assert_eq!(
            fifo_compute_share(1.5, 1_420_000_000, 200_000, 2.0, 300.0),
            0.0
        );
        assert_eq!(
            fifo_compute_share(2.5, 300_000_000, 200_000, 2.0, 300.0),
            0.95
        );
        assert_eq!(
            fifo_compute_share(2.5, 1_420_000_000, 200_000, 2.0, 300.0),
            0.95
        );
        assert_eq!(
            fifo_compute_share(130.0, 120_000_000, 200_000, 2.0, 300.0),
            0.92
        );
        assert_eq!(
            fifo_compute_share(210.0, 20_000_000, 200_000, 2.0, 300.0),
            0.90
        );
    }

    #[test]
    fn tiered_sptf_aging_knee_preserves_fast_path_and_bounds_heavy_tail() {
        let urls = urls(1);
        let rows = [row(0, 0, 100_000)];
        let p = PlacementCostParams {
            prefill_rate_tokens_per_s: 85_000.0,
            l2_single_copy: true,
            prefill_time_model: crate::scheduler::placement_cost::PrefillTimeModel::v41_gb300(),
            ..PlacementCostParams::default()
        };
        let opts = GlobalQueueWalkOptions {
            policy: GlobalQueuePolicy::TieredSptf,
            aging_tau_s: 3.0,
            aging_knee_s: Some(12.0),
            work_stealing: true,
            ..Default::default()
        };
        assert!(opts.has_bounded_tail_aging());
        assert!(
            !opts.use_cold_wave_fifo(),
            "bounded-tail knee policy auto-disables 95% cold-wave FIFO"
        );
        // Huge 250K cold prompt (~3.0s Tier 3) vs fresh warm Tier 0 hit (~12ms):
        let huge_cold = [terms_of(0, 0, 250_000)];
        let warm_t0 = [terms_of(10_000, 10_000, 11_000)];
        // Below knee (w = 10s): pure linear aging -> (1 + 10/3)/0.35 = 12.4 << 1/0.014 = 71.4 -> warm wins!
        let w_below = walk_with_options(
            &p,
            &urls,
            &rows,
            &[held(&huge_cold, 10.0), held(&warm_t0, 0.0)],
            None,
            opts,
        );
        assert_eq!(
            w_below.pick.unwrap().index,
            1,
            "below 12s knee, warm Tier 0 strictly jumps ahead of heavy Tier 3"
        );
        // Past knee (w = 21s): quadratic rescue (1 + 7 + 4.5^2)/0.35 = 80.7 > 71.4 -> heavy rescued!
        let w_above = walk_with_options(
            &p,
            &urls,
            &rows,
            &[held(&huge_cold, 21.0), held(&warm_t0, 0.0)],
            None,
            opts,
        );
        assert_eq!(
            w_above.pick.unwrap().index,
            0,
            "above 12s knee, even a 250K 3.0s cold prompt overtakes fresh Tier 0 by ~21s"
        );
    }

    #[test]
    fn sptf_aging_power_service_clamp_and_fifo_override() {
        let floor_s = 1.0 / 85_000.0;
        let opts = GlobalQueueWalkOptions {
            policy: GlobalQueuePolicy::SptfAging,
            aging_tau_s: 4.0,
            aging_power: 2.0,
            service_floor_s: Some(0.020),
            service_cap_s: Some(0.400),
            ..Default::default()
        };
        assert!(opts.has_bounded_tail_aging());
        assert!(!opts.use_cold_wave_fifo());
        // Explicit override restores cold-wave FIFO when requested.
        let with_fifo = GlobalQueueWalkOptions {
            cold_wave_fifo: Some(true),
            ..opts
        };
        assert!(with_fifo.use_cold_wave_fifo());
        // Service clamp caps S=3.0s to 0.400s and floors S=0.005s to 0.020s (20x max ratio).
        let k_tiny = policy_key_with_options(opts, 0.0, 0.005, floor_s);
        let k_heavy_0 = policy_key_with_options(opts, 0.0, 3.0, floor_s);
        assert!((k_tiny - 50.0).abs() < 1e-6);
        assert!((k_heavy_0 - 2.5).abs() < 1e-6);
        // At w = 18s: boost = 1 + (18/4)^2 = 21.25 -> score = 21.25 / 0.400 = 53.125 > 50.0!
        let k_heavy_18 = policy_key_with_options(opts, 18.0, 3.0, floor_s);
        assert!(k_heavy_18 > k_tiny, "power-law + service cap rescues heavy prompt by 18s");
    }
}
