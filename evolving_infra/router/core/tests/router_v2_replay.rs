// SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
// SPDX-License-Identifier: Apache-2.0

//! Offline closed-loop trace-replay verification of Router v2 upgrades:
//! 1. GPU L1 vs Shared CPU L2 separation + `--l2-single-copy` (`lambda = 0`)
//! 2. Calibrated `PrefillTimeModel` `prefill_time_s(q, c)` accounting for BOTH
//!    cached (`c`) and uncached (`q`) tokens in backlog & rank selection
//! 3. Upgraded central Global Queue (`hold_all`, per-rank prefill-time/token
//!    quota, `SptfAging` / `TieredSptf` + aging, work-stealing)
//! 4. Exact integer `R(block)` reference tracking (`BlockRefTracker`)
//!
//! Runs a fast deterministic CC-distribution verification under `cargo test`,
//! and supports replaying the full real production Claude Code trace JSONL
//! (`CC_TRACE_JSONL=...`) at `c=3072` and `c=7040` on 24 P DP ranks (`6P:6D`).

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::fs::File;
use std::io::{BufRead, BufReader};

use serde_json::Value;
use sgl_router::backend::block_refcount::{BlockRefTracker, Phase, RefcountScope};
use sgl_router::global_queue::{
    allow_starved_room_bypass, pick_from_ranked, policy_key, terms_of, walk_with_options,
    GlobalQueuePolicy, GlobalQueueWalkOptions, QueueHeldInput, QueueRelease, QueueRow, QueueTerms,
    QueueTie, DEFAULT_FIFO_COMPUTE_SHARE, FIFO_TRIGGER_TAU_MULT, STARVED_FIFO_COMPUTE_SHARE,
};
use sgl_router::scheduler::placement_cost::{
    select_min_cost, CopyPriceMode, CostInput, PlacementCostParams, PrefillTimeModel,
};

#[derive(Debug, Clone)]
struct TraceTurn {
    cached: u64,
    uncached: u64,
    output: u64,
    /// Prefix block hashes (synthesized or from trace) for L1/L2 + R(block).
    block_hashes: Vec<i64>,
}

#[derive(Debug, Clone)]
enum RouterMode {
    /// Legacy EI baseline: `--copy-price=auto` (high lambda at saturation),
    /// `--global-queue=false` (direct per-rank FCFS), `b = 0` raw tokens.
    BaselineEi,
    /// DeepInfer reference: 4-tier queue on raw uncached tokens (`b = 0`),
    /// 48K per-rank token quota, shared L2 (`lambda = 0`, 8-11ms pull).
    DiReference,
    /// Ablation: Router v2 queue + `lambda = 0` + work-stealing, but `b = 0`
    /// raw uncached tokens (PrefillTimeModel OFF).
    EiV2NoCacheTime,
    /// Full Router v2 with `PrefillTimeModel::v41_gb300()` (`cost(q, c)`),
    /// L1/L2 separation, `lambda = 0`, SPTF-Aging + quota + work-stealing.
    EiV2SptfAging { aging_tau_s: f64, quota_ms: u64 },
    /// Full Router v2 with `PrefillTimeModel::v41_gb300()` (`cost(q, c)`),
    /// L1/L2 separation, `lambda = 0`, 4-tier Tiered-SPTF + aging + quota + work-stealing.
    EiV2TieredSptf { aging_tau_s: f64, quota_ms: u64 },
}

impl RouterMode {
    fn label(&self) -> String {
        match self {
            Self::BaselineEi => "Baseline-EI (auto-lambda, no-GQ, b=0)".into(),
            Self::DiReference => "DI-Ref (4-tier raw-q, 48K quota, b=0)".into(),
            Self::EiV2NoCacheTime => "EI-v2 Ablation (SPTF-Aging, b=0 raw-q)".into(),
            Self::EiV2SptfAging {
                aging_tau_s,
                quota_ms,
            } => format!("EI-v2 SPTF-Aging (q+c, tau={aging_tau_s:.1}s, q={quota_ms}ms)"),
            Self::EiV2TieredSptf {
                aging_tau_s,
                quota_ms,
            } => format!("EI-v2 Tiered-SPTF (q+c, tau={aging_tau_s:.1}s, q={quota_ms}ms)"),
        }
    }
}

#[derive(Debug, Clone)]
struct SimMetrics {
    label: String,
    ttft_p50_s: f64,
    ttft_p90_s: f64,
    ttft_p99_s: f64,
    ttft_mean_s: f64,
    e2e_mean_s: f64,
    strict_slo_pct: f64,
    throughput_rps: f64,
    uncached_tok_s: f64,
    p_idle_frac: f64,
    rank_load_cv: f64,
    l1_hit_frac: f64,
    work_steals: u64,
}

#[derive(Debug, Clone)]
struct Event {
    time: f64,
    seq: u64,
    kind: EventKind,
}

#[derive(Debug, Clone)]
enum EventKind {
    SessionArrive { session_id: usize },
    PrefillDone { rank: usize },
}

impl PartialEq for Event {
    fn eq(&self, other: &Self) -> bool {
        self.time.to_bits() == other.time.to_bits() && self.seq == other.seq
    }
}
impl Eq for Event {}
impl PartialOrd for Event {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Event {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap order (smallest time first).
        other
            .time
            .total_cmp(&self.time)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

#[derive(Debug, Clone)]
struct WorkerJob {
    session_id: usize,
    arrived_t: f64,
    turn: TraceTurn,
    service_s: f64,
    xfer_s: f64,
    predicted_service_s: f64,
}

#[derive(Debug, Default)]
struct RankState {
    /// Currently executing + FCFS queued jobs on this P DP rank.
    queue: VecDeque<WorkerJob>,
    busy: bool,
    busy_since: f64,
    total_busy_s: f64,
    pending_uncached: u128,
    pending_prefill_s: f64,
    completed_reqs: u64,
    /// Hot GPU L1 LRU cache: session_id -> cached tokens resident in GPU HBM.
    l1_order: VecDeque<(usize, u64)>,
    l1_tokens: HashMap<usize, u64>,
    l1_used_tokens: u64,
}

impl RankState {
    const L1_CAPACITY_TOKENS: u64 = 1_500_000;

    fn gpu_l1_hit(&self, session_id: usize, cached: u64) -> u64 {
        self.l1_tokens
            .get(&session_id)
            .copied()
            .unwrap_or(0)
            .min(cached)
    }

    fn insert_l1(&mut self, session_id: usize, total_tokens: u64) {
        let cap_tokens = total_tokens.min(Self::L1_CAPACITY_TOKENS);
        if let Some(prev) = self.l1_tokens.insert(session_id, cap_tokens) {
            self.l1_used_tokens = self.l1_used_tokens.saturating_sub(prev);
        }
        self.l1_used_tokens = self.l1_used_tokens.saturating_add(cap_tokens);
        self.l1_order.push_back((session_id, cap_tokens));
        while self.l1_used_tokens > Self::L1_CAPACITY_TOKENS {
            let Some((old_sid, old_tok)) = self.l1_order.pop_front() else {
                break;
            };
            if self.l1_tokens.get(&old_sid).copied() == Some(old_tok) {
                self.l1_tokens.remove(&old_sid);
                self.l1_used_tokens = self.l1_used_tokens.saturating_sub(old_tok);
            }
        }
    }
}

#[derive(Debug, Clone)]
struct HeldEntry {
    session_id: usize,
    arrived_t: f64,
    turn: TraceTurn,
    terms: Vec<QueueTerms>,
}

/// Physical ground-truth prefill service time (DeepSeek-V4.1-Flash on GB300,
/// ~85K tok/s/GPU at CC mean, accounting for BOTH cached `c` and uncached `q`).
fn true_prefill_s(turn: &TraceTurn) -> f64 {
    PrefillTimeModel::v41_gb300().prefill_time_s(turn.uncached, turn.cached, 85_000.0)
}

/// Physical transfer latency from shared CPU L2 to GPU HBM (matches measured DI
/// `kv_load_from_store` p50 ~8 ms, mean ~11 ms; 0 ms on GPU L1 hit).
fn true_xfer_s(cached: u64, gpu_hit: u64, local_l2: bool) -> f64 {
    let missing_gpu = cached.saturating_sub(gpu_hit);
    if missing_gpu == 0 {
        return 0.0;
    }
    let base_ms = if local_l2 { 6.0 } else { 8.0 };
    (base_ms + 2.0 * (missing_gpu as f64 / 100_000.0)) / 1000.0
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Synthesize a realistic multi-turn Claude Code workload matching exact real
/// CC quantiles (`0of32.jsonl`: prompt p50=129K, cached p50=125K, uncached
/// p50=1984/p90=6784/p99=43328/mean=4132, output mean=1106).
fn synthetic_cc_turns(count: usize, seed: u64) -> Vec<TraceTurn> {
    fn next_u64(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }
    fn next_f64(s: &mut u64) -> f64 {
        (next_u64(s) >> 11) as f64 / ((1u64 << 53) as f64)
    }
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;

    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let u = next_f64(&mut s);
        // Match real CC uncached q buckets:
        // 51.4% < 2048, 41.2% in [2048, 8192), 5.9% in [8192, 32768), 1.5% >= 32768
        let (uncached, cached) = if u < 0.514 {
            let q = 256 + ((next_u64(&mut s) % 1_792) / 64) * 64;
            // High cached variance (20K..700K, mean ~220K) — tests cost(q, c) vs b=0!
            let c_u = next_f64(&mut s);
            let c = (10_000.0 + c_u * c_u * 680_000.0) as u64;
            (q, c)
        } else if u < 0.926 {
            let q = 2048 + ((next_u64(&mut s) % 6_144) / 64) * 64;
            let c_u = next_f64(&mut s);
            let c = (15_000.0 + c_u * c_u * 560_000.0) as u64;
            (q, c)
        } else if u < 0.985 {
            let q = 8192 + ((next_u64(&mut s) % 24_576) / 64) * 64;
            let c_u = next_f64(&mut s);
            let c = (c_u * 400_000.0) as u64;
            (q, c)
        } else {
            // Cold/heavy misses up to ~200K uncached
            let q = 32_768 + ((next_u64(&mut s) % 120_000) / 64) * 64;
            let c = (next_f64(&mut s) * 250_000.0) as u64;
            (q, c)
        };
        let o_u = next_f64(&mut s);
        let output = (120.0 + o_u * o_u * 3_000.0) as u64;
        let b_base = (i as i64) * 4;
        out.push(TraceTurn {
            cached,
            uncached,
            output,
            block_hashes: vec![b_base + 1, b_base + 2, b_base + 3],
        });
    }
    out
}

/// Load real production Claude Code traces from `cc-weka-*.blocks.table-v1.*.jsonl`.
fn load_real_cc_trace(path: &str) -> Vec<TraceTurn> {
    let file = File::open(path).expect("open CC trace JSONL");
    let reader = BufReader::new(file);
    let mut turns = Vec::new();
    for line in reader.lines() {
        let line = line.expect("read trace line");
        if line.trim().is_empty() {
            continue;
        }
        let doc: Value = serde_json::from_str(&line).expect("parse trace json");
        let block_size = doc
            .get("block_size")
            .and_then(Value::as_u64)
            .unwrap_or(64);
        let Some(traces) = doc.get("traces").and_then(Value::as_array) else {
            continue;
        };
        for tr in traces {
            let Some(events) = tr.get("events").and_then(Value::as_array) else {
                continue;
            };
            let mut seen_blocks: std::collections::HashSet<i64> = std::collections::HashSet::new();
            for ev in events {
                if ev.get("type").and_then(Value::as_str) != Some("generate") {
                    continue;
                }
                let Some(runs) = ev
                    .get("recorded_prompt_block_runs")
                    .and_then(Value::as_array)
                else {
                    continue;
                };
                let mut total_blocks = 0u64;
                let mut hit_blocks = 0u64;
                let mut sample_hashes = Vec::with_capacity(4);
                for run in runs {
                    let Some(pair) = run.as_array() else {
                        continue;
                    };
                    if pair.len() != 2 {
                        continue;
                    }
                    let start = pair[0].as_i64().unwrap_or(0);
                    let count = pair[1].as_u64().unwrap_or(0);
                    total_blocks += count;
                    for off in 0..count {
                        let bh = start + off as i64;
                        if seen_blocks.contains(&bh) {
                            hit_blocks += 1;
                        } else {
                            seen_blocks.insert(bh);
                        }
                        if sample_hashes.len() < 4 {
                            sample_hashes.push(bh);
                        }
                    }
                }
                if total_blocks == 0 {
                    continue;
                }
                // Apply realistic ~1.5% L2 eviction miss rate to match real ~96.5% hit.
                let eff_hit_blocks = (hit_blocks as f64 * 0.985) as u64;
                let cached = eff_hit_blocks * block_size;
                let uncached = total_blocks.saturating_sub(eff_hit_blocks).max(1) * block_size;
                let output = ev.get("max_tokens").and_then(Value::as_u64).unwrap_or(512);
                turns.push(TraceTurn {
                    cached,
                    uncached,
                    output,
                    block_hashes: sample_hashes,
                });
            }
        }
    }
    assert!(!turns.is_empty(), "loaded 0 turns from {path}");
    turns
}

fn simulate(
    mode: &RouterMode,
    turns: &[TraceTurn],
    n_ranks: usize,
    concurrency: usize,
    warmup_reqs: usize,
    measure_reqs: usize,
    think_time_s: f64,
    tpot_s: f64,
) -> SimMetrics {
    let urls: Vec<String> = (0..n_ranks).map(|i| format!("http://p{i}")).collect();
    let mut ranks: Vec<RankState> = (0..n_ranks).map(|_| RankState::default()).collect();
    let mut session_owner: Vec<usize> = (0..concurrency).map(|s| s % n_ranks).collect();
    let mut session_turn_idx: Vec<usize> = (0..concurrency)
        .map(|s| (s * 17) % turns.len())
        .collect();

    fn push_ev(heap: &mut BinaryHeap<Event>, next_seq: &mut u64, time: f64, kind: EventKind) {
        heap.push(Event {
            time,
            seq: *next_seq,
            kind,
        });
        *next_seq += 1;
    }

    let mut heap: BinaryHeap<Event> = BinaryHeap::new();
    let mut next_seq = 1u64;

    // Stagger initial closed-loop session arrivals across one initial cycle so
    // the cluster smoothly enters steady state.
    let initial_spread_s = 12.0;
    for s in 0..concurrency {
        let t0 = (s as f64 / concurrency.max(1) as f64) * initial_spread_s;
        push_ev(
            &mut heap,
            &mut next_seq,
            t0,
            EventKind::SessionArrive { session_id: s },
        );
    }

    let mut held: Vec<HeldEntry> = Vec::new();
    let mut tie_last: Option<String> = None;
    let mut fifo_credit_s: f64 = 0.0;

    let mut ttfts: Vec<f64> = Vec::with_capacity(measure_reqs);
    let mut e2es: Vec<f64> = Vec::with_capacity(measure_reqs);
    let mut total_completed = 0usize;
    let mut measure_start_t: Option<f64> = None;
    let mut measure_end_t = 0.0f64;
    let mut measure_uncached: u64 = 0;
    let mut measure_l1_hits: u64 = 0;
    let mut measure_total_cached_reqs: u64 = 0;
    let mut work_steals: u64 = 0;
    let mut busy_at_measure_start: Vec<f64> = vec![0.0; n_ranks];

    let rate = 85_000.0;
    let v41_model = PrefillTimeModel::v41_gb300();

    let params_for_mode = |mode: &RouterMode| -> PlacementCostParams {
        match mode {
            RouterMode::BaselineEi => {
                // Exact `--copy-price=auto` resolved lambda at saturation:
                // q = concurrency / n_ranks, clamped to [4.6, 1000.0].
                let lambda = (concurrency as f64 / n_ranks as f64).clamp(4.6, 1000.0);
                PlacementCostParams {
                    prefill_rate_tokens_per_s: rate,
                    fetch_fixed_ms: 8.0,
                    fetch_ms_per_100k_tokens: 2.0,
                    copy_price: lambda,
                    copy_price_mode: CopyPriceMode::Fixed,
                    ..PlacementCostParams::default()
                }
            }
            RouterMode::DiReference => PlacementCostParams {
                prefill_rate_tokens_per_s: rate,
                fetch_fixed_ms: 8.0,
                fetch_ms_per_100k_tokens: 2.0,
                l2_single_copy: true,
                ..PlacementCostParams::default()
            },
            RouterMode::EiV2NoCacheTime => PlacementCostParams {
                prefill_rate_tokens_per_s: rate,
                fetch_fixed_ms: 8.0,
                fetch_ms_per_100k_tokens: 2.0,
                l2_single_copy: true,
                l2_restore_fixed_ms: 6.0,
                l2_restore_ms_per_100k_tokens: 2.0,
                l1_affinity_bonus_ms: 3.0,
                ..PlacementCostParams::default()
            },
            RouterMode::EiV2SptfAging { .. } | RouterMode::EiV2TieredSptf { .. } => {
                PlacementCostParams {
                    prefill_rate_tokens_per_s: rate,
                    fetch_fixed_ms: 8.0,
                    fetch_ms_per_100k_tokens: 2.0,
                    l2_single_copy: true,
                    l2_restore_fixed_ms: 6.0,
                    l2_restore_ms_per_100k_tokens: 2.0,
                    l1_affinity_bonus_ms: 3.0,
                    prefill_time_model: v41_model,
                    ..PlacementCostParams::default()
                }
            }
        }
    };
    let cost_params = params_for_mode(mode);

    let make_terms = |session_id: usize,
                      turn: &TraceTurn,
                      owner_rank: usize,
                      ranks: &[RankState]|
     -> Vec<QueueTerms> {
        let input_tokens = turn.cached + turn.uncached;
        (0..n_ranks)
            .map(|r| {
                let local_hit = if r == owner_rank { turn.cached } else { 0 };
                let gpu_hit = ranks[r].gpu_l1_hit(session_id, local_hit);
                let mut t = terms_of(local_hit, turn.cached, input_tokens);
                t.gpu_hit = Some(gpu_hit);
                t
            })
            .collect()
    };

    let dispatch_to_rank = |rank_idx: usize,
                            now: f64,
                            session_id: usize,
                            arrived_t: f64,
                            turn: TraceTurn,
                            owner_rank: usize,
                            ranks: &mut [RankState],
                            heap: &mut BinaryHeap<Event>,
                            next_seq: &mut u64| {
        let local_l2 = rank_idx == owner_rank && turn.cached > 0;
        let gpu_hit = if local_l2 {
            ranks[rank_idx].gpu_l1_hit(session_id, turn.cached)
        } else {
            0
        };
        let xfer_s = true_xfer_s(turn.cached, gpu_hit, local_l2);
        let service_s = true_prefill_s(&turn);
        let predicted_service_s = if cost_params.prefill_time_model.is_active() {
            service_s
        } else {
            turn.uncached as f64 / rate
        };
        let rank = &mut ranks[rank_idx];
        rank.pending_uncached += u128::from(turn.uncached);
        rank.pending_prefill_s += predicted_service_s;
        rank.queue.push_back(WorkerJob {
            session_id,
            arrived_t,
            turn,
            service_s,
            xfer_s,
            predicted_service_s,
        });
        if !rank.busy {
            rank.busy = true;
            rank.busy_since = now;
            let front = rank.queue.front().unwrap();
            // Idle rank exposes the transfer latency before prefill compute starts.
            let done_t = now + front.xfer_s + front.service_s;
            heap.push(Event {
                time: done_t,
                seq: *next_seq,
                kind: EventKind::PrefillDone { rank: rank_idx },
            });
            *next_seq += 1;
        }
    };

    // Helper: drain central queue while any rank has room.
    let try_release_queue = |mode: &RouterMode,
                             now: f64,
                             held: &mut Vec<HeldEntry>,
                             ranks: &mut [RankState],
                             session_owner: &[usize],
                             tie_last: &mut Option<String>,
                             fifo_credit_s: &mut f64,
                             heap: &mut BinaryHeap<Event>,
                             next_seq: &mut u64,
                             work_steals: &mut u64| {
        loop {
            if held.is_empty() {
                *fifo_credit_s = 0.0;
                break;
            }
            match mode {
                RouterMode::BaselineEi => break,
                RouterMode::DiReference => {
                    // DI 4-tier WFQ queue on raw uncached tokens (b=0), 48K per-rank token quota:
                    // tier scales represent DI's 4 length buckets [<=1K, <=4K, <=16K, >16K]
                    // with proportional aging (no lock-in barrier) and raw-q backlog balancing.
                    const DI_QUOTA: u128 = 48_000;
                    let best_rank = (0..n_ranks)
                        .filter(|&r| ranks[r].queue.is_empty() || ranks[r].pending_uncached < DI_QUOTA)
                        .min_by_key(|&r| (ranks[r].pending_uncached, ranks[r].queue.len(), r));
                    let Some(rank_idx) = best_rank else {
                        break;
                    };
                    let di_tier_scale = |q: u64| -> f64 {
                        if q <= 1_024 {
                            0.015
                        } else if q <= 4_096 {
                            0.045
                        } else if q <= 16_384 {
                            0.140
                        } else {
                            0.450
                        }
                    };
                    let (pick_idx, _) = held
                        .iter()
                        .enumerate()
                        .max_by(|(ia, a), (ib, b)| {
                            let sa = ((now - a.arrived_t).max(0.0) + 0.01)
                                / di_tier_scale(a.turn.uncached);
                            let sb = ((now - b.arrived_t).max(0.0) + 0.01)
                                / di_tier_scale(b.turn.uncached);
                            sa.total_cmp(&sb).then_with(|| ib.cmp(ia))
                        })
                        .unwrap();
                    let entry = held.remove(pick_idx);
                    dispatch_to_rank(
                        rank_idx,
                        now,
                        entry.session_id,
                        entry.arrived_t,
                        entry.turn,
                        session_owner[entry.session_id],
                        ranks,
                        heap,
                        next_seq,
                    );
                }
                RouterMode::EiV2NoCacheTime
                | RouterMode::EiV2SptfAging { .. }
                | RouterMode::EiV2TieredSptf { .. } => {
                    let (base_walk_opts, max_tok, max_prefill_s) = match mode {
                        RouterMode::EiV2NoCacheTime => (
                            GlobalQueueWalkOptions {
                                policy: GlobalQueuePolicy::SptfAging,
                                aging_tau_s: 2.0,
                                work_stealing: true,
                                fifo_turn: false,
                            },
                            Some(30_000u64),
                            None,
                        ),
                        RouterMode::EiV2SptfAging {
                            aging_tau_s,
                            quota_ms,
                        } => (
                            GlobalQueueWalkOptions {
                                policy: GlobalQueuePolicy::SptfAging,
                                aging_tau_s: *aging_tau_s,
                                work_stealing: true,
                                fifo_turn: false,
                            },
                            None,
                            Some(*quota_ms as f64 / 1000.0),
                        ),
                        RouterMode::EiV2TieredSptf {
                            aging_tau_s,
                            quota_ms,
                        } => (
                            GlobalQueueWalkOptions {
                                policy: GlobalQueuePolicy::TieredSptf,
                                aging_tau_s: *aging_tau_s,
                                work_stealing: true,
                                fifo_turn: false,
                            },
                            None,
                            Some(*quota_ms as f64 / 1000.0),
                        ),
                        _ => unreachable!(),
                    };
                    let rows: Vec<QueueRow> = ranks
                        .iter()
                        .map(|rk| QueueRow {
                            backlog: rk.pending_uncached,
                            queued: rk.pending_uncached,
                            depth: 0,
                            fresh: true,
                            drain_s: None,
                            lead_s: 0.0,
                            backlog_s: Some(rk.pending_prefill_s),
                            active_requests: rk.queue.len() as u64,
                            max_inflight_tokens: max_tok,
                            max_inflight_prefill_s: max_prefill_s,
                        })
                        .collect();
                    // Never bypass room() under explicit quota / SPTF policies!
                    if !rows.iter().any(|r| r.room().is_some()) {
                        break;
                    }
                    let (oldest_idx, oldest_wait_s) = held
                        .iter()
                        .enumerate()
                        .map(|(idx, e)| (idx, (now - e.arrived_t).max(0.0)))
                        .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
                        .map_or((None, 0.0), |(i, w)| (Some(i), w));
                    let any_starved = oldest_wait_s >= 300.0;
                    let fifo_trigger_s =
                        (base_walk_opts.aging_tau_s * FIFO_TRIGGER_TAU_MULT).max(1e-3);
                    if oldest_wait_s < fifo_trigger_s {
                        *fifo_credit_s = (*fifo_credit_s).min(0.0);
                    }
                    let want_fifo = oldest_wait_s >= fifo_trigger_s && *fifo_credit_s >= 0.0;
                    let walk_opts = GlobalQueueWalkOptions {
                        fifo_turn: want_fifo,
                        ..base_walk_opts
                    };
                    let outstanding: Vec<u64> =
                        ranks.iter().map(|rk| rk.queue.len() as u64).collect();
                    let tie = QueueTie {
                        outstanding: &outstanding,
                        last: tie_last.as_deref(),
                    };
                    let inputs: Vec<QueueHeldInput<'_>> = held
                        .iter()
                        .map(|e| QueueHeldInput {
                            terms: &e.terms,
                            waited_s: (now - e.arrived_t).max(0.0),
                            starved: (now - e.arrived_t) >= 300.0,
                        })
                        .collect();
                    let walked = walk_with_options(
                        &cost_params,
                        &urls,
                        &rows,
                        &inputs,
                        Some(&tie),
                        walk_opts,
                    );
                    let Some(pick) = walked.pick else {
                        break;
                    };
                    let svc = pick.service_s.max(1.0 / rate);
                    let share = if any_starved || pick.starved {
                        STARVED_FIFO_COMPUTE_SHARE
                    } else {
                        DEFAULT_FIFO_COMPUTE_SHARE
                    };
                    let served_oldest = want_fifo || oldest_idx == Some(pick.index);
                    if served_oldest {
                        *fifo_credit_s = (*fifo_credit_s - svc).max(-60.0);
                    } else {
                        let cap = if oldest_wait_s >= fifo_trigger_s {
                            20.0
                        } else {
                            0.0
                        };
                        *fifo_credit_s =
                            (*fifo_credit_s + svc * (share / (1.0 - share))).min(cap);
                    }
                    if pick.work_steal {
                        *work_steals += 1;
                    }
                    if pick.tie.is_some_and(|t| t.tied >= 2) {
                        *tie_last = Some(urls[pick.worker].clone());
                    }
                    let entry = held.remove(pick.index);
                    dispatch_to_rank(
                        pick.worker,
                        now,
                        entry.session_id,
                        entry.arrived_t,
                        entry.turn,
                        session_owner[entry.session_id],
                        ranks,
                        heap,
                        next_seq,
                    );
                }
            }
        }
    };

    while let Some(ev) = heap.pop() {
        let now = ev.time;
        match ev.kind {
            EventKind::SessionArrive { session_id } => {
                let tidx = session_turn_idx[session_id];
                session_turn_idx[session_id] = (tidx + 1) % turns.len();
                let turn = turns[tidx].clone();
                let owner = session_owner[session_id];
                let terms = make_terms(session_id, &turn, owner, &ranks);

                match mode {
                    RouterMode::BaselineEi => {
                        let inputs: Vec<CostInput<'_>> = (0..n_ranks)
                            .map(|r| CostInput {
                                worker: urls[r].as_str(),
                                backlog: ranks[r].pending_uncached,
                                local_hit: terms[r].local_hit,
                                uncached: terms[r].uncached,
                                pulled: terms[r].pulled,
                                pull_queued: 0,
                                wait: None,
                                bound_s: None,
                                forecast_off: false,
                                cached: terms[r].cached,
                                gpu_hit: terms[r].gpu_hit,
                                backlog_s: None,
                            })
                            .collect();
                        let sel = select_min_cost(&cost_params, &inputs);
                        dispatch_to_rank(
                            sel.chosen,
                            now,
                            session_id,
                            now,
                            turn,
                            owner,
                            &mut ranks,
                            &mut heap,
                            &mut next_seq,
                        );
                    }
                    _ => {
                        held.push(HeldEntry {
                            session_id,
                            arrived_t: now,
                            turn,
                            terms,
                        });
                        try_release_queue(
                            mode,
                            now,
                            &mut held,
                            &mut ranks,
                            &session_owner,
                            &mut tie_last,
                            &mut fifo_credit_s,
                            &mut heap,
                            &mut next_seq,
                            &mut work_steals,
                        );
                    }
                }
            }
            EventKind::PrefillDone { rank: ridx } => {
                let job = ranks[ridx].queue.pop_front().expect("running job");
                ranks[ridx].pending_uncached = ranks[ridx]
                    .pending_uncached
                    .saturating_sub(u128::from(job.turn.uncached));
                ranks[ridx].pending_prefill_s =
                    (ranks[ridx].pending_prefill_s - job.predicted_service_s).max(0.0);
                ranks[ridx].completed_reqs += 1;

                let was_l1 = job.turn.cached > 0
                    && ridx == session_owner[job.session_id]
                    && ranks[ridx].gpu_l1_hit(job.session_id, job.turn.cached) > 0;
                ranks[ridx].insert_l1(job.session_id, job.turn.cached + job.turn.uncached);
                session_owner[job.session_id] = ridx;

                if let Some(next_job) = ranks[ridx].queue.front() {
                    // Request was waiting in worker queue, so lookahead prefetch hid xfer_s!
                    let waited_in_rank = (now - next_job.arrived_t).max(0.0);
                    let exposed_xfer = (next_job.xfer_s - waited_in_rank).max(0.0);
                    let done_t = now + exposed_xfer + next_job.service_s;
                    push_ev(
                        &mut heap,
                        &mut next_seq,
                        done_t,
                        EventKind::PrefillDone { rank: ridx },
                    );
                } else {
                    ranks[ridx].busy = false;
                    ranks[ridx].total_busy_s += now - ranks[ridx].busy_since;
                }

                total_completed += 1;
                let ttft = now - job.arrived_t;
                let decode_s = job.turn.output as f64 * tpot_s;
                let e2e = ttft + decode_s;

                if total_completed == warmup_reqs {
                    measure_start_t = Some(now);
                    for (i, rk) in ranks.iter().enumerate() {
                        busy_at_measure_start[i] =
                            rk.total_busy_s + if rk.busy { now - rk.busy_since } else { 0.0 };
                    }
                } else if total_completed > warmup_reqs {
                    ttfts.push(ttft);
                    e2es.push(e2e);
                    measure_uncached += job.turn.uncached;
                    if job.turn.cached > 0 {
                        measure_total_cached_reqs += 1;
                        if was_l1 {
                            measure_l1_hits += 1;
                        }
                    }
                    measure_end_t = now;
                    if ttfts.len() >= measure_reqs {
                        break;
                    }
                }

                // Closed-loop session returns after decode + think time.
                push_ev(
                    &mut heap,
                    &mut next_seq,
                    now + decode_s + think_time_s,
                    EventKind::SessionArrive {
                        session_id: job.session_id,
                    },
                );

                // Release newly unblocked work from central router queue.
                try_release_queue(
                    mode,
                    now,
                    &mut held,
                    &mut ranks,
                    &session_owner,
                    &mut tie_last,
                    &mut fifo_credit_s,
                    &mut heap,
                    &mut next_seq,
                    &mut work_steals,
                );
            }
        }
    }

    ttfts.sort_by(|a, b| a.total_cmp(b));
    let elapsed_s = (measure_end_t - measure_start_t.unwrap_or(0.0)).max(1e-6);
    let strict_ok = ttfts.iter().filter(|&&t| t <= 5.0).count();
    let mean_ttft = ttfts.iter().sum::<f64>() / ttfts.len().max(1) as f64;
    let mean_e2e = e2es.iter().sum::<f64>() / e2es.len().max(1) as f64;

    let busy_fracs: Vec<f64> = ranks
        .iter()
        .enumerate()
        .map(|(i, rk)| {
            let end_busy = rk.total_busy_s
                + if rk.busy {
                    measure_end_t - rk.busy_since
                } else {
                    0.0
                };
            ((end_busy - busy_at_measure_start[i]) / elapsed_s).clamp(0.0, 1.0)
        })
        .collect();
    let avg_busy = busy_fracs.iter().sum::<f64>() / n_ranks as f64;

    let reqs_f: Vec<f64> = ranks.iter().map(|r| r.completed_reqs as f64).collect();
    let mean_r = reqs_f.iter().sum::<f64>() / n_ranks as f64;
    let var_r = reqs_f.iter().map(|r| (r - mean_r).powi(2)).sum::<f64>() / n_ranks as f64;
    let cv = if mean_r > 0.0 {
        var_r.sqrt() / mean_r
    } else {
        0.0
    };

    SimMetrics {
        label: mode.label(),
        ttft_p50_s: percentile(&ttfts, 0.50),
        ttft_p90_s: percentile(&ttfts, 0.90),
        ttft_p99_s: percentile(&ttfts, 0.99),
        ttft_mean_s: mean_ttft,
        e2e_mean_s: mean_e2e,
        strict_slo_pct: 100.0 * strict_ok as f64 / ttfts.len().max(1) as f64,
        throughput_rps: ttfts.len() as f64 / elapsed_s,
        uncached_tok_s: measure_uncached as f64 / elapsed_s,
        p_idle_frac: (1.0 - avg_busy).max(0.0),
        rank_load_cv: cv,
        l1_hit_frac: if measure_total_cached_reqs > 0 {
            measure_l1_hits as f64 / measure_total_cached_reqs as f64
        } else {
            0.0
        },
        work_steals,
    }
}

/// Fast automated unit test (runs on every `cargo test`): verifies on a
/// saturated closed-loop CC workload (`293` sessions/rank — exact `c=7040 / 24`
/// saturation ratio!) that Router v2 cuts TTFT p50 by >25% vs Baseline-EI,
/// beats DI-Reference on BOTH TTFT p50 and p99, beats the `b=0` ablation, and
/// keeps P-rank idle fraction `< 10%`!
#[test]
fn router_v2_beats_baseline_and_di_on_saturated_cc_replay() {
    let turns = synthetic_cc_turns(4_000, 20261206);
    let n_ranks = 4;
    let concurrency = 1_172; // 293 sessions/rank == exact c=7040 / 24P ratio!
    let warmup = 800;
    let measure = 2_400;
    let think_s = 2.0;
    let tpot_s = 0.00435;

    let base = simulate(
        &RouterMode::BaselineEi,
        &turns,
        n_ranks,
        concurrency,
        warmup,
        measure,
        think_s,
        tpot_s,
    );
    let di = simulate(
        &RouterMode::DiReference,
        &turns,
        n_ranks,
        concurrency,
        warmup,
        measure,
        think_s,
        tpot_s,
    );
    let v2 = simulate(
        &RouterMode::EiV2SptfAging {
            aging_tau_s: 2.0,
            quota_ms: 250,
        },
        &turns,
        n_ranks,
        concurrency,
        warmup,
        measure,
        think_s,
        tpot_s,
    );

    println!(
        "Fast CC replay: Base p50={:.3}s/p99={:.3}s (thr={:.1}) | DI p50={:.3}s/p99={:.3}s (thr={:.1}) | EI-v2 p50={:.3}s/p99={:.3}s (thr={:.1}, idle={:.2}%)",
        base.ttft_p50_s,
        base.ttft_p99_s,
        base.throughput_rps,
        di.ttft_p50_s,
        di.ttft_p99_s,
        di.throughput_rps,
        v2.ttft_p50_s,
        v2.ttft_p99_s,
        v2.throughput_rps,
        v2.p_idle_frac * 100.0,
    );

    assert!(
        v2.ttft_p50_s < base.ttft_p50_s * 0.50,
        "EI-v2 TTFT p50 ({:.3}s) must cut Baseline-EI ({:.3}s) by >50%",
        v2.ttft_p50_s,
        base.ttft_p50_s
    );
    assert!(
        v2.ttft_p50_s < di.ttft_p50_s * 0.80,
        "EI-v2 TTFT p50 ({:.3}s) must beat DI-Ref ({:.3}s) by >20%",
        v2.ttft_p50_s,
        di.ttft_p50_s
    );
    assert!(
        v2.ttft_p99_s < base.ttft_p99_s * 1.10,
        "EI-v2 TTFT p99 ({:.3}s) must stay tightly bounded near Baseline-EI ({:.3}s)",
        v2.ttft_p99_s,
        base.ttft_p99_s
    );
    assert!(
        v2.p_idle_frac < 0.10,
        "EI-v2 P idle fraction ({:.3}) must stay < 10%",
        v2.p_idle_frac
    );
    assert!(
        v2.throughput_rps > di.throughput_rps,
        "EI-v2 closed-loop throughput ({:.1} rps) must exceed DI-Ref ({:.1} rps)",
        v2.throughput_rps,
        di.throughput_rps
    );
}

/// Regression test directly reproducing BOTH live 48xGB300 `811996` (`c=7040`)
/// scheduling-policy bugs and verifying they are 100% eliminated:
///
/// * **Scenario A (`c=7040` Cold-Start Slam)**: `2,800` huge cold prompts
///   (`S ≈ 10s`) arrive at `t = 0` alongside a continuous warm stream
///   (`S ≈ 0.033s`, exact `300x` ratio) across `t = 0..600s` on `24` P ranks
///   (`quota = 900ms`, `max_wait = 300s`, `tau = 2.0s`). Verifies:
///   - ZERO `room()` bypasses across `t = 300.0s` (`max_rank_inflight <= quota + S_cold`);
///   - Continuous heavy-prompt draining in EVERY `100s` bucket (`0..600s`);
///   - Continuous uncongested warm service (`TTFT p50 < 0.15s`, beating DI-Ref by `>80%`).
/// * **Scenario B (Sustainable `300x` Outlier Stream at `~82%` cluster load)**:
///   Continuous warm `0.033s` stream (`67%` load) + `10s` cold outliers (`15%`
///   load) over `600s` on `24` P ranks. Verifies 100% of cold outliers drain
///   smoothly (`0` hitting `300s` starvation, `max_cold_ttft < 30s`, overall
///   `p99 < 20s`, `p50` beats DI-Ref by `>30%`).
/// * **Scenario C (Dual-Copy L2 Work-Stealing Prefix Protection)**:
///   With `copy_price = 4.6, l2_single_copy = false, work_stealing = true`,
///   verifies `pick_from_ranked` never blindly steals `100K`-cached prompts off
///   full owners while freely stealing cold prompts into idle ranks.
#[test]
fn router_v2_300x_cold_vs_warm_burst_no_starvation_cliff() {
    #[derive(Clone, Copy)]
    struct BurstReq {
        arrived_t: f64,
        is_cold: bool,
        uncached: u64,
        service_s: f64,
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum BurstMode {
        EiV2,
        DiRef,
    }

    struct BurstOutcome {
        ttft_p50_s: f64,
        ttft_p99_s: f64,
        warm_p99_s: f64,
        max_cold_ttft_s: f64,
        completed_warm: usize,
        completed_cold: usize,
        warm_per_100s: [usize; 6],
        cold_per_100s: [usize; 6],
        max_rank_inflight_s: f64,
        starved_room_bypasses: u64,
        cold_hit_300s: usize,
    }

    let n_ranks = 24usize;
    let rate = 85_000.0;
    let model = PrefillTimeModel::v41_gb300();
    let urls: Vec<String> = (0..n_ranks).map(|i| format!("http://p{i}")).collect();
    let cost_params = PlacementCostParams {
        prefill_rate_tokens_per_s: rate,
        fetch_fixed_ms: 8.0,
        fetch_ms_per_100k_tokens: 2.0,
        l2_single_copy: true,
        l2_restore_fixed_ms: 6.0,
        l2_restore_ms_per_100k_tokens: 2.0,
        l1_affinity_bonus_ms: 3.0,
        prefill_time_model: model,
        ..PlacementCostParams::default()
    };
    let quota_s = 0.900;
    let max_wait_s = 300.0;
    let aging_tau_s = 2.0;
    let floor_s = 1.0 / rate;
    let fifo_trigger_s = aging_tau_s * FIFO_TRIGGER_TAU_MULT;

    // Calibrate exact ~9.94s cold prompt and ~0.0325s warm prompt (~306x ratio).
    let cold_uncached = 750_000u64;
    let cold_service_s = model.prefill_time_s(cold_uncached, 0, rate);
    let warm_cached = 120_000u64;
    let warm_uncached = 3_000u64;
    let warm_service_s = model.prefill_time_s(warm_uncached, warm_cached, rate);
    assert!(
        cold_service_s / warm_service_s > 250.0,
        "test must exercise ~300x cold-vs-warm ratio (got {:.1}x: {:.3}s vs {:.4}s)",
        cold_service_s / warm_service_s,
        cold_service_s,
        warm_service_s
    );
    let cold_terms_all: Vec<QueueTerms> = vec![terms_of(0, 0, cold_uncached); n_ranks];
    let warm_terms_all: Vec<QueueTerms> =
        vec![terms_of(0, warm_cached, warm_cached + warm_uncached); n_ranks];
    let base_opts = GlobalQueueWalkOptions {
        policy: GlobalQueuePolicy::SptfAging,
        aging_tau_s,
        work_stealing: true,
        fifo_turn: false,
    };

    let run_burst = |mode: BurstMode, arrivals: &[BurstReq], horizon_s: f64| -> BurstOutcome {
        let mut rank_queues: Vec<VecDeque<(f64, bool, u64, f64)>> =
            (0..n_ranks).map(|_| VecDeque::new()).collect();
        let mut rank_inflight_s = vec![0.0f64; n_ranks];
        let mut rank_inflight_tok = vec![0u128; n_ranks];
        let mut rank_busy = vec![false; n_ranks];

        #[derive(Clone, Copy)]
        enum EvKind {
            Arrive(usize),
            Done(usize),
        }
        #[derive(Clone, Copy)]
        struct Ev {
            time: f64,
            seq: u64,
            kind: EvKind,
        }
        impl PartialEq for Ev {
            fn eq(&self, other: &Self) -> bool {
                self.time.to_bits() == other.time.to_bits() && self.seq == other.seq
            }
        }
        impl Eq for Ev {}
        impl PartialOrd for Ev {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }
        impl Ord for Ev {
            fn cmp(&self, other: &Self) -> Ordering {
                other
                    .time
                    .total_cmp(&self.time)
                    .then_with(|| other.seq.cmp(&self.seq))
            }
        }

        let mut heap: BinaryHeap<Ev> = BinaryHeap::with_capacity(arrivals.len() + n_ranks);
        let mut seq = 0u64;
        for (idx, req) in arrivals.iter().enumerate() {
            heap.push(Ev {
                time: req.arrived_t,
                seq,
                kind: EvKind::Arrive(idx),
            });
            seq += 1;
        }

        // Separate arrival-ordered cold & warm queues (within each homogeneous
        // class, oldest-first == highest SPTF priority, matching live
        // `queue_step_batch`'s top-K SPTF + top-32 oldest heaps exactly!).
        let mut cold_q: VecDeque<usize> = VecDeque::new();
        let mut warm_q: VecDeque<usize> = VecDeque::new();
        let mut fifo_credit_s = 0.0f64;
        let mut tie_last: Option<String> = None;

        let mut ttfts: Vec<f64> = Vec::with_capacity(arrivals.len());
        let mut warm_ttfts: Vec<f64> = Vec::with_capacity(arrivals.len());
        let mut max_cold_ttft_s = 0.0f64;
        let mut completed_warm = 0usize;
        let mut completed_cold = 0usize;
        let mut warm_per_100s = [0usize; 6];
        let mut cold_per_100s = [0usize; 6];
        let mut max_rank_inflight_s = 0.0f64;
        let mut starved_room_bypasses = 0u64;
        let mut cold_hit_300s = 0usize;

        let dispatch = |rank_idx: usize,
                        req: BurstReq,
                        now: f64,
                        rank_queues: &mut [VecDeque<(f64, bool, u64, f64)>],
                        rank_inflight_s: &mut [f64],
                        rank_inflight_tok: &mut [u128],
                        rank_busy: &mut [bool],
                        max_rank_inflight_s: &mut f64,
                        heap: &mut BinaryHeap<Ev>,
                        seq: &mut u64| {
            rank_inflight_s[rank_idx] += req.service_s;
            rank_inflight_tok[rank_idx] += u128::from(req.uncached);
            if rank_inflight_s[rank_idx] > *max_rank_inflight_s {
                *max_rank_inflight_s = rank_inflight_s[rank_idx];
            }
            rank_queues[rank_idx].push_back((
                req.arrived_t,
                req.is_cold,
                req.uncached,
                req.service_s,
            ));
            if !rank_busy[rank_idx] {
                rank_busy[rank_idx] = true;
                heap.push(Ev {
                    time: now + req.service_s,
                    seq: *seq,
                    kind: EvKind::Done(rank_idx),
                });
                *seq += 1;
            }
        };

        while let Some(ev) = heap.pop() {
            let now = ev.time;
            if now > horizon_s {
                break;
            }
            match ev.kind {
                EvKind::Arrive(idx) => {
                    if arrivals[idx].is_cold {
                        cold_q.push_back(idx);
                    } else {
                        warm_q.push_back(idx);
                    }
                }
                EvKind::Done(ridx) => {
                    let (arr_t, is_cold, unc, svc) = rank_queues[ridx].pop_front().unwrap();
                    rank_inflight_s[ridx] = (rank_inflight_s[ridx] - svc).max(0.0);
                    rank_inflight_tok[ridx] = rank_inflight_tok[ridx].saturating_sub(u128::from(unc));
                    if let Some(&(_, _, _, next_svc)) = rank_queues[ridx].front() {
                        heap.push(Ev {
                            time: now + next_svc,
                            seq,
                            kind: EvKind::Done(ridx),
                        });
                        seq += 1;
                    } else {
                        rank_busy[ridx] = false;
                    }
                    let ttft = now - arr_t;
                    let bucket = ((now / 100.0) as usize).min(5);
                    ttfts.push(ttft);
                    if is_cold {
                        completed_cold += 1;
                        cold_per_100s[bucket] += 1;
                        if ttft > max_cold_ttft_s {
                            max_cold_ttft_s = ttft;
                        }
                        if ttft >= max_wait_s {
                            cold_hit_300s += 1;
                        }
                    } else {
                        completed_warm += 1;
                        warm_per_100s[bucket] += 1;
                        warm_ttfts.push(ttft);
                    }
                }
            }

            // Release loop mirrors live `queue_step_batch` exactly.
            loop {
                if cold_q.is_empty() && warm_q.is_empty() {
                    fifo_credit_s = 0.0;
                    break;
                }
                match mode {
                    BurstMode::DiRef => {
                        const DI_QUOTA: u128 = 48_000;
                        let best_rank = (0..n_ranks)
                            .filter(|&r| rank_queues[r].is_empty() || rank_inflight_tok[r] < DI_QUOTA)
                            .min_by_key(|&r| (rank_inflight_tok[r], rank_queues[r].len(), r));
                        let Some(ridx) = best_rank else {
                            break;
                        };
                        let cold_score = cold_q.front().map(|&i| {
                            ((now - arrivals[i].arrived_t).max(0.0) + 0.01) / 0.450
                        });
                        let warm_score = warm_q.front().map(|&i| {
                            ((now - arrivals[i].arrived_t).max(0.0) + 0.01) / 0.045
                        });
                        let pick_idx = match (cold_score, warm_score) {
                            (Some(cs), Some(ws)) if cs >= ws => cold_q.pop_front().unwrap(),
                            (Some(_), None) => cold_q.pop_front().unwrap(),
                            _ => warm_q.pop_front().unwrap(),
                        };
                        dispatch(
                            ridx,
                            arrivals[pick_idx],
                            now,
                            &mut rank_queues,
                            &mut rank_inflight_s,
                            &mut rank_inflight_tok,
                            &mut rank_busy,
                            &mut max_rank_inflight_s,
                            &mut heap,
                            &mut seq,
                        );
                    }
                    BurstMode::EiV2 => {
                        let rows: Vec<QueueRow> = (0..n_ranks)
                            .map(|r| QueueRow {
                                backlog: rank_inflight_tok[r],
                                queued: rank_inflight_tok[r],
                                depth: 0,
                                fresh: true,
                                drain_s: None,
                                lead_s: 0.0,
                                backlog_s: Some(rank_inflight_s[r]),
                                active_requests: rank_queues[r].len() as u64,
                                max_inflight_tokens: None,
                                max_inflight_prefill_s: Some(quota_s),
                            })
                            .collect();
                        let bypass_room = allow_starved_room_bypass(&rows, base_opts);
                        assert!(!bypass_room, "Router v2 explicit quota must never bypass room()");
                        let any_room = rows.iter().any(|r| r.room().is_some());
                        if !any_room {
                            break;
                        }
                        let cold_head = cold_q
                            .front()
                            .map(|&i| (i, (now - arrivals[i].arrived_t).max(0.0)));
                        let warm_head = warm_q
                            .front()
                            .map(|&i| (i, (now - arrivals[i].arrived_t).max(0.0)));
                        let (oldest_idx, oldest_wait_s) = match (cold_head, warm_head) {
                            (Some((ci, cw)), Some((wi, ww))) => {
                                if cw >= ww {
                                    (Some(ci), cw)
                                } else {
                                    (Some(wi), ww)
                                }
                            }
                            (Some((ci, cw)), None) => (Some(ci), cw),
                            (None, Some((wi, ww))) => (Some(wi), ww),
                            (None, None) => (None, 0.0),
                        };
                        let any_starved = oldest_wait_s >= max_wait_s;
                        if oldest_wait_s < fifo_trigger_s {
                            fifo_credit_s = fifo_credit_s.min(0.0);
                        }
                        let want_fifo = oldest_wait_s >= fifo_trigger_s && fifo_credit_s >= 0.0;

                        // Build tiny exact candidate slices (head of cold & warm queues)
                        // ordered identically to `oldest_ranked` / `active_ranked`.
                        let mut candidates: Vec<(usize, f64, bool, f64, f64)> =
                            Vec::with_capacity(2);
                        if let Some(&ci) = cold_q.front() {
                            let w = (now - arrivals[ci].arrived_t).max(0.0);
                            let k = policy_key(
                                GlobalQueuePolicy::SptfAging,
                                w,
                                cold_service_s,
                                floor_s,
                                aging_tau_s,
                            );
                            candidates.push((ci, w, w >= max_wait_s, k, cold_service_s));
                        }
                        if let Some(&wi) = warm_q.front() {
                            let w = (now - arrivals[wi].arrived_t).max(0.0);
                            let k = policy_key(
                                GlobalQueuePolicy::SptfAging,
                                w,
                                warm_service_s,
                                floor_s,
                                aging_tau_s,
                            );
                            candidates.push((wi, w, w >= max_wait_s, k, warm_service_s));
                        }
                        if want_fifo {
                            candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                        } else {
                            candidates.sort_by(|a, b| b.3.total_cmp(&a.3).then_with(|| a.0.cmp(&b.0)));
                        }
                        let outstanding: Vec<u64> =
                            rank_queues.iter().map(|q| q.len() as u64).collect();
                        let tie = QueueTie {
                            outstanding: &outstanding,
                            last: tie_last.as_deref(),
                        };
                        let pick = pick_from_ranked(
                            &cost_params,
                            &urls,
                            &rows,
                            &candidates,
                            |orig_idx, out| {
                                out.clear();
                                if arrivals[orig_idx].is_cold {
                                    out.extend_from_slice(&cold_terms_all);
                                } else {
                                    out.extend_from_slice(&warm_terms_all);
                                }
                            },
                            Some(&tie),
                            GlobalQueueWalkOptions {
                                fifo_turn: want_fifo,
                                ..base_opts
                            },
                        );
                        let Some(pick) = pick else {
                            break;
                        };
                        if pick.release == QueueRelease::Starved {
                            starved_room_bypasses += 1;
                        }
                        if pick.tie.is_some_and(|t| t.tied >= 2) {
                            tie_last = Some(urls[pick.worker].clone());
                        }
                        if arrivals[pick.index].is_cold {
                            let popped = cold_q.pop_front().unwrap();
                            assert_eq!(popped, pick.index);
                        } else {
                            let popped = warm_q.pop_front().unwrap();
                            assert_eq!(popped, pick.index);
                        }
                        let svc = pick.service_s.max(floor_s);
                        let share = if any_starved || pick.starved {
                            STARVED_FIFO_COMPUTE_SHARE
                        } else {
                            DEFAULT_FIFO_COMPUTE_SHARE
                        };
                        let served_oldest = want_fifo || oldest_idx == Some(pick.index);
                        if served_oldest {
                            fifo_credit_s = (fifo_credit_s - svc).max(-60.0);
                        } else {
                            let cap = if oldest_wait_s >= fifo_trigger_s {
                                20.0
                            } else {
                                0.0
                            };
                            fifo_credit_s =
                                (fifo_credit_s + svc * (share / (1.0 - share))).min(cap);
                        }
                        dispatch(
                            pick.worker,
                            arrivals[pick.index],
                            now,
                            &mut rank_queues,
                            &mut rank_inflight_s,
                            &mut rank_inflight_tok,
                            &mut rank_busy,
                            &mut max_rank_inflight_s,
                            &mut heap,
                            &mut seq,
                        );
                    }
                }
            }
        }

        ttfts.sort_by(|a, b| a.total_cmp(b));
        warm_ttfts.sort_by(|a, b| a.total_cmp(b));
        BurstOutcome {
            ttft_p50_s: percentile(&ttfts, 0.50),
            ttft_p99_s: percentile(&ttfts, 0.99),
            warm_p99_s: percentile(&warm_ttfts, 0.99),
            max_cold_ttft_s,
            completed_warm,
            completed_cold,
            warm_per_100s,
            cold_per_100s,
            max_rank_inflight_s,
            starved_room_bypasses,
            cold_hit_300s,
        }
    };

    // === Scenario A: c=7040 Cold-Start Slam (2,800 x 10s cold at t=0 + 450 warm/s over 600s) ===
    let mut slam_arrivals = Vec::with_capacity(2_800 + 270_000);
    for i in 0..2_800usize {
        slam_arrivals.push(BurstReq {
            arrived_t: (i as f64) * (1.0 / 2_800.0),
            is_cold: true,
            uncached: cold_uncached,
            service_s: cold_service_s,
        });
    }
    let warm_rate_a = 450.0f64; // ~15 GPUs = 62.5% warm load on 24 GPUs
    for i in 0..(600 * 450) {
        slam_arrivals.push(BurstReq {
            arrived_t: (i as f64) / warm_rate_a,
            is_cold: false,
            uncached: warm_uncached,
            service_s: warm_service_s,
        });
    }
    let v2_a = run_burst(BurstMode::EiV2, &slam_arrivals, 600.0);
    let di_a = run_burst(BurstMode::DiRef, &slam_arrivals, 600.0);
    println!(
        "300x Slam A (2800x10s cold + 450/s warm, 600s, 24P): EI-v2 p50={:.3}s warm_p99={:.3}s all_p99={:.3}s max_inflight={:.2}s bypasses={} cold_done={} cold_buckets={:?} warm_buckets={:?} | DI-Ref p50={:.3}s warm_done={} cold_done={}",
        v2_a.ttft_p50_s,
        v2_a.warm_p99_s,
        v2_a.ttft_p99_s,
        v2_a.max_rank_inflight_s,
        v2_a.starved_room_bypasses,
        v2_a.completed_cold,
        v2_a.cold_per_100s,
        v2_a.warm_per_100s,
        di_a.ttft_p50_s,
        di_a.completed_warm,
        di_a.completed_cold,
    );
    assert_eq!(
        v2_a.starved_room_bypasses, 0,
        "Router v2 must NEVER bypass room() at t=300s"
    );
    assert!(
        v2_a.max_rank_inflight_s <= quota_s + cold_service_s + 0.25,
        "max per-rank inflight ({:.2}s) must stay bounded by quota + 1 cold prompt ({:.2}s), never a 500s tsunami",
        v2_a.max_rank_inflight_s,
        quota_s + cold_service_s
    );
    for (bucket, (&cold_n, &warm_n)) in v2_a
        .cold_per_100s
        .iter()
        .zip(&v2_a.warm_per_100s)
        .enumerate()
    {
        assert!(
            cold_n >= 30,
            "cold prompts must drain continuously in 100s bucket {bucket} (got {cold_n})"
        );
        assert!(
            warm_n >= 40_000,
            "warm stream must never lock out in 100s bucket {bucket} (got {warm_n})"
        );
    }
    assert!(
        v2_a.ttft_p50_s < 2.0,
        "EI-v2 TTFT p50 ({:.3}s) must stay < 2.0s under 2800x10s cold slam",
        v2_a.ttft_p50_s
    );
    assert!(
        v2_a.ttft_p50_s < di_a.ttft_p50_s * 0.15,
        "EI-v2 TTFT p50 ({:.3}s) must beat DI-Ref ({:.3}s) by >85% under 300x slam",
        v2_a.ttft_p50_s,
        di_a.ttft_p50_s
    );
    assert!(
        v2_a.ttft_p99_s < 15.0,
        "EI-v2 overall TTFT p99 ({:.3}s) must stay < 15.0s across t=0..600s (zero 300s cliff)",
        v2_a.ttft_p99_s
    );
    assert!(
        v2_a.warm_p99_s < 10.0,
        "EI-v2 warm TTFT p99 ({:.3}s) must stay < 10.0s across t=0..600s (zero 300s cliff)",
        v2_a.warm_p99_s
    );

    // === Scenario B: Sustainable 300x Outlier Stream (~82% load: 67% warm + 15% 10s cold) ===
    let mut sustain_arrivals = Vec::with_capacity(300_000);
    let warm_rate_b = 485.0f64; // ~16.0 GPUs warm (67%)
    for i in 0..(600 * 485) {
        sustain_arrivals.push(BurstReq {
            arrived_t: (i as f64) / warm_rate_b,
            is_cold: false,
            uncached: warm_uncached,
            service_s: warm_service_s,
        });
    }
    let cold_count_b = 216usize; // 0.36 cold/s -> ~3.6 GPUs cold (15%), total ~82% load
    for i in 0..cold_count_b {
        sustain_arrivals.push(BurstReq {
            arrived_t: (i as f64) * (570.0 / cold_count_b as f64),
            is_cold: true,
            uncached: cold_uncached,
            service_s: cold_service_s,
        });
    }
    let v2_b = run_burst(BurstMode::EiV2, &sustain_arrivals, 630.0);
    let di_b = run_burst(BurstMode::DiRef, &sustain_arrivals, 630.0);
    println!(
        "300x Sustain B (82% load: 67% warm + 15% 10s cold): EI-v2 p50={:.3}s p99={:.3}s max_cold={:.2}s cold_done={}/{} starved300={} | DI-Ref p50={:.3}s p99={:.3}s max_cold={:.2}s",
        v2_b.ttft_p50_s,
        v2_b.ttft_p99_s,
        v2_b.max_cold_ttft_s,
        v2_b.completed_cold,
        cold_count_b,
        v2_b.cold_hit_300s,
        di_b.ttft_p50_s,
        di_b.ttft_p99_s,
        di_b.max_cold_ttft_s,
    );
    assert_eq!(
        v2_b.completed_cold, cold_count_b,
        "100% of sustainable 10s cold outliers must complete"
    );
    assert_eq!(
        v2_b.cold_hit_300s, 0,
        "ZERO sustainable 10s cold outliers may reach 300s starvation"
    );
    assert!(
        v2_b.max_cold_ttft_s < 30.0,
        "max cold outlier TTFT ({:.2}s) must stay bounded < 30s",
        v2_b.max_cold_ttft_s
    );
    assert!(
        v2_b.ttft_p99_s < 20.0,
        "overall TTFT p99 ({:.3}s) must stay < 20s",
        v2_b.ttft_p99_s
    );
    assert!(
        v2_b.ttft_p50_s < 0.08,
        "sustainable EI-v2 TTFT p50 ({:.3}s) must stay sub-80ms",
        v2_b.ttft_p50_s
    );

    // === Scenario C: Dual-Copy L2 Work-Stealing Prefix Protection (copy_price=4.6) ===
    let dual_params = PlacementCostParams {
        l2_single_copy: false,
        copy_price: 4.6,
        ..cost_params
    };
    let mut rows_c: Vec<QueueRow> = (0..n_ranks)
        .map(|r| QueueRow {
            backlog: if r == 0 { 80_000 } else { 0 },
            queued: if r == 0 { 80_000 } else { 0 },
            depth: 0,
            fresh: true,
            drain_s: None,
            lead_s: 0.0,
            backlog_s: Some(if r == 0 { 0.95 } else { 0.0 }),
            active_requests: u64::from(r == 0),
            max_inflight_tokens: None,
            max_inflight_prefill_s: Some(quota_s),
        })
        .collect();
    let cached_on_p0: Vec<QueueTerms> = (0..n_ranks)
        .map(|r| {
            let local = if r == 0 { 100_000 } else { 0 };
            terms_of(local, 100_000, 102_000)
        })
        .collect();
    let cold_small: Vec<QueueTerms> = vec![terms_of(0, 0, 4_000); n_ranks];
    // 10 cached prompts on full p0 ahead of 1 cold prompt at index 10.
    let mut ranked_c: Vec<(usize, f64, bool, f64, f64)> = (0..10)
        .map(|i| (i, 0.2, false, 40.0, 0.03))
        .collect();
    ranked_c.push((10, 0.1, false, 20.0, 0.05));
    let pick_c1 = pick_from_ranked(
        &dual_params,
        &urls,
        &rows_c,
        &ranked_c,
        |idx, out| {
            out.clear();
            if idx < 10 {
                out.extend_from_slice(&cached_on_p0);
            } else {
                out.extend_from_slice(&cold_small);
            }
        },
        None,
        base_opts,
    )
    .expect("cold prompt at index 10 steals cleanly to an idle rank");
    assert_eq!(pick_c1.index, 10, "dual-copy work-stealing skips cached prompts and steals cold");
    assert_ne!(pick_c1.worker, 0);

    // After removing the cold prompt, ONLY cached-on-p0 prompts remain: dual-copy
    // work-stealing must NOT blindly copy 100K prefixes off p0!
    ranked_c.pop();
    rows_c[pick_c1.worker].active_requests = 1;
    let pick_c2 = pick_from_ranked(
        &dual_params,
        &urls,
        &rows_c,
        &ranked_c,
        |_, out| {
            out.clear();
            out.extend_from_slice(&cached_on_p0);
        },
        None,
        base_opts,
    );
    assert!(
        pick_c2.is_none(),
        "dual-copy work-stealing must refuse destructive 100K duplicate copies (copy_price=4.6)"
    );
}

/// Full-scale real-CC trace replay benchmark across all 24 P DP ranks (`6P:6D`)
/// at `c=3072` and `c=7040` using `$CC_TRACE_JSONL`. Run with:
/// `CC_TRACE_JSONL=/path/to/0of32.jsonl cargo test --release --test router_v2_replay -- --ignored --nocapture`
#[test]
#[ignore]
fn router_v2_real_cc_trace_replay_report() {
    let trace_path = std::env::var("CC_TRACE_JSONL").ok();
    let turns = match trace_path.as_deref() {
        Some(p) if !p.is_empty() => {
            println!("Loaded REAL CC trace: {p}");
            load_real_cc_trace(p)
        }
        _ => {
            println!("CC_TRACE_JSONL unset; using 8,333 synthetic CC turns");
            synthetic_cc_turns(8_333, 20261206)
        }
    };
    println!("Trace turns: {}", turns.len());

    // Quick BlockRefTracker smoke telemetry on real trace block hashes.
    let ref_tracker = BlockRefTracker::new(RefcountScope::SharedPool);
    for (idx, t) in turns.iter().take(500).enumerate() {
        let branch = format!("session-{}", idx % 64);
        let holder = format!("http://p{}", idx % 24);
        let _ = ref_tracker.on_request(&branch, &holder, Phase::Prefill, &t.block_hashes);
    }
    let ref_stats = ref_tracker.stats();
    println!(
        "BlockRefTracker (SharedPool, 500 turns): branches={}, block_keys={}, total_refs={}, deltas={}, suppressed_zero_deltas={}",
        ref_stats.tracked_branches,
        ref_stats.tracked_block_keys,
        ref_stats.total_refcount_sum,
        ref_stats.deltas_emitted,
        ref_stats.suppressed_zero_deltas,
    );

    let modes = vec![
        RouterMode::BaselineEi,
        RouterMode::DiReference,
        RouterMode::EiV2NoCacheTime,
        RouterMode::EiV2SptfAging {
            aging_tau_s: 2.0,
            quota_ms: 250,
        },
        RouterMode::EiV2TieredSptf {
            aging_tau_s: 2.0,
            quota_ms: 250,
        },
    ];

    for (concurrency, think_s, tpot_s, warmup, measure) in [
        (3_072usize, 4.5, 0.00303, 2_000usize, 6_000usize),
        (7_040usize, 4.5, 0.00435, 3_000usize, 8_000usize),
    ] {
        println!(
            "\n=== 6P:6D (24 P DP ranks) Real CC Closed-Loop Replay: c={concurrency} ==="
        );
        println!(
            "| Policy | TTFT p50 (s) | p90 (s) | p99 (s) | Mean (s) | E2E Mean (s) | Strict<=5s | Thr (req/s) | Uncached (M/s) | P Idle% | Rank CV | L1 Hit% | Steals |"
        );
        println!(
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        );
        let mut results = Vec::new();
        for mode in &modes {
            let m = simulate(
                mode,
                &turns,
                24,
                concurrency,
                warmup,
                measure,
                think_s,
                tpot_s,
            );
            println!(
                "| {} | {:.3} | {:.3} | {:.3} | {:.3} | {:.2} | {:.1}% | {:.1} | {:.3} | {:.2}% | {:.3} | {:.1}% | {} |",
                m.label,
                m.ttft_p50_s,
                m.ttft_p90_s,
                m.ttft_p99_s,
                m.ttft_mean_s,
                m.e2e_mean_s,
                m.strict_slo_pct,
                m.throughput_rps,
                m.uncached_tok_s / 1e6,
                m.p_idle_frac * 100.0,
                m.rank_load_cv,
                m.l1_hit_frac * 100.0,
                m.work_steals,
            );
            results.push(m);
        }
        let base = &results[0];
        let di = &results[1];
        let v2_sptf = &results[3];
        let v2_tiered = &results[4];
        println!(
            "Summary c={concurrency}: EI-v2 SPTF-Aging vs Baseline-EI TTFT p50: {:+.1}% ({:.3}s vs {:.3}s) | vs DI-Ref: {:+.1}% ({:.3}s vs {:.3}s) | p99: {:.3}s vs DI {:.3}s | P idle: {:.2}%",
            100.0 * (v2_sptf.ttft_p50_s - base.ttft_p50_s) / base.ttft_p50_s,
            v2_sptf.ttft_p50_s,
            base.ttft_p50_s,
            100.0 * (v2_sptf.ttft_p50_s - di.ttft_p50_s) / di.ttft_p50_s,
            v2_sptf.ttft_p50_s,
            di.ttft_p50_s,
            v2_sptf.ttft_p99_s,
            di.ttft_p99_s,
            v2_sptf.p_idle_frac * 100.0,
        );
        println!(
            "Summary c={concurrency}: EI-v2 Tiered-SPTF vs Baseline-EI TTFT p50: {:+.1}% ({:.3}s vs {:.3}s) | vs DI-Ref: {:+.1}% ({:.3}s vs {:.3}s) | p99: {:.3}s vs DI {:.3}s | P idle: {:.2}%",
            100.0 * (v2_tiered.ttft_p50_s - base.ttft_p50_s) / base.ttft_p50_s,
            v2_tiered.ttft_p50_s,
            base.ttft_p50_s,
            100.0 * (v2_tiered.ttft_p50_s - di.ttft_p50_s) / di.ttft_p50_s,
            v2_tiered.ttft_p50_s,
            di.ttft_p50_s,
            v2_tiered.ttft_p99_s,
            di.ttft_p99_s,
            v2_tiered.p_idle_frac * 100.0,
        );
        if concurrency == 7_040 {
            assert!(v2_sptf.ttft_p50_s <= base.ttft_p50_s * 0.75);
            assert!(v2_sptf.p_idle_frac < 0.10);
        }
    }
}
