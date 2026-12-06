// SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
// SPDX-License-Identifier: Apache-2.0

//! Exact integer `R(block)` reference-count & eviction-eligibility tracker.
//!
//! Decouples logical branch/session block liveness from single-node
//! assumptions by supporting both:
//! * [`RefcountScope::PerHolder`] — tracks exact integer `R(block, holder)` per
//!   worker/DP rank (disaggregated per-node host pools), and
//! * [`RefcountScope::SharedPool`] — aggregates exact integer `R(block)` across
//!   a flat shared CPU L2 pool (`"shared_l2"`), eliminating duplicate-copy
//!   refcount churn on direct-to-GPU pulls.
//!
//! Core invariants:
//! 1. **Exact integer `R` (not 0/1 boolean)**: forks and sub-agents sharing a
//!    prefix increment `R: 1 -> 2 -> ...`; `became_zero` fires ONLY when the
//!    last live branch drops its reference (`R: 1 -> 0`).
//! 2. **`ΔR != 0` suppression**: consecutive appends along an existing branch
//!    on the same holder/phase keep `ΔR == 0` for reused prefix blocks and emit
//!    deltas strictly for newly added blocks (`+1`).
//! 3. **Safe same-phase migration (P2P / D2D)**: in `PerHolder` scope, moving a
//!    branch to a new holder within the same phase retains the old holder's ref
//!    until [`BlockRefTracker::confirm_ready`] confirms the new holder, then
//!    emits [`RefChangeReason::MigrationRelease`] (`-1`). Cross-phase P2D / D2P
//!    retains both phases independently.
//! 4. **Compaction / rewrite**: when `π_old` is not a prefix of `π_new`, the
//!    branch version increments and dropped blocks release immediately
//!    ([`RefChangeReason::CompactionDrop`]).
//! 5. **`R / m(τ)` eviction priority**: [`eviction_priority_score`] ranks
//!    `R == 0` blocks strictly ahead of all `R > 0` blocks (LRU by idle age
//!    `τ`), and ranks `R > 0` blocks by `R / m(τ)` (lowest retention score
//!    evicted first under memory pressure).

use std::collections::{HashMap, HashSet, VecDeque};

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

/// Canonical holder key used when [`RefcountScope::SharedPool`] is enabled.
pub const SHARED_L2_HOLDER: &str = "shared_l2";

/// Bounded history of emitted deltas kept for inspection/draining when no
/// external consumer drains continuously.
const MAX_BUFFERED_EVENTS: usize = 65_536;

/// Where block reference counts are scoped (`--kv-block-refcount-scope`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum RefcountScope {
    /// Track `R(block, holder)` independently per worker / DP rank.
    #[default]
    PerHolder,
    /// Track cluster-wide `R(block)` across a single flat shared CPU L2 pool.
    SharedPool,
}

impl RefcountScope {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::PerHolder => "per-holder",
            Self::SharedPool => "shared-pool",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "per-holder" | "per_holder" | "node" => Some(Self::PerHolder),
            "shared-pool" | "shared_pool" | "shared" => Some(Self::SharedPool),
            _ => None,
        }
    }
}

/// Execution phase of a worker hosting KV blocks for a branch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Phase {
    Prefill,
    Decode,
}

/// Why a block's reference count changed (`ΔR != 0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RefChangeReason {
    /// New block attached to a branch (initial turn, append, or fork).
    BranchAttach,
    /// Block dropped because the branch rewrote/compacted its prefix.
    CompactionDrop,
    /// Old holder released after same-phase (P2P / D2D) migration became READY.
    MigrationRelease,
    /// Branch ended cleanly via END signal.
    BranchEnd,
    /// Worker transitioned from Decode to Prefill (`D -> P` resets Decode refs;
    /// `P -> D` preserves Prefill refs).
    RoleSwitchReset,
}

/// One non-zero block reference-count transition (`delta != 0`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockRefDelta {
    pub block_hash: i64,
    pub holder: String,
    pub delta: i32,
    pub new_refcount: u32,
    /// True iff `new_refcount == 0` (block became eviction-eligible).
    pub became_zero: bool,
    pub reason: RefChangeReason,
}

/// Cumulative tracker statistics for telemetry and tests.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockRefStats {
    pub tracked_branches: usize,
    pub tracked_block_keys: usize,
    pub total_refcount_sum: u64,
    pub deltas_emitted: u64,
    pub zero_events_emitted: u64,
    pub suppressed_zero_deltas: u64,
}

#[derive(Debug, Clone)]
struct PendingMigration {
    phase: Phase,
    old_holder: String,
    target_holder: String,
    version: u64,
    blocks: Vec<i64>,
}

#[derive(Debug, Default)]
struct BranchRecord {
    version: u64,
    prefix: Vec<i64>,
    /// Per-phase active `(holder_key, held_block_set)`.
    by_phase: HashMap<Phase, (String, HashSet<i64>)>,
    /// Unconfirmed same-phase migrations awaiting `confirm_ready`.
    pending_migrations: Vec<PendingMigration>,
    ended: bool,
}

#[derive(Debug, Default)]
struct TrackerState {
    /// Exact integer `R(holder_key, block_hash) > 0`. Entries with `R == 0` are
    /// removed from the map to keep memory strictly proportional to live refs.
    counts: HashMap<(String, i64), u32>,
    /// Global sum `R(block_hash) = sum_h R(h, block_hash)` across holders.
    global_counts: HashMap<i64, u32>,
    branches: HashMap<String, BranchRecord>,
    event_buffer: VecDeque<BlockRefDelta>,
    deltas_emitted: u64,
    zero_events_emitted: u64,
    suppressed_zero_deltas: u64,
}

impl TrackerState {
    fn apply_delta(
        &mut self,
        holder: &str,
        block_hash: i64,
        delta: i32,
        reason: RefChangeReason,
        out: &mut Vec<BlockRefDelta>,
    ) {
        debug_assert!(delta != 0, "apply_delta must only be called for non-zero ΔR");
        let key = (holder.to_string(), block_hash);
        let prev = self.counts.get(&key).copied().unwrap_or(0);
        let next = if delta > 0 {
            prev.saturating_add(delta as u32)
        } else {
            prev.saturating_sub(delta.unsigned_abs())
        };
        if next == prev {
            return;
        }
        if next == 0 {
            self.counts.remove(&key);
        } else {
            self.counts.insert(key, next);
        }

        let g_prev = self.global_counts.get(&block_hash).copied().unwrap_or(0);
        let g_next = if delta > 0 {
            g_prev.saturating_add(delta as u32)
        } else {
            g_prev.saturating_sub(delta.unsigned_abs())
        };
        if g_next == 0 {
            self.global_counts.remove(&block_hash);
        } else {
            self.global_counts.insert(block_hash, g_next);
        }

        let became_zero = next == 0;
        let ev = BlockRefDelta {
            block_hash,
            holder: holder.to_string(),
            delta,
            new_refcount: next,
            became_zero,
            reason,
        };
        self.deltas_emitted += 1;
        if became_zero {
            self.zero_events_emitted += 1;
        }
        if self.event_buffer.len() >= MAX_BUFFERED_EVENTS {
            self.event_buffer.pop_front();
        }
        self.event_buffer.push_back(ev.clone());
        out.push(ev);
    }
}

/// Thread-safe exact integer `R(block)` reference tracker.
#[derive(Debug)]
pub struct BlockRefTracker {
    scope: RefcountScope,
    state: Mutex<TrackerState>,
}

impl BlockRefTracker {
    pub fn new(scope: RefcountScope) -> Self {
        Self {
            scope,
            state: Mutex::new(TrackerState::default()),
        }
    }

    pub fn scope(&self) -> RefcountScope {
        self.scope
    }

    fn effective_holder<'a>(&self, holder: &'a str) -> &'a str {
        match self.scope {
            RefcountScope::PerHolder => holder,
            RefcountScope::SharedPool => SHARED_L2_HOLDER,
        }
    }

    /// Record a request for `branch_id` executing on `holder` in `phase` with
    /// ordered KV block chain `blocks`.
    ///
    /// Returns `(branch_version, deltas)` where every emitted delta has
    /// `delta != 0` (`ΔR == 0` transitions are suppressed).
    pub fn on_request(
        &self,
        branch_id: &str,
        holder: &str,
        phase: Phase,
        blocks: &[i64],
    ) -> (u64, Vec<BlockRefDelta>) {
        let eff_holder = self.effective_holder(holder);
        let mut st = self.state.lock();
        let mut deltas = Vec::new();

        // Deduplicate block hashes preserving order for set ops.
        let mut unique_blocks: Vec<i64> = Vec::with_capacity(blocks.len());
        let mut new_set: HashSet<i64> = HashSet::with_capacity(blocks.len());
        for &b in blocks {
            if new_set.insert(b) {
                unique_blocks.push(b);
            }
        }

        let is_new_branch = !st.branches.contains_key(branch_id);
        let prev_prefix_is_prefix = st
            .branches
            .get(branch_id)
            .is_some_and(|rec| blocks.len() >= rec.prefix.len() && blocks[..rec.prefix.len()] == rec.prefix[..]);

        // Determine whether this is a compaction/rewrite or same-phase migration.
        let (compaction, old_phase_entry) = match st.branches.get(branch_id) {
            Some(rec) => {
                let compact = !rec.prefix.is_empty() && !prev_prefix_is_prefix;
                let prev_phase = rec.by_phase.get(&phase).map(|(h, _)| h.clone());
                (compact, prev_phase)
            }
            None => (false, None),
        };

        let same_phase_migration = old_phase_entry
            .as_deref()
            .is_some_and(|prev_h| prev_h != eff_holder);

        // Compute the new version and collect mutations to apply outside borrow of `branches`.
        let mut to_inc: Vec<(String, i64, RefChangeReason)> = Vec::new();
        let mut to_dec: Vec<(String, i64, RefChangeReason)> = Vec::new();
        let mut suppressed = 0u64;

        let version = {
            let rec = st.branches.entry(branch_id.to_string()).or_default();
            rec.ended = false;
            if is_new_branch {
                rec.version = 1;
            } else if compaction || same_phase_migration {
                rec.version += 1;
            }
            let ver = rec.version;

            if compaction {
                // Compaction/rewrite: drop blocks not in `new_set` from ALL
                // phases of this branch so stale history becomes evictable!
                for (h, held_set) in rec.by_phase.values_mut() {
                    let dropped: Vec<i64> = held_set
                        .iter()
                        .copied()
                        .filter(|b| !new_set.contains(b))
                        .collect();
                    for b in dropped {
                        held_set.remove(&b);
                        to_dec.push((h.clone(), b, RefChangeReason::CompactionDrop));
                    }
                }
            }

            if same_phase_migration {
                // Same-phase migration (P2P or D2D) in PerHolder scope:
                // keep the old holder's refs alive in `pending_migrations` until
                // `confirm_ready` acknowledges the new holder, and attach the
                // full `unique_blocks` to the new holder right now.
                if let Some((old_h, old_set)) = rec.by_phase.remove(&phase) {
                    if !old_set.is_empty() {
                        let mut old_blocks: Vec<i64> = old_set.into_iter().collect();
                        old_blocks.sort_unstable();
                        rec.pending_migrations.push(PendingMigration {
                            phase,
                            old_holder: old_h,
                            target_holder: eff_holder.to_string(),
                            version: ver,
                            blocks: old_blocks,
                        });
                    }
                }
                for &b in &unique_blocks {
                    to_inc.push((eff_holder.to_string(), b, RefChangeReason::BranchAttach));
                }
                rec.by_phase.insert(phase, (eff_holder.to_string(), new_set));
            } else {
                // Same holder in this phase (or first time entering this phase, e.g. P->D):
                // suppress ΔR == 0 for blocks already held on (phase, eff_holder).
                let entry = rec
                    .by_phase
                    .entry(phase)
                    .or_insert_with(|| (eff_holder.to_string(), HashSet::new()));
                for &b in &unique_blocks {
                    if entry.1.insert(b) {
                        to_inc.push((eff_holder.to_string(), b, RefChangeReason::BranchAttach));
                    } else {
                        suppressed += 1;
                    }
                }
            }

            rec.prefix = blocks.to_vec();
            ver
        };

        st.suppressed_zero_deltas += suppressed;
        for (h, b, reason) in to_dec {
            st.apply_delta(&h, b, -1, reason, &mut deltas);
        }
        for (h, b, reason) in to_inc {
            st.apply_delta(&h, b, 1, reason, &mut deltas);
        }
        (version, deltas)
    }

    /// Confirm that `holder` is READY for `(branch_id, version)` after a
    /// same-phase migration (P2P / D2D), releasing all pending old-holder
    /// references up through `version`.
    pub fn confirm_ready(
        &self,
        branch_id: &str,
        version: u64,
        holder: &str,
    ) -> Vec<BlockRefDelta> {
        let eff_holder = self.effective_holder(holder);
        let mut st = self.state.lock();
        let mut to_dec: Vec<(String, i64)> = Vec::new();
        if let Some(rec) = st.branches.get_mut(branch_id) {
            let mut remaining = Vec::new();
            for pending in rec.pending_migrations.drain(..) {
                if pending.version <= version && pending.target_holder == eff_holder {
                    for b in pending.blocks {
                        to_dec.push((pending.old_holder.clone(), b));
                    }
                } else {
                    remaining.push(pending);
                }
            }
            rec.pending_migrations = remaining;
        }
        let mut deltas = Vec::with_capacity(to_dec.len());
        for (old_h, b) in to_dec {
            st.apply_delta(&old_h, b, -1, RefChangeReason::MigrationRelease, &mut deltas);
        }
        deltas
    }

    /// Release all block references held by `branch_id` across all phases and
    /// any pending migrations (`END` lifecycle event).
    pub fn on_branch_end(&self, branch_id: &str) -> Vec<BlockRefDelta> {
        let mut st = self.state.lock();
        let Some(mut rec) = st.branches.remove(branch_id) else {
            return Vec::new();
        };
        rec.ended = true;
        let mut to_dec: Vec<(String, i64)> = Vec::new();
        for (_, (h, blocks)) in rec.by_phase {
            let mut sorted: Vec<i64> = blocks.into_iter().collect();
            sorted.sort_unstable();
            for b in sorted {
                to_dec.push((h.clone(), b));
            }
        }
        for pending in rec.pending_migrations {
            for b in pending.blocks {
                to_dec.push((pending.old_holder.clone(), b));
            }
        }
        let mut deltas = Vec::with_capacity(to_dec.len());
        for (h, b) in to_dec {
            st.apply_delta(&h, b, -1, RefChangeReason::BranchEnd, &mut deltas);
        }
        deltas
    }

    /// Handle a worker role transition (`D -> P` vs `P -> D`):
    /// * `Decode -> Prefill`: releases all `Decode` phase references held by
    ///   `holder` (`RefChangeReason::RoleSwitchReset`) so the converted rank
    ///   reclaims capacity cleanly.
    /// * `Prefill -> Decode`: preserves `Prefill` references (protects host
    ///   prefix KV until the next prefill holder is READY).
    pub fn on_role_switch(
        &self,
        holder: &str,
        from_phase: Phase,
        to_phase: Phase,
    ) -> Vec<BlockRefDelta> {
        if !(from_phase == Phase::Decode && to_phase == Phase::Prefill) {
            return Vec::new();
        }
        if self.scope == RefcountScope::SharedPool {
            // In a flat shared L2 pool, a rank role switch does not discard
            // shared host KV needed by active branches.
            return Vec::new();
        }
        let mut st = self.state.lock();
        let mut to_dec: Vec<(String, i64)> = Vec::new();
        for rec in st.branches.values_mut() {
            if let Some((h, _)) = rec.by_phase.get(&Phase::Decode) {
                if h == holder {
                    if let Some((h, blocks)) = rec.by_phase.remove(&Phase::Decode) {
                        let mut sorted: Vec<i64> = blocks.into_iter().collect();
                        sorted.sort_unstable();
                        for b in sorted {
                            to_dec.push((h.clone(), b));
                        }
                    }
                }
            }
            let mut remaining = Vec::new();
            for pending in rec.pending_migrations.drain(..) {
                if pending.phase == Phase::Decode && pending.old_holder == holder {
                    for b in pending.blocks {
                        to_dec.push((pending.old_holder.clone(), b));
                    }
                } else {
                    remaining.push(pending);
                }
            }
            rec.pending_migrations = remaining;
        }
        let mut deltas = Vec::with_capacity(to_dec.len());
        for (h, b) in to_dec {
            st.apply_delta(&h, b, -1, RefChangeReason::RoleSwitchReset, &mut deltas);
        }
        deltas
    }

    /// Exact integer `R(holder, block_hash)` (0 if unreferenced).
    pub fn refcount(&self, holder: &str, block_hash: i64) -> u32 {
        let eff = self.effective_holder(holder);
        self.state
            .lock()
            .counts
            .get(&(eff.to_string(), block_hash))
            .copied()
            .unwrap_or(0)
    }

    /// Exact integer cluster-wide `R(block_hash)` summed across all holders.
    pub fn total_refcount(&self, block_hash: i64) -> u32 {
        self.state
            .lock()
            .global_counts
            .get(&block_hash)
            .copied()
            .unwrap_or(0)
    }

    /// Current version of `branch_id`, if tracked.
    pub fn branch_version(&self, branch_id: &str) -> Option<u64> {
        self.state.lock().branches.get(branch_id).map(|b| b.version)
    }

    /// Drain buffered non-zero refcount delta events (`ΔR != 0`).
    pub fn drain_events(&self) -> Vec<BlockRefDelta> {
        self.state.lock().event_buffer.drain(..).collect()
    }

    /// Snapshot cumulative counters and live cardinality.
    pub fn stats(&self) -> BlockRefStats {
        let st = self.state.lock();
        BlockRefStats {
            tracked_branches: st.branches.len(),
            tracked_block_keys: st.counts.len(),
            total_refcount_sum: st.counts.values().map(|&v| u64::from(v)).sum(),
            deltas_emitted: st.deltas_emitted,
            zero_events_emitted: st.zero_events_emitted,
            suppressed_zero_deltas: st.suppressed_zero_deltas,
        }
    }
}

/// Retention priority key `(is_live, score)` implementing Hao's `R / m(τ)`
/// eviction ordering:
///
/// * `R == 0` -> `(false, -idle_age_s)`: ALWAYS evicted before any `R > 0`
///   block, ordered by oldest `idle_age_s` first (LRU: smaller key = evict first).
/// * `R > 0`  -> `(true, R as f64 / m_tau.max(1e-6))`: higher `R / m(τ)` means
///   higher expected near-term reuse value, so lower `R / m(τ)` is evicted first
///   under memory pressure.
pub fn eviction_priority_score(refcount: u32, idle_age_s: f64, expected_next_reuse_s: f64) -> (bool, f64) {
    if refcount == 0 {
        (false, -idle_age_s.max(0.0))
    } else {
        let m_tau = expected_next_reuse_s.max(1e-6);
        (true, refcount as f64 / m_tau)
    }
}

/// Total ordering comparator for eviction victim selection (returns `Less`
/// when `a` should be evicted BEFORE `b`).
pub fn cmp_eviction_victim(
    a: (u32, f64, f64),
    b: (u32, f64, f64),
) -> std::cmp::Ordering {
    let ka = eviction_priority_score(a.0, a.1, a.2);
    let kb = eviction_priority_score(b.0, b.1, b.2);
    ka.0.cmp(&kb.0).then_with(|| ka.1.total_cmp(&kb.1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_integer_refcount_for_fork_and_append_suppresses_zero_deltas() {
        let tracker = BlockRefTracker::new(RefcountScope::PerHolder);

        // Turn 1 of branch A on p0: blocks [1, 2, 3].
        let (v1, d1) = tracker.on_request("branch-a", "http://p0", Phase::Prefill, &[1, 2, 3]);
        assert_eq!(v1, 1);
        assert_eq!(d1.len(), 3);
        assert!(d1.iter().all(|d| d.delta == 1 && d.new_refcount == 1 && !d.became_zero));

        // Turn 2 of branch A (consecutive append [1, 2, 3, 4]): ΔR == 0 on [1,2,3] suppressed!
        let (v2, d2) = tracker.on_request("branch-a", "http://p0", Phase::Prefill, &[1, 2, 3, 4]);
        assert_eq!(v2, 1, "append keeps version");
        assert_eq!(d2.len(), 1, "only newly appended block emits ΔR != 0");
        assert_eq!(d2[0].block_hash, 4);
        assert_eq!(d2[0].delta, 1);
        assert_eq!(tracker.stats().suppressed_zero_deltas, 3);

        // Sub-agent fork branch B sharing prefix [1, 2, 3] + new block [5]: R becomes 2!
        let (_, d_fork) = tracker.on_request("branch-b", "http://p0", Phase::Prefill, &[1, 2, 3, 5]);
        assert_eq!(d_fork.len(), 4);
        assert_eq!(tracker.refcount("http://p0", 1), 2);
        assert_eq!(tracker.refcount("http://p0", 2), 2);
        assert_eq!(tracker.refcount("http://p0", 3), 2);
        assert_eq!(tracker.refcount("http://p0", 4), 1);
        assert_eq!(tracker.refcount("http://p0", 5), 1);

        // Branch A ends: [1,2,3] drop 2 -> 1 (NOT zero!), only [4] becomes zero!
        let d_end_a = tracker.on_branch_end("branch-a");
        assert_eq!(d_end_a.len(), 4);
        let zeros_a: Vec<i64> = d_end_a.iter().filter(|d| d.became_zero).map(|d| d.block_hash).collect();
        assert_eq!(zeros_a, vec![4]);
        assert_eq!(tracker.refcount("http://p0", 1), 1);

        // Branch B ends: now [1,2,3,5] ALL become zero!
        let d_end_b = tracker.on_branch_end("branch-b");
        assert!(d_end_b.iter().all(|d| d.became_zero && d.new_refcount == 0));
        assert_eq!(tracker.total_refcount(1), 0);
        assert_eq!(tracker.stats().total_refcount_sum, 0);
    }

    #[test]
    fn compaction_migration_and_role_switch_rules() {
        let tracker = BlockRefTracker::new(RefcountScope::PerHolder);

        // Attach branch on P0 and D0 (cross-phase retains both).
        let (v1, _) = tracker.on_request("b1", "http://p0", Phase::Prefill, &[10, 20, 30]);
        let (v2, _) = tracker.on_request("b1", "http://d0", Phase::Decode, &[10, 20, 30]);
        assert_eq!(v1, 1);
        assert_eq!(v2, 1);
        assert_eq!(tracker.total_refcount(10), 2);

        // Compaction on P0 drops block 20 and 30 across BOTH phases and bumps version.
        let (v3, d_comp) = tracker.on_request("b1", "http://p0", Phase::Prefill, &[10, 99]);
        assert_eq!(v3, 2);
        assert!(d_comp
            .iter()
            .any(|d| d.block_hash == 20 && d.reason == RefChangeReason::CompactionDrop));
        assert_eq!(tracker.total_refcount(20), 0);
        assert_eq!(tracker.total_refcount(30), 0);
        assert_eq!(tracker.refcount("http://p0", 99), 1);

        // Same-phase P2P migration P0 -> P1 holds P0 ref until confirm_ready.
        let (v4, _) = tracker.on_request("b1", "http://p1", Phase::Prefill, &[10, 99]);
        assert_eq!(v4, 3);
        assert_eq!(tracker.refcount("http://p0", 10), 1, "old holder pinned until ready");
        assert_eq!(tracker.refcount("http://p1", 10), 1);

        let d_rel = tracker.confirm_ready("b1", v4, "http://p1");
        assert_eq!(d_rel.len(), 2);
        assert!(d_rel.iter().all(|d| {
            d.holder == "http://p0"
                && d.reason == RefChangeReason::MigrationRelease
                && d.became_zero
        }));
        assert_eq!(tracker.refcount("http://p0", 10), 0);

        // Role switch: P -> D preserves Prefill refs; D -> P resets Decode refs.
        let d_p2d = tracker.on_role_switch("http://p1", Phase::Prefill, Phase::Decode);
        assert!(d_p2d.is_empty());
        assert_eq!(tracker.refcount("http://p1", 10), 1);

        let d_d2p = tracker.on_role_switch("http://d0", Phase::Decode, Phase::Prefill);
        assert_eq!(d_d2p.len(), 1);
        assert_eq!(d_d2p[0].block_hash, 10);
        assert_eq!(d_d2p[0].reason, RefChangeReason::RoleSwitchReset);
        assert_eq!(tracker.refcount("http://d0", 10), 0);
    }

    #[test]
    fn shared_pool_scope_avoids_duplicate_refs_on_direct_gpu_pulls() {
        let tracker = BlockRefTracker::new(RefcountScope::SharedPool);

        // Branch runs on p0, then migrates to p5 pulling directly from shared L2:
        // zero churn on reused blocks [1, 2]!
        let (_, d1) = tracker.on_request("s1", "http://p0", Phase::Prefill, &[1, 2]);
        assert_eq!(d1.len(), 2);
        assert_eq!(d1[0].holder, SHARED_L2_HOLDER);

        let (_, d2) = tracker.on_request("s1", "http://p5", Phase::Prefill, &[1, 2, 3]);
        assert_eq!(d2.len(), 1, "reused blocks in shared L2 emit zero refcount churn");
        assert_eq!(d2[0].block_hash, 3);
        assert_eq!(tracker.refcount("http://p5", 1), 1);
        assert_eq!(tracker.total_refcount(1), 1);
    }

    #[test]
    fn eviction_priority_orders_zero_refs_lru_before_r_over_m_tau() {
        // (R, idle_age_s, expected_next_reuse_s)
        let mut victims = vec![
            ("live_high_val", (2u32, 5.0, 10.0)),  // R/m = 0.20
            ("live_low_val", (1u32, 5.0, 20.0)),   // R/m = 0.05
            ("zero_recent", (0u32, 10.0, 5.0)),    // R=0, age 10s
            ("zero_oldest", (0u32, 120.0, 5.0)),   // R=0, age 120s -> evict FIRST!
        ];
        victims.sort_by(|a, b| cmp_eviction_victim(a.1, b.1));
        let order: Vec<&str> = victims.into_iter().map(|(name, _)| name).collect();
        assert_eq!(
            order,
            vec!["zero_oldest", "zero_recent", "live_low_val", "live_high_val"]
        );
    }
}
