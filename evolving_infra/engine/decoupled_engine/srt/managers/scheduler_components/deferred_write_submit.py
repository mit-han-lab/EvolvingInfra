"""6h (SGLANG_PREFILL_DEFER_WRITE_SUBMIT) outside the PD prefill loop: the
aggregated overlap loop (``Scheduler.event_loop_overlap``, colocated and
symmetric P/D SYMMETRIC) and the PD decode overlap loop
(``event_loop_overlap_disagg_decode``).

With ``--hicache-io-backend direct`` and the ``page_first_direct`` layout
(forced by SGLANG_DSA_HOST_DEDUP_FANOUT=ce_peer), every HiCache write-through
reads its device indices with a blocking ``.cpu()`` on the scheduler thread
(``HiCacheController.move_indices``, COST "move_indices_d2h"). That read waits
for everything queued on ``schedule_stream``. These loops process the previous
result right after ``_apply_war_barrier``, and admission (chunk-boundary stash,
PREBUILT insert of imports, export release) runs before the next launch, so
each such read waited for the forward in flight, and the next launch slipped
behind it. The ``kernel`` IO backend moves the host indices to the GPU instead
and never blocks.

As in the PD prefill loop (prefill.py, 6h), a write queued while held keeps its
host pages, tree commit and write-through lock (taken in ``write()``), and is
submitted at the loop's next flush point: right after the next launch, before
that launch's barrier. ``start_writing`` records the copy's start event on
``schedule_stream`` there, after the same barrier an inline submission would
have followed, so the D2H stream order is unchanged. The index read now waits
only for the forward whose result the loop processes next, which that
processing waits for anyway. An iteration that launches nothing submits
before its result processing and right after it, never inside it.

Gate and eligibility are 6h's: on with SGLANG_PREFILL_DEFER_WRITE_SUBMIT or
the SGLANG_PREFILL_UNSERIALIZE_LOOP umbrella; off under the write_back policy
(eviction waits synchronously for its own acks) and DSv4 window residency (it
drains spill acks from ack_write_queue). Off, every method is a no-op.

Write-through pacing, at the same flush point (each flush, right after a
launch, while the GPU still runs the forward the next result processing waits
for):
- SGLANG_HICACHE_WRITE_PACE_BYTES: the controller cuts each merged write into
  page-aligned slices (cache_controller.WritePacer) and every flush submits at
  most that many bytes of them, in order; a write is acked after its last
  slice. Without it a finished request's whole-prompt backup is one SM copy of
  tens of ms on the D2H stream, which slows that rank's forward while the DP
  ranks run in lockstep.
- SGLANG_HICACHE_HOST_HEADROOM_TOKENS: every flush evicts host-tier LRU nodes
  toward that many free host tokens, at most
  SGLANG_HICACHE_HOST_HEADROOM_TOKENS_PER_PASS a flush
  (UnifiedRadixCache.top_up_host_headroom), so a finish's backup seldom evicts
  the host tier inside its insert, on the scheduler thread, after the wait.
- SGLANG_FINISH_RELEASE_TOKENS_PER_PASS: finished decode requests are
  released here (tree checkpoint, write-through backup, frees), at most that
  many prompt tokens of them a flush, after the top-up
  (finish_release_queue.py). Their writes are held for the next flush.
- SGLANG_FLUSH_SLACK_MAX_HOLD (overlap loop, attention TP 1): after a launch,
  the three above run only while the forward the loop processes next still
  runs (``forward_in_flight``: its result's copy_done event has not passed),
  i.e. while this rank is ahead of its GPU. A rank behind it skips them, so they
  do not delay its next launch: the pump unless the backlog is above its
  bound, the top-up, and the releases of requests passed over fewer than that
  many times.
"""

from __future__ import annotations

import functools
import logging
import time
from collections import Counter
from typing import Any, Callable, Optional

from decoupled_engine.srt.managers.scheduler_components.phase_timers import phase
from decoupled_engine.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)

# Per loop, cumulative: flush points that submitted held writes, the writes
# they submitted, and the time start_writing took there (sum / max, in us;
# the index D2H wait now sits in it). TP0 logs one line per LOG_PERIOD_S:
#   DWS_STATS loop=<overlap|decode> flushes=.. writes=.. flush_us=.. flush_us_max=..
#     early_result_held=.. (writes kept for the next flush after a reorder)
STATS: Counter = Counter()
LOG_PERIOD_S = 60.0
LOG_TAG = "DWS_STATS"


def write_controller_for_deferral(tree_cache: Any) -> Optional[Any]:
    """The tree cache's HiCache controller when 6h may hold its writes, else
    None (same conditions as the PD prefill loop's 6h)."""
    cc = getattr(tree_cache, "cache_controller", None)
    if cc is None:
        return None
    # write_back waits synchronously for its own acks during eviction.
    if getattr(cc, "write_policy", None) == "write_back":
        return None
    # DSv4 window residency drains spill acks from ack_write_queue.
    if getattr(tree_cache, "_swa_window", False):
        return None
    return cc


def forward_in_flight(scheduler: Any) -> bool:
    """Whether the forward whose result the overlap loop processes next is
    still running: at a flush right after a launch, the previous batch's
    result (the last one queued) has not reached its copy_done event yet. A
    result without the event counts as running."""
    queue = getattr(scheduler, "result_queue", None)
    if not queue:
        return False
    done = getattr(queue[-1][1], "copy_done", None)
    return done is None or not done.query()


class DeferredWriteSubmit:
    """Holds a loop's write-through submissions between its flush points.

    ``hold()`` right after each ``_apply_war_barrier`` (and before an idle
    iteration's result processing); ``mark_pre_launch()`` right before each
    launch's gate-pending reorder; ``flush()`` right after each launch,
    before its barrier (and before / after an idle iteration's result
    processing, and before a paused iteration's ``continue``)."""

    def __init__(
        self,
        cc: Any = None,
        loop: str = "",
        tp_rank: int = 0,
        lockstep: Any = None,
        tree: Any = None,
        host_headroom: int = 0,
        host_headroom_per_pass: int = 0,
        finish_releases: Any = None,
        slack_probe: Optional[Callable[[], bool]] = None,
        budget: Any = None,
        kv_events_publisher: Any = None,
    ):
        from decoupled_engine.srt.managers.scheduler_components.m2_lockstep_stats import (
            LockstepStats,
        )

        self.cc = cc
        self.loop = loop
        self.tp_rank = tp_rank
        # Host-tier headroom kept by every flush (0: off); tree: the cache
        # whose top_up_host_headroom() evicts toward it.
        self.tree = tree
        self.host_headroom = host_headroom if (tree is not None and cc is not None) else 0
        self.host_headroom_per_pass = host_headroom_per_pass
        self._last_log = time.monotonic()
        # M2_LOCKSTEP hazard counters; .fix = SGLANG_M2_WRITE_MERGE_LOCKSTEP.
        self.lockstep = lockstep if lockstep is not None else LockstepStats()
        # Set by mark_pre_launch(), consumed by the next flush(): the writes
        # queued before the launch block.
        self._pre_launch_writes: Optional[int] = None
        # FinishReleaseQueue (or None) and, like _pre_launch_writes, the
        # finished requests queued before the launch block.
        self.finish_releases = finish_releases
        self._pre_launch_finishes: Optional[int] = None
        self._pre_launch_armed: bool = False
        # SGLANG_FLUSH_SLACK_MAX_HOLD: True while the forward the loop processes
        # next still runs (forward_in_flight). None: the optional work always runs.
        self.slack_probe = slack_probe
        # SGLANG_POST_LAUNCH_BUDGET_MS: PostLaunchBudget (post_launch_budget.py)
        # or None; with it, the optional work also fits a per-pass time budget.
        self.budget = budget
        # Immediate post-shadow KV-event publication so deferred export/finish
        # releases become visible to the router while the GPU forward is still
        # running (eliminating both pre-launch poll_released stalls and the
        # extra-pass KV-event delay).
        self.kv_events_publisher = kv_events_publisher

    @classmethod
    def for_loop(cls, scheduler: Any, loop: str) -> DeferredWriteSubmit:
        """Resolve once at loop start; an inert instance when off."""
        from decoupled_engine.srt.disaggregation.prefill_loop_unserialize import (
            PrefillUnserializeConfig,
        )

        if not PrefillUnserializeConfig.from_env().defer_write_submit:
            return cls()
        tree_raw = getattr(scheduler, "tree_cache", None)
        cc = write_controller_for_deferral(tree_raw)
        finish_releases = getattr(
            getattr(scheduler, "batch_result_processor", None), "finish_releases", None
        )
        has_external_linker = getattr(tree_raw, "linker", None) is not None
        if cc is None and not (finish_releases is not None and has_external_linker):
            return cls()
        try:
            tp_rank = get_parallel().tp_rank
        except (RuntimeError, ValueError):
            # CPU stand-ins publish no runtime context: the old tolerant read.
            tp_rank = getattr(getattr(scheduler, "ps", None), "tp_rank", 0)
        if tp_rank == 0:
            if cc is not None:
                logger.info(
                    "%s loop=%s on (6h deferred write submit; io_backend=%s layout=%s)",
                    LOG_TAG,
                    loop,
                    getattr(cc, "io_backend", None),
                    getattr(getattr(cc, "mem_pool_host", None), "layout", None),
                )
            else:
                logger.info(
                    "%s loop=%s on (external-linker shadow finish release + immediate KV events)",
                    LOG_TAG,
                    loop,
                )
        from decoupled_engine.srt.environ import envs
        from decoupled_engine.srt.managers.scheduler_components.m2_lockstep_stats import (
            LockstepStats,
        )

        pace_bytes = envs.SGLANG_HICACHE_WRITE_PACE_BYTES.get() if cc is not None else 0
        if cc is None or not hasattr(cc, "enable_write_pacing"):
            pace_bytes = 0
        if pace_bytes > 0 and getattr(cc, "write_pacer", None) is None:
            # Only this loop pumps the pacer (flush), so only it turns it on.
            cc.enable_write_pacing(
                pace_bytes, envs.SGLANG_HICACHE_WRITE_PACE_BACKLOG_BYTES.get()
            )
        tree = tree_raw if cc is not None else None
        if not hasattr(tree, "top_up_host_headroom"):
            tree = None
        # Only a loop with this flush releases them, so only it turns it on.
        if finish_releases is not None:
            finish_releases.enabled = True
            if tp_rank == 0:
                logger.info(
                    "%s loop=%s finished requests released at the next flush: %d prompt tokens per flush",
                    LOG_TAG,
                    loop,
                    finish_releases.tokens_per_pass,
                )
        slack_probe = None
        max_hold = envs.SGLANG_FLUSH_SLACK_MAX_HOLD.get()
        if max_hold > 0 and loop == "overlap":
            try:
                attn_tp_size = get_parallel().attn_tp_size
            except (AttributeError, RuntimeError, ValueError):
                attn_tp_size = 1
            if attn_tp_size != 1:
                # Rank-local: TP ranks would release and submit different work.
                logger.warning(
                    "%s loop=%s SGLANG_FLUSH_SLACK_MAX_HOLD off: needs attention TP 1 (it is %d)",
                    LOG_TAG,
                    loop,
                    attn_tp_size,
                )
            else:
                slack_probe = functools.partial(forward_in_flight, scheduler)
                if finish_releases is not None:
                    finish_releases.max_hold = max_hold
                if tp_rank == 0:
                    logger.info(
                        "%s loop=%s optional flush work only while the forward in flight runs; "
                        "a finished request waits at most %d flushes",
                        LOG_TAG,
                        loop,
                        max_hold,
                    )
        budget = None
        budget_ms = envs.SGLANG_POST_LAUNCH_BUDGET_MS.get()
        if budget_ms > 0 and slack_probe is not None:
            from decoupled_engine.srt.managers.scheduler_components.post_launch_budget import (
                PostLaunchBudget,
            )

            budget = PostLaunchBudget(budget_ms, slack_probe, max_hold)
            # The import walk after the launch (admit_after_launch.py) uses it too.
            scheduler.post_launch_budget = budget
            if tp_rank == 0:
                logger.info(
                    "%s loop=%s post-launch work within %g ms a pass (a larger item "
                    "nearly alone); an import waits at most %d passes",
                    LOG_TAG,
                    loop,
                    budget_ms,
                    max_hold,
                )
        elif budget_ms > 0:
            logger.warning(
                "%s loop=%s SGLANG_POST_LAUNCH_BUDGET_MS off: needs SGLANG_FLUSH_SLACK_MAX_HOLD "
                "(overlap loop, attention TP 1)",
                LOG_TAG,
                loop,
            )
        if tp_rank == 0 and (pace_bytes > 0 or envs.SGLANG_HICACHE_HOST_HEADROOM_TOKENS.get() > 0):
            logger.info(
                "%s loop=%s write pacing: %d bytes per flush; host headroom: %d tokens, %d per flush",
                LOG_TAG,
                loop,
                pace_bytes,
                envs.SGLANG_HICACHE_HOST_HEADROOM_TOKENS.get() if tree is not None else 0,
                envs.SGLANG_HICACHE_HOST_HEADROOM_TOKENS_PER_PASS.get(),
            )
        return cls(
            cc,
            loop,
            tp_rank,
            LockstepStats.for_scheduler(scheduler, loop),
            tree=tree,
            host_headroom=envs.SGLANG_HICACHE_HOST_HEADROOM_TOKENS.get(),
            host_headroom_per_pass=envs.SGLANG_HICACHE_HOST_HEADROOM_TOKENS_PER_PASS.get(),
            finish_releases=finish_releases,
            slack_probe=slack_probe,
            budget=budget,
            kv_events_publisher=getattr(scheduler, "kv_events_publisher", None),
        )

    @property
    def active(self) -> bool:
        return self.cc is not None or self.finish_releases is not None

    def hold(self) -> None:
        """Hold write-through submissions until the next flush()."""
        if self.cc is not None:
            self.cc.defer_start_writing = True
        if self.budget is not None:
            # The post-launch window ends at the WAR barrier.
            self.budget.disarm()

    def mark_pre_launch(self) -> None:
        """Right before the launch block's gate-pending reorder
        (GatePendingReorder.before_launch): hold write-throughs and remember
        how many are queued. The reorder is decided per rank. A rank that
        processes the previous result before the launch passes
        ``after_early_result`` to the next flush(), which then submits only
        the writes queued before that processing. The result's writes wait
        for the flush after, as on a rank that processes the result after the
        launch. Each flush merges its writes into one op with one write ack,
        and writing_check settles acks by a MIN-reduced count, so every rank
        must merge the same writes.
        SGLANG_M2_WRITE_MERGE_LOCKSTEP=0: only remember (the old merge)."""
        cc = self.cc
        if cc is None and self.finish_releases is None:
            return
        self._pre_launch_armed = True
        if cc is not None:
            if self.lockstep.fix:
                cc.defer_start_writing = True
            self._pre_launch_writes = len(cc.write_queue)
        if self.finish_releases is not None:
            self._pre_launch_finishes = len(self.finish_releases)
        if self.budget is not None:
            self.budget.arm()
        self.lockstep.mark()

    def flush(self, after_early_result: bool = False) -> None:
        """Stop holding and submit the held writes (merged into one op). With
        ``after_early_result`` (the launch just made followed an early result
        processing), only the writes queued before mark_pre_launch()."""
        cc = self.cc
        if cc is None and self.finish_releases is None:
            return
        if self.budget is not None:
            # The first post-launch step if the loop ran no walk after the launch.
            self.budget.open()
        launched = self._pre_launch_armed
        self._pre_launch_armed = False
        mark, self._pre_launch_writes = self._pre_launch_writes, None
        finish_mark, self._pre_launch_finishes = self._pre_launch_finishes, None
        if cc is not None:
            cc.defer_start_writing = False
            queued = len(cc.write_queue)
            limit = None
            if after_early_result and mark is not None:
                prefix = min(mark, queued)
                if self.lockstep.fix:
                    limit = prefix
                self.lockstep.early_flush(
                    queued, prefix, kept=0 if limit is None else queued - limit
                )
            n = queued if limit is None else limit
            if n:
                STATS[(self.loop, "flushes")] += 1
                STATS[(self.loop, "writes")] += n
                t0 = time.perf_counter()
                # SGLANG_SCHED_PHASE_TIMERS: the held writes' submit (index move
                # + copy launch) as phase write.flush_submit.
                with phase("write.flush_submit"):
                    if limit is None:
                        cc.start_writing()
                    else:
                        cc.start_writing(limit=n)
                us = int((time.perf_counter() - t0) * 1e6)
                STATS[(self.loop, "flush_us")] += us
                key = (self.loop, "flush_us_max")
                STATS[key] = max(STATS[key], us)
            if limit is not None and cc.write_queue:
                # The early result's writes: held for the next flush.
                STATS[(self.loop, "early_result_held")] += len(cc.write_queue)
            # SGLANG_FLUSH_SLACK_MAX_HOLD: after a launch (mark_pre_launch ran), the
            # optional work below runs only while the forward the loop processes
            # next still runs. Otherwise this rank is behind its GPU, and that work
            # would delay its next launch.
            pacer = getattr(cc, "write_pacer", None)
            if pacer is not None:
                # Every flush, new writes or not: this pass's share of the slices.
                # Above the backlog bound the pump sends everything, slack or not.
                if pacer.pending_bytes > pacer.backlog_bytes or self._may_run("pace", launched):
                    t0 = self._clock()
                    with phase("write.pace"):
                        sent = cc.pump_writes()
                    STATS[(self.loop, "paced_bytes")] += sent
                    if sent:
                        self._ran("pace", self._clock() - t0)
                else:
                    STATS[(self.loop, "slack_skips")] += 1
            if self.host_headroom > 0:
                if self._may_run("top_up", launched):
                    t0 = self._clock()
                    with phase("write.host_headroom"):
                        freed = self.tree.top_up_host_headroom(
                            self.host_headroom, self.host_headroom_per_pass
                        )
                    STATS[(self.loop, "headroom_freed")] += freed
                    if freed:
                        self._ran("top_up", self._clock() - t0)
                else:
                    STATS[(self.loop, "slack_skips")] += 1
        if self.finish_releases is not None and len(self.finish_releases):
            # After an early result, what was queued before the launch: every
            # TP rank releases the same requests (and merges the same writes).
            # Without slack, only the requests passed over max_hold times.
            self._release_finishes(
                cc,
                finish_mark if after_early_result else None,
                overdue_only=not self._may_run("release", launched),
            )
        self._maybe_log()

    def _has_slack(self, launched: bool) -> bool:
        """Whether this flush may run optional work: always without the probe
        or without a launch before it (an idle or paused pass), else while the
        forward the loop processes next still runs."""
        return self.slack_probe is None or not launched or self.slack_probe()

    def _may_run(self, item: str, launched: bool) -> bool:
        """SGLANG_POST_LAUNCH_BUDGET_MS: the budget decides (it knows whether
        a launch came before); else the slack probe alone."""
        if self.budget is not None:
            return self.budget.allows(item)
        return self._has_slack(launched)

    def _ran(self, item: str, seconds: float, units: int = 1) -> None:
        if self.budget is not None:
            self.budget.ran(item, seconds, units)

    def _clock(self) -> float:
        """The clock the items are timed with: the budget's when it is on."""
        return self.budget.clock() if self.budget is not None else time.perf_counter()

    def _release_finishes(self, cc: Any, limit: Optional[int], overdue_only: bool = False) -> None:
        """This flush's share of the finished requests' releases. The writes
        their checkpoints queue stay held for the next flush."""
        if cc is not None:
            held, cc.defer_start_writing = cc.defer_start_writing, True
        else:
            held = False
        may_continue = (
            (lambda: self.budget.allows("release", again=True))
            if self.budget is not None
            else None
        )
        try:
            t0 = self._clock()
            with phase("finish.release"):
                if getattr(self.finish_releases, "max_per_pass", 0) > 0:
                    released = self.finish_releases.release(
                        limit, overdue_only=overdue_only, may_continue=may_continue
                    )
                else:
                    released = self.finish_releases.release(
                        limit, overdue_only=overdue_only
                    )
            if released:
                # Immediately flush BlockStored KV events in the GPU forward shadow
                # so the router sees newly checkpointed prefixes without a pass delay.
                if self.kv_events_publisher is not None:
                    self.kv_events_publisher.publish_kv_events(now=True)
                self._ran("release", self._clock() - t0)
            STATS[(self.loop, "finish_releases")] += released
            if overdue_only and not released:
                STATS[(self.loop, "slack_skips")] += 1
        finally:
            if cc is not None:
                cc.defer_start_writing = held

    def stats_line(self) -> str:
        fields = (
            "flushes",
            "writes",
            "flush_us",
            "flush_us_max",
            "early_result_held",
            "paced_bytes",
            "headroom_freed",
            "finish_releases",
            "slack_skips",
        )
        line = f"{LOG_TAG} loop={self.loop} " + " ".join(
            f"{f}={STATS[(self.loop, f)]}" for f in fields
        )
        if self.budget is not None:
            line += " " + self.budget.stats_text()
        return line

    def _maybe_log(self) -> None:
        now = time.monotonic()
        if now - self._last_log < LOG_PERIOD_S:
            return
        self._last_log = now
        if self.tp_rank == 0:
            logger.info(self.stats_line())
