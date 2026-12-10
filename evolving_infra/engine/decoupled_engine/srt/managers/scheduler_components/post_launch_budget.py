"""SGLANG_POST_LAUNCH_BUDGET_MS: one time budget per pass for the deferrable
host work that runs right after a launch in the overlap loop.

Why. After a launch the loop runs the import walk
(``SymmetricAdmitAfterLaunch.after_launch``), then the deferred write
submit's flush: the held writes' submit, the pacing pump, the host-tier
top-up and the finish releases. Each of them fits the forward's shadow, but on
a rank that gets several in one pass they add up past it, and the rank
launches its next step late; with DP attention the other ranks wait for it at
the next Mega MoE. SGLANG_FLUSH_SLACK_MAX_HOLD (``forward_in_flight``) stops
them only once the rank is already behind its GPU, not while they pile up.

What. The deferred write submit owns the budget (``DeferredWriteSubmit``:
``arm`` at ``mark_pre_launch``, ``disarm`` at ``hold``); the walk finds it on
the scheduler (``post_launch_budget``). Between a launch and its WAR barrier a
deferrable item starts only while the forward the loop processes next still
runs, and then if either:

- the time since the window opened (the walk or the flush after the launch,
  whichever comes first) plus the item's running cost estimate fits in the
  budget;
- or, for an item larger than what is left, at most half of the budget is
  used so far: it runs nearly alone, and nothing large follows it.

The walk's admissions past its per-pass cap must fit.

A refused item waits within its own bound: an import at most ``max_hold``
passes, a finished request at most ``max_hold`` flushes, the pump runs anyway
above its backlog bound, the top-up skips. A pass without a launch runs
everything, as before. The held writes' submit is not deferrable, but its time
counts.

Rank-local (attention TP 1), as SGLANG_FLUSH_SLACK_MAX_HOLD, whose probe and
hold it uses.
"""

from __future__ import annotations

import collections
import time
from typing import Callable, Dict, Optional

# The cost estimates: an exponential moving average of each item's duration
# (per admission for the walk).
EWMA_WEIGHT = 0.25
# An item larger than what is left of the budget still starts while at most
# this share of the budget is used (it then runs nearly alone).
LONE_SHARE = 0.5


class PostLaunchBudget:
    def __init__(
        self,
        budget_ms: float,
        probe: Callable[[], bool],
        max_hold: int,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.budget_s = float(budget_ms) / 1e3
        self.probe = probe
        self.max_hold = int(max_hold)
        self.clock = clock
        self.estimate_s: Dict[str, float] = {}
        self.stats = collections.Counter()
        self._armed = False
        self._opened_at: Optional[float] = None

    # -- the pass window -------------------------------------------------
    def arm(self) -> None:
        """Right before a launch: the next items run after it."""
        self._armed = True
        self._opened_at = None

    def open(self) -> None:
        """At the first post-launch step (the walk, else the flush): the
        budget's time counts from here."""
        if self._armed and self._opened_at is None:
            self._opened_at = self.clock()

    def disarm(self) -> None:
        """At the hold after the WAR barrier: the window is over."""
        self._armed = False
        self._opened_at = None

    # -- items -----------------------------------------------------------
    def allows(self, item: str, again: bool = False) -> bool:
        """Whether a deferrable ``item`` may start now. ``again``: one more
        unit of an item already running in this pass (the walk's admissions
        past the per-pass cap), which must fit in what is left."""
        if not self._armed:
            return True  # no launch before it (an idle or paused pass)
        self.open()
        if not self.probe():
            self.stats["behind"] += 1
            return False
        spent = self.clock() - self._opened_at
        if spent + self.estimate_s.get(item, 0.0) <= self.budget_s:
            return True
        if not again and spent <= self.budget_s * LONE_SHARE:
            # Larger than what is left, but little of the window is used: it
            # runs, and nothing large follows it.
            return True
        self.stats["over_budget"] += 1
        return False

    def ran(self, item: str, seconds: float, units: int = 1) -> None:
        """``item`` ran ``units`` times (the walk: admissions) in ``seconds``."""
        if units <= 0:
            return
        self.stats[item] += units
        per = seconds / units
        prev = self.estimate_s.get(item)
        self.estimate_s[item] = per if prev is None else prev + EWMA_WEIGHT * (per - prev)

    def stats_text(self) -> str:
        est = " ".join(f"{k}_est_ms={v * 1e3:.2f}" for k, v in sorted(self.estimate_s.items()))
        return (
            f"budget_ms={self.budget_s * 1e3:g} behind={self.stats['behind']} "
            f"over_budget={self.stats['over_budget']} {est}"
        ).rstrip()
