"""Finished decode requests release their KV at the loop's next flush, a budget per pass
(SGLANG_FINISH_RELEASE_TOKENS_PER_PASS).

A finished request's release (``release_kv_cache``) checkpoints its prompt into the radix tree: the insert, its KV
events, the write-through backup of the new nodes (host allocation, and host-tier eviction when the tier is full),
then the frees. A decode rank that imports whole prompts (symmetric P/D, ``retain``) checkpoints ~100 K tokens per
finished request, several ms on the scheduler thread. Result processing runs it right after the wait for the
forward and before the next launch, so that launch slips. The DP-attention ranks run in lockstep, so every rank
then waits for the late one at the next Mega MoE.

With the budget set and the deferred write submit (6h) active, result processing queues the finished request
instead. Each flush, right after a launch while the GPU runs the forward the next result processing waits for,
releases the oldest queued requests: at most the budget in prompt tokens, at least one request. A backlog above
BACKLOG_PASSES budgets goes at once. The writes these releases queue are held for the next flush, which submits
them with its other writes.

A queued request keeps its pages, its tree locks and its request row until its release, one pass or more after
result processing would have released them. The batches formed after its finish do not contain it, so meanwhile
only the forward already in flight at its finish reads them, as before. The scheduler is not idle while requests
are queued, so there is no idle leak check or cache flush in between.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Callable, Deque, Optional, Tuple

from decoupled_engine.srt.environ import envs
from decoupled_engine.srt.mem_cache.common import release_kv_cache

# A backlog above this many budgets is released at once (the write pacer's rule).
BACKLOG_PASSES = 16


def release_tokens(req: Any) -> int:
    """The prompt tokens a finished request's checkpoint inserts (its cost), as far as known before the walk:
    the published prompt (the frozen prompt of a PD decode-radix request, else what it owns) past its protected
    prefix; at least 1."""
    up_to = getattr(req, "decode_radix_cache_frozen_prompt_len", None)
    if up_to is None:
        up_to = req.owned_kv_len()
    return max(1, up_to - (getattr(req.kv, "cache_protected_len", 0) or 0))


class FinishReleaseQueue:
    """The finished requests of one scheduler whose release waits for the loop's next flush."""

    def __init__(
        self,
        tree_cache: Any,
        allocator: Any,
        tokens_per_pass: int,
        release: Callable[..., None] = release_kv_cache,
        max_per_pass: int = 0,
    ):
        self.tree_cache = tree_cache
        self.allocator = allocator
        self.tokens_per_pass = tokens_per_pass
        self.backlog_tokens = BACKLOG_PASSES * tokens_per_pass
        self._release = release
        # SGLANG_OPT_FINISH_RELEASE_MAX_PER_PASS (0 = legacy unbounded over-backlog drain).
        self.max_per_pass = max(0, int(max_per_pass))
        # Set by the loop whose flush releases (DeferredWriteSubmit.for_loop); until then defer() refuses.
        self.enabled = False
        # (request, checkpoint, prompt tokens, release() calls when it was queued)
        self._queue: Deque[Tuple[Any, bool, int, int]] = deque()
        self.pending_tokens = 0
        # Calls of release() (flushes with requests queued), and how many of them a request may be passed over by
        # an ``overdue_only`` call (SGLANG_FLUSH_SLACK_MAX_HOLD; set by the loop).
        self.flushes = 0
        self.max_hold = 0

    @classmethod
    def from_env(cls, scheduler: Any) -> Optional[FinishReleaseQueue]:
        """None when off, or for a scheduler whose finish needs its release at once: a mamba tree (the
        lazy checkpoint state), HiSparse (its coordinator's finish), MLX overlap, KV session retention."""
        tokens = envs.SGLANG_FINISH_RELEASE_TOKENS_PER_PASS.get()
        if tokens <= 0:
            return None
        tree = getattr(scheduler, "tree_cache", None)
        if tree is None or tree.supports_mamba():
            return None
        if getattr(scheduler, "enable_hisparse", False) or getattr(scheduler, "enable_overlap_mlx", False):
            return None
        from decoupled_engine.srt.runtime_context import get_memory

        if get_memory().enable_kv_session_retention:
            return None
        return cls(
            tree,
            scheduler.token_to_kv_pool_allocator,
            tokens,
            max_per_pass=envs.SGLANG_OPT_FINISH_RELEASE_MAX_PER_PASS.get(),
        )

    def __len__(self) -> int:
        return len(self._queue)

    def defer(self, req: Any, checkpoint: bool) -> bool:
        """Queue a finished request's release (``release_kv_cache(req, ..., checkpoint=checkpoint)``) for the next
        flush. False, and nothing queued, when not enabled or the request belongs to a session: release it now."""
        if not self.enabled or getattr(req, "session", None) is not None:
            return False
        tokens = release_tokens(req)
        self._queue.append((req, checkpoint, tokens, self.flushes))
        self.pending_tokens += tokens
        return True

    def release(
        self,
        limit: Optional[int] = None,
        *,
        overdue_only: bool = False,
        may_continue: Optional[Callable[[], bool]] = None,
    ) -> int:
        """Release the oldest queued requests: the budget in prompt tokens (at least one request), or all of them
        when the backlog is above its bound (bounded when ``max_per_pass > 0``). ``limit``: only the first
        ``limit`` are eligible (a flush after an early result releases what was queued before its launch, as on a
        rank that processes that result after it). ``overdue_only`` (a flush without slack): only the requests
        passed over by ``max_hold`` such calls already, unless the backlog is above its bound. ``may_continue``:
        optional budget/slack probe checked before releasing a 2nd+ request. Returns how many were released."""
        self.flushes += 1
        queue = self._queue
        eligible = len(queue) if limit is None else min(limit, len(queue))
        over_backlog = self.pending_tokens > self.backlog_tokens
        if overdue_only and not over_backlog:
            overdue = 0
            while overdue < eligible and self.flushes - queue[overdue][3] > self.max_hold:
                overdue += 1
            eligible = overdue
        if eligible == 0:
            return 0
        if self.max_per_pass > 0:
            if over_backlog:
                # Drain backlog smoothly (at most max(2, max_per_pass) reqs/pass)
                # instead of dumping 10+ reqs synchronously and stalling 24 ranks.
                eligible = min(eligible, max(2, self.max_per_pass))
                budget = math.inf
            elif overdue_only:
                # Rank is already behind GPU: release at most 1 overdue req/pass.
                eligible = min(eligible, 1)
                budget = self.tokens_per_pass
            else:
                eligible = min(eligible, self.max_per_pass)
                budget = self.tokens_per_pass
        else:
            budget = math.inf if over_backlog else self.tokens_per_pass
        released = spent = 0
        self.allocator.free_group_begin()
        try:
            while released < eligible:
                req, checkpoint, tokens, _ = queue[0]
                if released and spent + tokens > budget:
                    break
                if (
                    released
                    and self.max_per_pass > 0
                    and not over_backlog
                    and may_continue is not None
                    and not may_continue()
                ):
                    break
                queue.popleft()
                self.pending_tokens -= tokens
                self._release(req, self.tree_cache, checkpoint=checkpoint)
                spent += tokens
                released += 1
        finally:
            self.allocator.free_group_end()
        return released
