# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: Apache-2.0
"""DP rank of a request on a symmetric P/D worker with DP attention.

Each DP rank of such a worker has its own radix tree and host KV tier, and the
router addresses whole workers. The worker's DP controller places requests:

- A decode leg (``kv_import`` without ``kv_export``) goes to the rank that
  keeps the decode load most even.
  - The DP-attention ranks step together, and every rank's decode graph runs
    at the busiest rank's batch; the slowest rank's attention also sets every
    layer's wait. An even load is therefore a shorter step.
  - The load is two numbers per rank: sequences (running, waiting and
    importing) and their context tokens. A leg goes to the rank where these,
    after the leg, deviate least from their averages, in squared relative
    terms. So short legs go to ranks with few sequences, and long legs to ranks
    with little context. This is the rule of the DeepInfer baseline's decode
    balancer (ei36serve/router.py, after DeepInfer's
    doc/inference_deployment_qa.md).
  - A rank's load is its last snapshot plus the decode legs placed since
    (``update_loads``).
  - The prefill leg's owner sends its publications to the rank of this
    worker's first host that its own DP size names
    (``planes.import_dp_rank``). The decode leg's rank claims the transfer
    there, and that rank passes the publications on (pull/importer.py).
- A leg that names its rank (``routed_dp_rank``) goes to that rank. The
  router names the P leg's rank when its cost function priced the worker's
  ranks one by one (a rank that does not hold the prefix then fetches it from
  the rank that does). The leg is recorded as if this rule had chosen its rank
  (its pages, requests and uncached tokens), so the rule below stays informed
  for the legs the router leaves to it.
- Every other request (prefill legs, local requests) is placed by cache
  affinity:
  1. if the ranks holding the longest prefix of the prompt hold more than
     ``CACHE_THRESHOLD`` of it, the least loaded of them;
  2. else the least-loaded rank.

  Least loaded means fewest requests, then fewest queued uncached tokens,
  then fewest uncached tokens this controller has placed on the rank so far.
  A rank's load comes from its last load snapshot (waiting and running
  requests, ``num_waiting_uncached_tokens``), plus the requests placed since.
  Below saturation every rank often reads idle when a new conversation
  arrives; the placed-work tie-break spreads those conversations over the
  ranks instead of giving them all to the lowest rank id.
  What a rank holds is what this controller sent it: a chained hash per prompt
  page records the ranks that received that page. A conversation's next turn
  therefore returns to the rank that holds its previous turn, while a prefix
  that every rank holds (a shared system prompt) prefers no rank.

  This rule moves no cached prompt off the ranks that hold it: not for more
  requests, a longer queue, or an idle rank. A leg it places carries no pull
  hint, so a moved turn would compute its whole prompt again, and the ranks
  of a DP-attention worker step together, so that work delays every rank.
  Sessions spread over the ranks through their first, uncached prompts.
"""

from __future__ import annotations

import time
from collections import OrderedDict, deque
from typing import Any, Deque, List, Optional, Sequence, Tuple

# A decode leg placed less than this before a rank's snapshot may not be in it
# yet: the leg's way to the rank's scheduler and the scheduler's next intake.
IN_FLIGHT_S = 0.05
# How long the placed decode legs are kept for that check.
RECENT_S = 5.0

# The share of a prompt a rank must hold to win on cache, as the router's
# cache-first default (placement.rs: default_cache_threshold).
CACHE_THRESHOLD = 0.5
# Pages whose ranks are remembered; the least recently placed are dropped
# first. A worker needs the pages of the prompts of the conversations it
# serves: 512 conversations of 134k tokens are 268k pages of 256 tokens.
MAX_PAGES = 1 << 20


def decode_imbalance_delta(seqs: int, ctx: int, tokens: int, seqs_avg: float, ctx_avg: float) -> float:
    """How much a rank's squared relative deviation from the averages grows
    when it takes one decode leg of ``tokens`` context tokens. The other ranks'
    terms do not change, so the rank with the smallest growth keeps the whole
    worker most even."""

    def term(n: float, k: float) -> float:
        return ((n - seqs_avg) / seqs_avg) ** 2 + ((k - ctx_avg) / ctx_avg) ** 2

    return term(seqs + 1, ctx + tokens) - term(seqs, ctx)


class SymmetricDpPlacement:
    """See the module docstring. Not thread-safe: the DP controller's loop owns it."""

    def __init__(self, dp_size: int, page_size: int, max_pages: int = MAX_PAGES) -> None:
        self.dp_size = int(dp_size)
        self.page_size = max(1, int(page_size))
        self.max_pages = int(max_pages)
        # chained page hash -> bit mask of the ranks that received that page
        self._pages: OrderedDict[int, int] = OrderedDict()
        self._reqs = [0] * self.dp_size
        self._queued = [0] * self.dp_size
        self._stamp = [0.0] * self.dp_size
        # Uncached tokens placed on each rank so far: the last key of least loaded.
        self._given = [0] * self.dp_size
        # Decode load per rank: sequences and their context tokens, and the
        # decode legs placed in the last RECENT_S (wall time, context tokens).
        self._seqs = [0] * self.dp_size
        self._ctx = [0] * self.dp_size
        self._recent: List[Deque[Tuple[float, int]]] = [deque() for _ in range(self.dp_size)]

    def update_loads(self, snapshots: Sequence[Any], now: Optional[float] = None) -> None:
        """Take each rank's load from a fresh snapshot: requests and queued
        uncached tokens for prefill legs; for decode legs the sequences
        (running, waiting, importing) and their context tokens, plus the decode
        legs placed after the snapshot or just before it."""
        now = time.time() if now is None else now
        for snap in snapshots:
            rank = int(getattr(snap, "dp_rank", -1))
            if not 0 <= rank < self.dp_size or snap.timestamp == self._stamp[rank]:
                continue
            self._stamp[rank] = snap.timestamp
            self._reqs[rank] = int(snap.num_waiting_reqs) + int(snap.num_running_reqs)
            self._queued[rank] = int(snap.num_waiting_uncached_tokens)
            sym = getattr(snap, "symmetric", None)
            imports = import_tokens = 0
            if sym is not None:
                imports = sym.import_deferred_reqs + sym.import_bound_reqs + sym.import_active_reqs
                import_tokens = sym.import_deferred_tokens + sym.import_bound_tokens + sym.import_active_tokens
            recent = self._recent[rank]
            while recent and recent[0][0] < now - RECENT_S:
                recent.popleft()
            unseen = [tokens for t, tokens in recent if t > snap.timestamp - IN_FLIGHT_S]
            self._seqs[rank] = self._reqs[rank] + imports + len(unseen)
            self._ctx[rank] = int(getattr(snap, "num_context_tokens", 0)) + import_tokens + sum(unseen)

    def decode_rank(self, tokens: int, now: Optional[float] = None, rank: Optional[int] = None) -> int:
        """The rank for a decode leg of ``tokens`` context tokens (module
        docstring), counted on it until its next snapshot; ties go to the rank
        with fewer sequences, then the lower rank. ``rank``: the leg's own
        ``routed_dp_rank``, counted the same way."""
        n = self.dp_size
        seqs_avg = max((sum(self._seqs) + 1) / n, 1e-9)
        ctx_avg = max((sum(self._ctx) + tokens) / n, 1e-9)
        if rank is None:
            rank = min(
                range(n),
                key=lambda r: (
                    round(decode_imbalance_delta(self._seqs[r], self._ctx[r], tokens, seqs_avg, ctx_avg), 12),
                    self._seqs[r],
                    r,
                ),
            )
        self._seqs[rank] += 1
        self._ctx[rank] += tokens
        self._recent[rank].append((time.time() if now is None else now, tokens))
        return rank

    def _page_hashes(self, input_ids: Sequence[int]) -> List[int]:
        out, h, ps = [], 0, self.page_size
        for start in range(0, len(input_ids) - ps + 1, ps):
            h = hash((h, tuple(input_ids[start : start + ps])))
            out.append(h)
        return out

    def held_pages(self, hashes: Sequence[int]) -> List[int]:
        """Per rank: how many leading pages of the prompt it received."""
        held = [0] * self.dp_size
        alive = (1 << self.dp_size) - 1
        for i, h in enumerate(hashes):
            alive &= self._pages.get(h, 0)
            if not alive:
                break
            for rank in range(self.dp_size):
                if alive >> rank & 1:
                    held[rank] = i + 1
        return held

    def _rank(self, held: Sequence[int], prompt_len: int) -> int:
        ranks = range(self.dp_size)

        def least_loaded(candidates) -> int:
            return min(candidates, key=lambda r: (self._reqs[r], self._queued[r], self._given[r], r))

        best = max(held)
        if best > 0 and best * self.page_size > CACHE_THRESHOLD * prompt_len:
            return least_loaded([r for r in ranks if held[r] == best])
        return least_loaded(ranks)

    def place(
        self,
        input_ids: Optional[Sequence[int]],
        kv_export: Any = None,
        kv_import: Any = None,
        rank: Optional[int] = None,
    ) -> int:
        """The rank of one leg (module docstring). ``rank``: the rank the leg
        names (``routed_dp_rank``); it is kept and recorded like a rank this
        rule chose."""
        if rank is not None and not 0 <= rank < self.dp_size:
            raise ValueError(f"routed_dp_rank {rank} is not a rank of this worker ({self.dp_size} ranks)")
        if kv_import is not None and kv_export is None:
            return self.decode_rank(len(input_ids or ()), rank=rank)
        ids = input_ids or ()
        hashes = self._page_hashes(ids)
        held = self.held_pages(hashes)
        if rank is None:
            rank = self._rank(held, len(ids))
        self._reqs[rank] += 1
        new_tokens = max(0, len(ids) - held[rank] * self.page_size)
        self._queued[rank] += new_tokens
        self._given[rank] += new_tokens
        bit = 1 << rank
        for h in hashes:
            self._pages[h] = self._pages.pop(h, 0) | bit
        while len(self._pages) > self.max_pages:
            self._pages.popitem(last=False)
        return rank
