"""HiCache write-through copies paced over several flushes (SGLANG_HICACHE_WRITE_PACE_BYTES).

HiCacheController.start_writing hands each merged write's transfers to a WritePacer when the deferred write submit
turned pacing on (scheduler_components/deferred_write_submit.py); every flush pumps it once.
"""

from __future__ import annotations

import collections
import math
from typing import Any, Callable, Optional

from decoupled_engine.srt.mem_cache.l2_transfer import L2Transfer


def _transfer_row_layout(transfer: L2Transfer) -> Optional[tuple[int, int]]:
    """(tokens per page row, bytes per token over all layers) of a transfer's
    host pool, for the DSv4 paged pools whose rows are slot_page_size tokens of
    item_bytes per layer; None for a pool the pacer does not slice."""
    pool = transfer.host_pool
    rows = getattr(pool, "slot_page_size", None)
    item_bytes = getattr(pool, "item_bytes", None)
    layers = getattr(pool, "layer_num", None)
    if not rows or not item_bytes or not layers:
        return None
    return int(rows), max(1, int(item_bytes) * int(layers) // int(rows))


def _transfer_bytes(transfer: L2Transfer) -> int:
    layout = _transfer_row_layout(transfer)
    if layout is None:
        return 0
    return int(transfer.device_indices.numel()) * layout[1]


def slice_transfer(transfer: L2Transfer, slice_bytes: int) -> list[L2Transfer]:
    """A write transfer cut into consecutive page-aligned pieces of at most
    ``slice_bytes`` (at least one page row each). Host and device indices are
    cut at the same positions; together the pieces cover every index once, in
    order. A transfer the pacer cannot cut is returned whole."""
    layout = _transfer_row_layout(transfer)
    n = int(transfer.device_indices.numel())
    if (
        layout is None
        or slice_bytes <= 0
        or int(transfer.host_indices.numel()) != n
        or n % layout[0] != 0
    ):
        return [transfer]
    rows, per_token = layout
    step = max(rows, slice_bytes // per_token // rows * rows)
    if step >= n:
        return [transfer]
    return [
        transfer._replace(
            host_indices=transfer.host_indices[i : i + step],
            device_indices=transfer.device_indices[i : i + step],
        )
        for i in range(0, n, step)
    ]


class _PacedWrite:
    __slots__ = ("meta", "slices", "sm_copy", "first", "last", "bytes")

    def __init__(self, meta: dict, slices: list, sm_copy: bool) -> None:
        self.meta = meta
        self.slices = collections.deque(slices)
        self.sm_copy = sm_copy
        self.first = None
        self.last = None
        self.bytes = sum(b for _, b in slices)


class WritePacer:
    """Write-through copies over several flushes.

    A finished request's write-through is one merged op of a whole prompt's
    KV, tens of MB, copied by a few SM blocks on the D2H stream for tens of
    ms. On a decode worker with DP attention, the forward of the rank running
    that copy slows down, and the 24-rank lockstep waits for it. The pacer
    cuts each op's transfers into page-aligned slices, and every pump()
    (one per flush, right after a launch) submits them in op order, at most
    ``bytes_per_pass`` a pump and at least one slice. An op's ack goes into the
    controller's ack queue with its last slice: all slices run in order on
    the D2H stream, so that slice's finish event covers the op, and the
    op's nodes stay write-pending until then, as before. Above
    ``backlog_bytes`` of unsent slices, a pump sends them all."""

    def __init__(
        self,
        bytes_per_pass: int,
        backlog_bytes: int,
        submit: Callable[[list, bool], Any],
        on_submitted: Callable[[dict, Any, Any], None],
    ) -> None:
        self.bytes_per_pass = int(bytes_per_pass)
        self.backlog_bytes = int(backlog_bytes) or 16 * self.bytes_per_pass
        self._submit = submit
        self._on_submitted = on_submitted
        self._ops: collections.deque = collections.deque()
        self.pending_bytes = 0
        self.stats = collections.Counter()

    def __len__(self) -> int:
        return len(self._ops)

    def enqueue(self, meta: dict, transfers: list, sm_copy: bool) -> None:
        slices = [
            (piece, _transfer_bytes(piece))
            for transfer in transfers
            for piece in slice_transfer(transfer, self.bytes_per_pass)
        ]
        op = _PacedWrite(meta, slices, sm_copy)
        self._ops.append(op)
        self.pending_bytes += op.bytes
        self.stats["ops"] += 1
        self.stats["slices"] += len(slices)

    def pump(self, budget: Optional[float] = None) -> int:
        """Submit queued slices in op order, up to ``budget`` bytes (default:
        the per-pass bytes; all of them above the backlog limit) and at least
        one slice; returns the bytes submitted."""
        if budget is None:
            budget = self.bytes_per_pass
        if self.pending_bytes > self.backlog_bytes:
            budget = math.inf
            self.stats["backlog_drains"] += 1
        sent = 0
        submitted = False
        while self._ops:
            op = self._ops[0]
            batch = []
            while op.slices:
                nbytes = op.slices[0][1]
                if submitted and sent + nbytes > budget:
                    break
                batch.append(op.slices.popleft()[0])
                sent += nbytes
                submitted = True
            if batch or (op.first is None and not op.slices):
                # An op without slices still gets one (empty) submission, so
                # its ack has events, as an unpaced op would.
                completion = self._submit(batch, op.sm_copy)
                if op.first is None:
                    op.first = completion
                op.last = completion
                submitted = True
            if op.slices:
                break
            self._ops.popleft()
            self._on_submitted(op.meta, op.first, op.last)
        self.pending_bytes -= sent
        self.stats["bytes"] += sent
        self.stats["pumps"] += 1
        return sent

    def drain(self) -> int:
        """Submit every queued slice now (blocking write-back)."""
        return self.pump(budget=math.inf)
