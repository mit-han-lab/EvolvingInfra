"""The DP-attention MLP sync of a decode pass, gathered one pass ahead
(SGLANG_DP_SYNC_AHEAD).

Why. With DP attention every pass starts with a CPU collective over all ranks
(``dp_attn.prepare_mlp_sync_batch_raw``: token counts, graph votes, modes), so
no rank can launch before the slowest rank finished the host work of the
previous pass. Host work comes in bursts on single ranks: an import's prealloc,
a finish's checkpoint and host backup (4-9 ms each). Over 24 ranks almost every
pass has one, and every rank waits for it. In the per-pass scheduler records of
an EP24 decode worker at 1024 concurrent requests, the median rank waits 8.8 ms
per pass for the last one, 70% of it imports and finishes, while the GPU idles.
DeepInfer (``deepinfer/worker/worker.py`` @a679bb8, zero-overhead scheduling)
has no such collective: each rank's host runs ahead of its GPU, so a burst is
absorbed by the work the GPU has queued. This gives EI's ranks that freedom;
no DeepInfer code is used.

What. When a pass is formed, each rank starts gathering the rows of its next
pass right away: an asynchronous all-gather on a dedicated gloo group, which
gloo's own threads run, so the scheduler thread neither waits for it nor hands
the GIL to another Python thread. The next formation takes the gathered rows
instead of syncing. The row is an upper bound of the next batch: this pass's
requests plus the imports ready to merge (``dp_attn.sync_ahead_row``).
Finishes and retractions only shrink a batch, and the next pass merges no more
than its row allows. Decode passes pad every rank to the group's max (DP
padding MAX_LEN), so a rank that runs fewer rows than it sent costs padding
only. A rank's host work between two formations (launch, previous result,
imports) then happens after it sent its row, so it delays no other rank unless
that rank is a full pass behind.

Fallback. A pass whose gathered rows show prefill work, a health check, an
extend batch or a non-decode mode on any rank drops them and syncs as before.
The rows are the same on every rank, so every rank decides alike, and every
rank sends ahead after the same passes (decode passes that launch, decided
from gathered rows), so the collective order is the same on every rank.

Scope: the overlap loop of a scheduler with DP attention (MLP sync), one
attention TP/CP rank per DP rank, rows on a CPU (gloo) group, no two-batch
overlap, no elastic WORLD gather, no DP spec prefill coordination.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Optional, Tuple

import torch

from decoupled_engine.srt.environ import envs
from decoupled_engine.srt.model_executor.forward_batch_info import ForwardMode

logger = logging.getLogger(__name__)

# MLPSyncBatchInfo._get_local_tensor columns.
_COL_EXTEND = 3
_COL_MODE = 5
_COL_HEALTH_CHECK = 9
_COL_PREFILL_WORK = 11


def rows_allow_pass_ahead(rows: torch.Tensor) -> bool:
    """Whether gathered rows let the pass run without a sync: every rank decode
    or idle, none with prefill work, an extend batch or a health check."""
    r = rows.reshape(rows.shape[0], -1)
    modes = r[:, _COL_MODE]
    return (
        not bool(r[:, _COL_PREFILL_WORK].any())
        and not bool(r[:, _COL_HEALTH_CHECK].any())
        and not bool(r[:, _COL_EXTEND].any())
        and bool(
            ((modes == ForwardMode.DECODE.value) | (modes == ForwardMode.IDLE.value)).all()
        )
    )


class DPSyncAhead:
    """Rows sent at one pass's formation, taken at the next one."""

    def __init__(
        self,
        start: Callable[[torch.Tensor, torch.Tensor], Any],
        num_ranks: int,
        rank: int,
    ) -> None:
        # start(global_flat, row) begins gathering every rank's row into
        # global_flat (rank order) and returns a handle with wait().
        self._start = start
        self.num_ranks = num_ranks
        self.rank = rank
        self._pending: Optional[Tuple[Any, torch.Tensor, int]] = None
        self.passes_ahead = 0
        self.passes_synced = 0
        self._t_log = time.monotonic()

    @classmethod
    def over_group(cls, group: torch.distributed.ProcessGroup) -> "DPSyncAhead":
        """Rows gathered by an asynchronous all-gather on ``group`` (gloo)."""

        def start(global_flat: torch.Tensor, row: torch.Tensor):
            return torch.distributed.all_gather_into_tensor(
                global_flat, row, group=group, async_op=True
            )

        return cls(
            start,
            num_ranks=torch.distributed.get_world_size(group),
            rank=torch.distributed.get_rank(group),
        )

    @classmethod
    def for_loop(cls, scheduler) -> Optional["DPSyncAhead"]:
        """Armed by the overlap loop when SGLANG_DP_SYNC_AHEAD is on and the
        scheduler's sync fits the scope above; None otherwise."""
        if not envs.SGLANG_DP_SYNC_AHEAD.get():
            return None
        from decoupled_engine.srt.layers.dp_attention import world_dp_gather_enabled
        from decoupled_engine.srt.layers.moe.utils import is_tbo_enabled
        from decoupled_engine.srt.managers.scheduler_components.dp_attn import (
            should_skip_scheduler_all_gather,
        )
        from decoupled_engine.srt.runtime_context import get_parallel, get_schedule

        parallel = get_parallel()
        why = None
        if not scheduler.require_mlp_sync:
            why = "no MLP sync (DP attention off)"
        elif parallel.num_dp_ranks <= 1 or should_skip_scheduler_all_gather(
            parallel.num_dp_ranks
        ):
            why = "no cross-rank gather"
        elif parallel.attn_tp_size != 1 or parallel.attn_cp_size != 1:
            why = "attention TP/CP > 1"
        elif world_dp_gather_enabled():
            why = "elastic WORLD gather"
        elif is_tbo_enabled():
            why = "two-batch overlap"
        elif envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION.get():
            why = "DP spec prefill coordination"
        elif not getattr(scheduler.dp_attn_adapter, "offload_tags", None) and (
            get_schedule().disable_overlap_schedule
            or envs.SGLANG_NCCL_ALL_GATHER_IN_OVERLAP_SCHEDULER_SYNC_BATCH.get()
        ):
            # prepare_mlp_sync_batch_raw's choice of the device group.
            why = "the sync runs on the device group"
        if why is not None:
            logger.warning("SGLANG_DP_SYNC_AHEAD is set but off: %s", why)
            return None
        ranks = torch.distributed.get_process_group_ranks(parallel.tp_group.cpu_group)
        # Every rank of the engine reaches the loop start, so every rank creates
        # the group here, in the same order relative to other groups.
        group = torch.distributed.new_group(ranks=ranks, backend="gloo")
        if torch.distributed.get_process_group_ranks(group) != ranks:
            # Rows are read as DP ranks in the TP group's order.
            raise RuntimeError(
                "DP sync ahead: the gloo group orders its ranks unlike the TP group"
            )
        logger.info("DP sync ahead: on, %d ranks", len(ranks))
        return cls.over_group(group)

    @property
    def pending(self) -> bool:
        return self._pending is not None

    def send(self, row: torch.Tensor, bound: int) -> None:
        """Start gathering every rank's ``row``; ``bound`` is this rank's
        request count in it, the cap of its next batch."""
        if self._pending is not None:
            raise RuntimeError("DP sync ahead: rows already pending")
        buf = torch.empty((self.num_ranks, 1, row.numel()), dtype=row.dtype)
        self._pending = (self._start(buf.view(-1), row), buf, bound)

    def take(self) -> Optional[Tuple[torch.Tensor, int]]:
        """The rows sent at the previous formation and this rank's bound in
        them, once the gather completed; None if nothing was sent."""
        if self._pending is None:
            return None
        work, buf, bound = self._pending
        self._pending = None
        t0 = time.perf_counter()
        work.wait()
        from decoupled_engine.srt.managers.scheduler_components.phase_timers import PHASES

        if PHASES.enabled:
            PHASES.add("sync_ahead.take", (time.perf_counter() - t0) * 1e3)
        if int(buf[self.rank, 0, 0]) != bound:
            raise RuntimeError(
                f"DP sync ahead: row {self.rank} holds {int(buf[self.rank, 0, 0])} "
                f"requests, this rank sent {bound}"
            )
        now = time.monotonic()
        if self.rank == 0 and now - self._t_log >= 60.0:
            self._t_log = now
            logger.info(
                "DP sync ahead: %d passes on rows sent ahead, %d synced",
                self.passes_ahead,
                self.passes_synced,
            )
        return buf, bound
