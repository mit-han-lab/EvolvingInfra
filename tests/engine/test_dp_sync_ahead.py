# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""SGLANG_DP_SYNC_AHEAD: a decode pass's DP-attention sync rows, gathered one pass ahead.

With DP attention, Scheduler.get_next_batch_to_run syncs every rank before each launch, so a pass waits for the
slowest rank's host work. With the rows sent at the previous formation, a decode pass runs on them without a sync,
merges no more than its row allows, and sends the next pass's rows. Rows that show prefill work on any rank are
dropped and the pass syncs as before.

Needs torch and the engine (``decoupled_engine``).
"""

import os
import tempfile
import time
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.disaggregation.utils import DisaggregationMode  # noqa: E402
from decoupled_engine.srt.managers.scheduler import Scheduler  # noqa: E402
from decoupled_engine.srt.model_executor.forward_batch_info import ForwardMode  # noqa: E402

WIDTH = 12


def _row(num_tokens, mode=ForwardMode.DECODE, prefill_work=0, extend=0, health_check=0):
    """One rank's MLP-sync row (dp_attn.MLPSyncBatchInfo._get_local_tensor columns)."""
    return [num_tokens, num_tokens, 1, extend, 0, mode.value, 0, 0, 1, health_check, 0, prefill_work]


def _rows(*rows):
    return torch.tensor(rows, dtype=torch.int64).view(len(rows), 1, WIDTH)


class _Adapter:
    """SchedulerDPAttnAdapter's interface: records blocking syncs, applied rows and sent rows."""

    def __init__(self, any_rank_prefill_work: bool):
        self.peer_prefill_work = types.SimpleNamespace(any_rank=any_rank_prefill_work)
        self.syncs = []
        self.applied = []

    def maybe_prepare_mlp_sync_batch(self, batch, need_sync=None, prefill_work=True, gathered=None):
        if gathered is not None:
            self.applied.append((batch, gathered))
        elif need_sync is None or need_sync:
            self.syncs.append((batch, prefill_work))
        if batch is not None:
            batch.is_extend_in_batch = False
        return batch

    def maybe_convert_decode_to_extend(self, batch):
        return batch

    def sync_ahead_row(self, running_batch, bound, prefill_work):
        return torch.tensor(_row(bound, prefill_work=int(prefill_work)), dtype=torch.int64)


class _Ahead:
    """DPSyncAhead's interface: rows taken at this formation, rows sent for the next one."""

    def __init__(self, rows, bound):
        self._pending = None if rows is None else (rows, bound)
        self.sent = []
        self.passes_ahead = 0
        self.passes_synced = 0

    def take(self):
        pending, self._pending = self._pending, None
        return pending

    def send(self, row, bound):
        self.sent.append((row, bound))


def _running_batch(n=1):
    batch = types.SimpleNamespace(
        reqs=[object() for _ in range(n)], batch_is_full=False, is_prefill_only=False
    )
    batch.batch_size = lambda: len(batch.reqs)
    batch.filter_batch = lambda **kwargs: None
    batch.is_empty = lambda: not batch.reqs
    return batch


def _decode_scheduler(any_rank_prefill_work: bool, ahead: _Ahead, waiting=()):
    """A DP-attention scheduler with speculative decoding and one running request."""
    sched = types.SimpleNamespace(
        scheduler_stage_metrics=None,
        dllm_config=None,
        chunked_req=None,
        enable_hisparse=False,
        disaggregation_mode=DisaggregationMode.NULL,
        require_mlp_sync=True,
        spec_algorithm=types.SimpleNamespace(is_none=lambda: False),
        dp_attn_adapter=_Adapter(any_rank_prefill_work),
        dp_sync_ahead=ahead,
        waiting_queue=list(waiting),
        grammar_manager=types.SimpleNamespace(has_waiting_grammars=lambda: False),
        ngram_embedding_manager=types.SimpleNamespace(
            prepare_for_forward=lambda batch, chunked_req=None: batch
        ),
        req_to_token_pool=types.SimpleNamespace(size=64),
        max_running_requests=64,
        admissions=0,
    )

    def get_new_batch_prefill(running_batch):
        sched.admissions += 1
        return types.SimpleNamespace(batch_to_run=None, running_batch=running_batch)

    sched.process_pending_chunked_abort = lambda: None
    sched._process_hicache_events = lambda: None
    sched._should_defer_prefill = lambda running_batch: False
    sched.get_new_batch_prefill = get_new_batch_prefill
    sched.update_running_batch = lambda running_batch: running_batch
    sched._arm_prefill_decode_interval = lambda batch: None
    sched._has_prefill_work = types.MethodType(Scheduler._has_prefill_work, sched)
    if hasattr(Scheduler, "_send_sync_ahead"):
        sched._send_sync_ahead = types.MethodType(Scheduler._send_sync_ahead, sched)
    return sched


def test_a_decode_pass_on_rows_sent_ahead_runs_without_a_sync():
    rows = _rows(_row(2), _row(1), _row(0, mode=ForwardMode.IDLE))
    ahead = _Ahead(rows, bound=1)
    sched = _decode_scheduler(any_rank_prefill_work=False, ahead=ahead)
    running = _running_batch(1)
    plan = Scheduler.get_next_batch_to_run(sched, running_batch=running, last_batch=None)
    assert plan.batch_to_run is running
    assert sched.dp_attn_adapter.syncs == [], "the decode pass synced the ranks before its launch"
    assert [b for b, _ in sched.dp_attn_adapter.applied] == [running]
    assert sched.dp_attn_adapter.applied[0][1] is rows
    assert sched.admissions == 0, "the pass ran prefill admission"
    # The next pass's rows went out at this formation: this rank's continuing request.
    assert [bound for _, bound in ahead.sent] == [1]
    assert ahead.passes_ahead == 1


def test_rows_with_prefill_work_on_any_rank_are_dropped_and_the_pass_syncs():
    rows = _rows(_row(1), _row(3, prefill_work=1))
    ahead = _Ahead(rows, bound=1)
    sched = _decode_scheduler(any_rank_prefill_work=False, ahead=ahead, waiting=[])
    running = _running_batch(1)
    Scheduler.get_next_batch_to_run(sched, running_batch=running, last_batch=None)
    assert sched.dp_attn_adapter.applied == []
    # The rows told every rank that some rank has prefill work: the prefill sync, then the decode sync.
    assert sched.dp_attn_adapter.peer_prefill_work.any_rank is True
    assert sched.admissions == 1
    assert sched.dp_attn_adapter.syncs == [(None, False), (running, False)]
    assert ahead.passes_synced == 1
    # A decode pass: the next pass's rows go out after the sync.
    assert [bound for _, bound in ahead.sent] == [1]


def test_a_batch_over_the_row_it_sent_is_refused():
    rows = _rows(_row(1), _row(1))
    sched = _decode_scheduler(any_rank_prefill_work=False, ahead=_Ahead(rows, bound=1))
    with pytest.raises(RuntimeError, match="over the 1 this rank sent"):
        Scheduler.get_next_batch_to_run(sched, running_batch=_running_batch(2), last_batch=None)


def test_without_rows_the_pass_syncs_and_sends_ahead():
    ahead = _Ahead(None, bound=0)
    sched = _decode_scheduler(any_rank_prefill_work=False, ahead=ahead)
    running = _running_batch(3)
    Scheduler.get_next_batch_to_run(sched, running_batch=running, last_batch=None)
    assert sched.dp_attn_adapter.syncs == [(running, False)]
    assert [bound for _, bound in ahead.sent] == [3]


def test_the_rows_that_allow_a_pass_ahead():
    from decoupled_engine.srt.managers.scheduler_components.dp_sync_ahead import (
        rows_allow_pass_ahead,
    )

    assert rows_allow_pass_ahead(_rows(_row(4), _row(0, mode=ForwardMode.IDLE)))
    assert not rows_allow_pass_ahead(_rows(_row(4), _row(1, prefill_work=1)))
    assert not rows_allow_pass_ahead(_rows(_row(4), _row(1, health_check=1)))
    assert not rows_allow_pass_ahead(_rows(_row(4), _row(1, extend=1)))
    assert not rows_allow_pass_ahead(_rows(_row(4), _row(1, mode=ForwardMode.EXTEND)))


def test_the_merge_of_landed_imports_stays_within_the_row():
    """symmetric_pre_schedule caps the imports it merges at this rank's request count in the rows."""
    from decoupled_engine.srt.disaggregation.symmetric.scheduler_mixin import (
        SchedulerSymmetricMixin,
    )

    asked = []

    def pop_ready(max_ready):
        asked.append(max_ready)
        return [], []

    sched = types.SimpleNamespace(
        export_table=types.SimpleNamespace(
            poll_released=lambda: [],
            begin_waiting=lambda: [],
            compute_before_allocation=False,
            await_reader=False,
        ),
        chunked_req=None,
        req_to_token_pool=types.SimpleNamespace(size=64),
        max_running_requests=64,
        import_queue=types.SimpleNamespace(pop_ready=pop_ready, defer_admission=True),
        _sync_ahead_cap=3,
    )
    pre_schedule = getattr(
        SchedulerSymmetricMixin.symmetric_pre_schedule, "__wrapped__", None
    ) or SchedulerSymmetricMixin.symmetric_pre_schedule
    pre_schedule(sched, _running_batch(2))
    assert asked == [1]
    sched._sync_ahead_cap = None
    pre_schedule(sched, _running_batch(2))
    assert asked == [1, 62]


def _gloo_rank(rank, world_size, store_path, out_dir):
    from decoupled_engine.srt.managers.scheduler_components.dp_sync_ahead import DPSyncAhead

    torch.distributed.init_process_group(
        "gloo", init_method=f"file://{store_path}", rank=rank, world_size=world_size
    )
    group = torch.distributed.new_group(ranks=list(range(world_size)), backend="gloo")
    ahead = DPSyncAhead.over_group(group)
    for p in range(4):
        bound = 10 * p + rank
        ahead.send(torch.tensor(_row(bound), dtype=torch.int64), bound)
        if rank == 1:
            time.sleep(0.05)  # a slow rank: the others' take waits, nothing reorders
        rows, got = ahead.take()
        assert got == bound
        assert rows[:, 0, 0].tolist() == [10 * p + k for k in range(world_size)], rows
    with open(os.path.join(out_dir, f"ok{rank}"), "w") as f:
        f.write("ok")
    torch.distributed.destroy_process_group()


def test_rows_gathered_ahead_arrive_in_rank_order():
    import torch.multiprocessing as mp

    world_size = 3
    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(
            _gloo_rank,
            args=(world_size, os.path.join(tmp, "store"), tmp),
            nprocs=world_size,
            join=True,
        )
        assert sorted(os.listdir(tmp)).count("ok0") == 1
        assert all(os.path.exists(os.path.join(tmp, f"ok{r}")) for r in range(world_size))
