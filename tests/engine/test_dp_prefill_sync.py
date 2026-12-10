# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""The DP-attention sync on new prefill batches under speculative decoding.

With speculative decoding and DP attention, Scheduler.get_next_batch_to_run syncs
the ranks on their new prefill batches before it syncs on the decode batch, so that
no step mixes prefill and decode. Each sync is a CPU collective over every rank.
After a sync in which no rank had prefill work, a pass skips the first one.

Needs torch and the engine (``decoupled_engine``).
"""

import types

import pytest

pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.disaggregation.utils import DisaggregationMode  # noqa: E402
from decoupled_engine.srt.managers.scheduler import Scheduler  # noqa: E402
from decoupled_engine.srt.managers.scheduler_components import dp_attn  # noqa: E402


class _Adapter:
    """SchedulerDPAttnAdapter's interface: records every sync and what it reported."""

    def __init__(self, any_rank_prefill_work: bool):
        # What the last sync gathered (dp_attn.DPPrefillWork).
        self.peer_prefill_work = types.SimpleNamespace(any_rank=any_rank_prefill_work)
        self.syncs = []

    def maybe_prepare_mlp_sync_batch(self, batch, need_sync=None, prefill_work=True):
        if need_sync is None or need_sync:
            self.syncs.append((batch, prefill_work))
        return batch

    def maybe_convert_decode_to_extend(self, batch):
        return batch


def _running_batch():
    batch = types.SimpleNamespace(reqs=[object()], batch_is_full=False, is_prefill_only=False)
    batch.batch_size = lambda: len(batch.reqs)
    batch.filter_batch = lambda **kwargs: None
    batch.is_empty = lambda: not batch.reqs
    return batch


def _decode_scheduler(any_rank_prefill_work: bool, waiting=()):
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
        waiting_queue=list(waiting),
        grammar_manager=types.SimpleNamespace(has_waiting_grammars=lambda: False),
        ngram_embedding_manager=types.SimpleNamespace(
            prepare_for_forward=lambda batch, chunked_req=None: batch
        ),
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
    if hasattr(Scheduler, "_has_prefill_work"):
        sched._has_prefill_work = types.MethodType(Scheduler._has_prefill_work, sched)
    return sched


def test_a_decode_pass_after_a_sync_without_prefill_work_syncs_once():
    sched = _decode_scheduler(any_rank_prefill_work=False)
    running = _running_batch()
    plan = Scheduler.get_next_batch_to_run(sched, running_batch=running, last_batch=None)
    assert plan.batch_to_run is running
    assert len(sched.dp_attn_adapter.syncs) == 1, "the decode pass synced the ranks more than once"
    assert sched.dp_attn_adapter.syncs == [(running, False)]
    assert sched.admissions == 0, "the pass ran prefill admission"


def test_prefill_work_on_any_rank_keeps_the_prefill_sync():
    sched = _decode_scheduler(any_rank_prefill_work=True, waiting=[object()])
    running = _running_batch()
    plan = Scheduler.get_next_batch_to_run(sched, running_batch=running, last_batch=None)
    assert plan.batch_to_run is running
    assert sched.admissions == 1
    # The prefill sync (no new batch on this rank), then the decode sync; both report the waiting request.
    assert sched.dp_attn_adapter.syncs == [(None, True), (running, True)]


def test_the_sync_rows_carry_each_ranks_prefill_work():
    info = dp_attn.MLPSyncBatchInfo(
        num_dp_ranks=1, tp_size=1, cp_size=1, num_tokens=3, num_tokens_for_logprob=3,
        can_run_decode_cuda_graph=True, can_run_draft_cuda_graph=True,
        can_run_prefill_cuda_graph=False, is_extend_in_batch=False, local_can_run_tbo=False,
        local_forward_mode=0, prefill_work=False,
    )
    assert info._get_local_tensor("cpu").numel() == info._get_fallback_tensor("cpu").numel()
    info.finalize_local()
    assert info.any_prefill_work is False
