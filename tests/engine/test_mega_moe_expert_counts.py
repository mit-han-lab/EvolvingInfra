# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""EPLB expert statistics under DeepGEMM Mega MoE: the kernel counts the tokens each rank's
experts receive (``cumulative_local_expert_recv_stats``) on every rank that launches it,
instead of a select hook per layer on the sending rank, and --expert-balancedness-report-mode
reduces the per-pass GPU loads once every SGLANG_EXPERT_BALANCEDNESS_REPORT_INTERVAL passes.

Needs torch and the engine (``decoupled_engine``); skips without them.
"""
import socket
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

import torch.distributed as dist  # noqa: E402

from decoupled_engine.srt.environ import envs  # noqa: E402
from decoupled_engine.srt.eplb import expert_distribution as ed  # noqa: E402
from decoupled_engine.srt.eplb import expert_location as el  # noqa: E402
from decoupled_engine.srt.layers.moe import mega_moe  # noqa: E402
from decoupled_engine.srt.layers.moe.mega_gate import MegaGateRouting  # noqa: E402
from decoupled_engine.srt.runtime_context import get_context  # noqa: E402

EP, RANK, LAYERS, LOGICAL = 4, 1, 2, 16
LOCAL = LOGICAL // EP


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def megamoe_recorder(request):
    """A stat recorder of EP rank 1 over a trivial placement, in a one-process group;
    the parameter is (--expert-balancedness-report-mode, report interval)."""
    report_mode, interval = getattr(request, "param", ("off", 128))
    config = get_context().override_server_args(
        device="cpu", tp_size=EP, ep_size=EP, moe_a2a_backend="megamoe", enable_eplb=True,
        expert_distribution_recorder_mode="stat", expert_distribution_recorder_buffer_size=8,
        expert_balancedness_report_mode=report_mode,
    )
    config.install()
    model = el.ModelConfigForExpertLocation(num_layers=LAYERS, num_logical_experts=LOGICAL)
    with patch.object(el.ModelConfigForExpertLocation, "from_model_config", return_value=model):
        meta = el.ExpertLocationMetadata.init_by_mapping(
            None, torch.arange(LOGICAL).repeat(LAYERS, 1), moe_ep_rank=RANK
        )
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{_free_port()}", rank=0, world_size=1)
    try:
        with patch.object(
            ed, "resolve_collector_class", return_value=lambda ep_size: None
        ), patch.object(ed, "get_device", return_value="cpu"), (
            envs.SGLANG_EXPERT_BALANCEDNESS_REPORT_INTERVAL.override(interval)
        ):
            # Recording starts here when the report mode is on.
            recorder = ed.ExpertDistributionRecorder.init_new(meta, rank=RANK)
        if not recorder.recording:
            recorder.start_record()
        yield recorder
    finally:
        dist.destroy_process_group()
        config.restore()


def _statistics(recorder):
    """The per-pass global physical counts EPLB reads, summed over the passes."""
    return recorder._accumulator._global_physical_count_of_buffered_step.get_all().sum(0)


def _pass(recorder, forward_pass_id, kernel_counts=None, selected=None):
    """One forward pass: the kernel adds `kernel_counts[layer]` to the row it was
    given; `selected[layer]` holds the ids of a layer routed outside the buffer."""
    with recorder.with_forward_pass(forward_pass_id, None) as outputs:
        for layer in range(LAYERS):
            with recorder.with_current_layer(layer):
                if selected is not None and layer in selected:
                    recorder.on_select_experts(topk_ids=torch.tensor(selected[layer]))
                elif kernel_counts is not None:
                    recorder.mega_moe_count_buffer().add_(torch.tensor(kernel_counts[layer]))
    return outputs


def test_the_kernel_counts_land_in_the_eplb_statistics(megamoe_recorder):
    recorder = megamoe_recorder
    with recorder.with_forward_pass(0, None):
        with recorder.with_current_layer(1):
            row = recorder.mega_moe_count_buffer()
            assert row.shape == (LOCAL,) and row.dtype == torch.int32
            assert row.data_ptr() == recorder.mega_moe_count_buffer().data_ptr()
        with recorder.disable_this_region():  # a draft forward counts nothing
            assert recorder.mega_moe_count_buffer() is None
    # Layer 0 routed outside the buffer (its selections, sender side); layer 1 counted
    # by the kernel (the tokens this rank's experts 4-7 received).
    _pass(recorder, 1, kernel_counts={1: [3, 0, 1, 2]}, selected={0: [[0, 5], [5, -1]]})
    physical = _statistics(recorder)
    expected = torch.zeros(LAYERS, LOGICAL, dtype=physical.dtype)
    expected[0, 0], expected[0, 5] = 1, 2
    expected[1, 4:8] = torch.tensor([3, 0, 1, 2])
    assert torch.equal(physical, expected)
    # The next pass starts from zero.
    _pass(recorder, 2, kernel_counts={0: [1, 0, 0, 0], 1: [0, 0, 0, 1]})
    expected[0, 4] += 1
    expected[1, 7] += 1
    assert torch.equal(_statistics(recorder), expected)


@pytest.mark.parametrize("megamoe_recorder", [("server_log", 3)], indirect=True)
def test_balancedness_is_reduced_once_per_report_interval(megamoe_recorder):
    recorder = megamoe_recorder
    reduce_calls = []
    real_reduce = dist.reduce

    def counting_reduce(tensor, *args, **kwargs):
        reduce_calls.append(tuple(tensor.shape))
        return real_reduce(tensor, *args, **kwargs)

    # Pass p sends one token to each of the first p % 4 + 1 ranks' first expert in
    # both layers: GPU loads mean / max = (p % 4 + 1) / 4.
    reports = []
    with patch.object(dist, "reduce", counting_reduce):
        for p in range(7):
            ids = [[r * LOCAL for r in range(p % 4 + 1)]]
            outputs = _pass(recorder, 10 + p, selected={0: ids, 1: ids})
            reports.append(outputs.get("metrics"))
    assert reduce_calls == [(3, LAYERS, EP)] * 2
    assert [m is not None for m in reports] == [False, False, True, False, False, True, False]
    for m, first in ((reports[2], 0), (reports[5], 3)):
        assert m.forward_pass_ids == [10 + first + i for i in range(3)]
        expected = [((first + i) % 4 + 1) / 4 for i in range(3)]
        assert m.eplb_balancedness.tolist() == pytest.approx(expected, abs=1e-4)
        assert m.gpu_physical_count_sum.tolist() == [2 * ((first + i) % 4 + 1) for i in range(3)]


def _moe(recorder=None, is_draft=False):
    """A Mega MoE layer (a DSpark draft layer if `is_draft`); routed outside the buffer,
    it selects experts 0 and 5 for its first token and 6 and 9 for its second, recorded
    as select_experts records them."""

    def gate(hidden_states, forward_batch=None):
        return torch.zeros(hidden_states.shape[0], LOGICAL)

    def topk(hidden_states, router_logits):
        ids = torch.tensor([[0, 5], [6, 9]])[: hidden_states.shape[0]]
        recorder.on_select_experts(topk_ids=ids)
        return SimpleNamespace(topk_ids=ids, topk_weights=torch.ones(ids.shape))

    topk.is_draft = is_draft
    return SimpleNamespace(
        config=SimpleNamespace(hidden_size=8, moe_intermediate_size=8, num_experts_per_tok=3),
        experts=SimpleNamespace(
            moe_runner_config=SimpleNamespace(swiglu_limit=None), uses_expert_location=False
        ),
        num_fused_shared_experts=0,
        n_shared_experts=1,
        mega_shared_l1_weights=None,
        mega_shared_l2_weights=None,
        is_hash=False,
        gate=gate,
        topk=topk,
        routed_scaling_factor_fused_in_topk=True,
        routed_scaling_factor=1.0,
    )


def _layer(recorder, rows, gate, received, calls):
    """One Mega MoE layer on this rank with `rows` tokens, the gate on or off: the
    kernel adds `received` (the tokens of every rank that this rank's experts 4-7
    receive) to the count row it is given."""

    def kernel(*args, cumulative_local_expert_recv_stats=None, **kwargs):
        row = cumulative_local_expert_recv_stats
        calls.append(dict(kwargs, counts_row=row))
        if row is not None:
            row.add_(torch.tensor(received, dtype=torch.int32))

    buf = SimpleNamespace(topk_idx=torch.zeros(rows, 3, dtype=torch.int64))
    with patch.dict(sys.modules, {"deep_gemm": SimpleNamespace()}), patch.multiple(
        mega_moe,
        _device_sm=100,
        _mega_moe_buffer=lambda moe: buf,
        # As the real predicate: the gate takes no step without tokens.
        should_use_mega_gate=lambda moe, x, forward_batch: gate and x.shape[0] > 0,
        run_mega_gate=lambda *args, **kwargs: MegaGateRouting(None, None, 1.0, True),
        _mega_moe_mma_type=lambda experts: "fp8xfp4",
        _mega_moe_max_num_sms=lambda: None,
        get_global_expert_distribution_recorder=lambda: recorder,
        run_mega_routed_experts=kernel,
    ):
        mega_moe._run_mega_routed(_moe(recorder), torch.zeros(rows, 8), object(), None, rows)


def test_every_rank_counts_what_its_experts_receive_however_it_routed(megamoe_recorder):
    """In one pass, ranks with tokens route through the gate (in the buffer) while
    others have no tokens or route outside the buffer. Each rank counts the pairs its
    experts receive and none counts the pairs it sends, so every pair counts once."""
    recorder = megamoe_recorder
    calls = []
    with recorder.with_forward_pass(1, None):
        with recorder.with_current_layer(0):  # no tokens of its own
            _layer(recorder, 0, gate=True, received=[2, 0, 1, 0], calls=calls)
        with recorder.with_current_layer(1):  # routed outside the buffer
            _layer(recorder, 2, gate=False, received=[0, 1, 1, 0], calls=calls)
    assert [c["counts_row"] is not None for c in calls] == [True, True]
    assert [c["routing_in_buffer"] for c in calls] == [False, False]
    physical = _statistics(recorder)
    expected = torch.zeros(LAYERS, LOGICAL, dtype=physical.dtype)
    expected[0, 4:8] = torch.tensor([2, 0, 1, 0])
    # Not the selections 0, 5, 6 and 9 this rank sent: their receivers count them.
    expected[1, 4:8] = torch.tensor([0, 1, 1, 0])
    assert torch.equal(physical, expected)


@pytest.mark.parametrize("is_draft", [False, True])
@pytest.mark.parametrize("kernel_counts", [True, False])
def test_a_gate_routed_layer_records_through_the_kernel(kernel_counts, is_draft):
    """A draft MoE layer records into the draft's own recorder, a target layer into
    the global one."""
    buf = SimpleNamespace(topk_idx=torch.arange(12).view(4, 3))
    row = torch.zeros(LOCAL, dtype=torch.int32)
    recorder = SimpleNamespace(
        mega_moe_count_buffer=lambda: row if kernel_counts else None,
        disable_this_region=nullcontext,
        selected=[],
    )
    recorder.on_select_experts = lambda topk_ids: recorder.selected.append(topk_ids.clone())
    other = SimpleNamespace()  # the other group's recorder: never called
    calls = []
    with patch.dict(sys.modules, {"deep_gemm": SimpleNamespace()}), patch.multiple(
        mega_moe,
        _device_sm=100,
        _mega_moe_buffer=lambda moe: buf,
        should_use_mega_gate=lambda *args: True,
        run_mega_gate=lambda *args, **kwargs: MegaGateRouting(None, None, 1.0, True),
        _mega_moe_mma_type=lambda experts: "fp8xfp4",
        _mega_moe_max_num_sms=lambda: None,
        get_global_expert_distribution_recorder=lambda: other if is_draft else recorder,
        get_draft_expert_distribution_recorder=lambda: recorder if is_draft else other,
        run_mega_routed_experts=lambda *args, **kwargs: calls.append(kwargs),
    ):
        mega_moe._run_mega_routed(
            _moe(recorder, is_draft), torch.zeros(4, 8), object(), None, 4
        )
    (kwargs,) = calls
    assert kwargs["routing_in_buffer"]
    if kernel_counts:
        assert kwargs["cumulative_local_expert_recv_stats"] is row
        assert recorder.selected == []
    else:
        assert kwargs["cumulative_local_expert_recv_stats"] is None
        assert [t.tolist() for t in recorder.selected] == [buf.topk_idx.tolist()]
