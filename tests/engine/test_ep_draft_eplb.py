# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""The DSpark draft MoE as an EPLB balancer group of its own (DeepInfer groups its MoE
layers by layout): under EPLB with ``--ep-dispatch-algorithm active`` the draft records
its own expert statistics, by stage, and each rebalance chooses its active replicas.

Needs torch and the engine (``decoupled_engine``); skips without them.
"""
import re
import socket
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

import torch.distributed as dist  # noqa: E402

from decoupled_engine.srt.eplb import eplb_manager  # noqa: E402
from decoupled_engine.srt.eplb import expert_distribution as ed  # noqa: E402
from decoupled_engine.srt.eplb import expert_location as el  # noqa: E402
from decoupled_engine.srt.eplb.active_replicas import resolve_num_extra_experts  # noqa: E402
from decoupled_engine.srt.layers.moe.utils import initialize_moe_config  # noqa: E402
from decoupled_engine.srt.runtime_context import (  # noqa: E402
    get_context,
    get_parallel,
    get_resources,
)

DRAFT, STAGES, NNODES, EP, RANK, WINDOW = 128, 3, 6, 24, 7, 8
PER_RANK = DRAFT * NNODES // EP  # 32


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def decode_group(request):
    """EP rank 7 of an EP24 decode group over 6 nodes, Mega MoE, active dispatch; EPLB
    on unless the parameter is False. The draft has published its placement and its
    recorder; a one-process gloo group stands in for the EP group."""
    enable_eplb = getattr(request, "param", True)
    config = get_context().override_server_args(
        device="cpu", tp_size=EP, ep_size=EP, nnodes=NNODES, moe_a2a_backend="megamoe",
        ep_placement_scope="node", ep_dispatch_algorithm="active", enable_eplb=enable_eplb,
        expert_distribution_recorder_mode="stat",
        expert_distribution_recorder_buffer_size=WINDOW,
        expert_balancedness_report_mode="server_log",
    )
    config.install()
    initialize_moe_config()
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{_free_port()}", rank=0, world_size=1
    )
    try:
        with get_parallel().override(
            tp_size=EP, attn_tp_size=EP, attn_dp_size=1, attn_cp_size=1,
            moe_ep_size=EP, moe_tp_size=1, moe_ep_rank=RANK, moe_tp_rank=0,
        ), patch.object(ed, "get_device", return_value="cpu"):
            el.init_draft_expert_location_metadata(STAGES, DRAFT)
            ed.init_draft_expert_distribution_recorder()
            yield el.get_draft_expert_location_metadata()
    finally:
        get_resources().draft_expert_distribution_recorder = None
        el.set_draft_expert_location_metadata(None)
        dist.destroy_process_group()
        config.restore()


@pytest.mark.parametrize(
    "num_logical, minimum, expected", [(128, 24, 40), (384, 24, 24), (128, 0, 16), (160, 8, 8)]
)
def test_extra_replicas_fill_every_rank(num_logical, minimum, expected):
    # DeepInfer's rule: at least the minimum, padded to a whole number per rank.
    assert resolve_num_extra_experts(num_logical, minimum, 8 if num_logical == 160 else 24) == expected


def test_the_draft_records_its_own_window_by_stage(decode_group):
    recorder = ed.get_draft_expert_distribution_recorder()
    assert recorder.recording
    assert recorder is not ed.get_global_expert_distribution_recorder()
    # The balancedness report keeps to the target: no reduce per draft pass.
    assert not recorder._accumulator._enable
    # Stage 1's kernel row is rank 7's 32 slots: node 1, experts 96-127.
    with recorder.with_forward_pass(1, None) as outputs:
        with recorder.with_current_layer(1):
            row = recorder.mega_moe_count_buffer()
            assert row.shape == (PER_RANK,) and row.dtype == torch.int32
            row.add_(torch.arange(PER_RANK, dtype=torch.int32))
    assert outputs == {}
    count = recorder.dump_record(output_mode="object")["logical_count"]
    assert count.shape == (WINDOW, STAGES, DRAFT)
    expected = torch.zeros(STAGES, DRAFT, dtype=count.dtype)
    expected[1, 96:] = torch.arange(PER_RANK)
    assert torch.equal(count.sum(0), expected)


@pytest.mark.parametrize("decode_group", [False], indirect=True)
def test_without_eplb_draft_forwards_record_nothing(decode_group):
    assert get_resources().draft_expert_distribution_recorder is None
    recorder = ed.get_draft_expert_distribution_recorder()
    assert not recorder.recording
    with recorder.with_current_layer(0):
        assert recorder.mega_moe_count_buffer() is None


def _draft_pass(recorder, forward_pass_id, ids_of_stage):
    with recorder.with_forward_pass(forward_pass_id, None):
        for stage in range(STAGES):
            with recorder.with_current_layer(stage):
                recorder.on_select_experts(topk_ids=ids_of_stage(stage))


def test_a_rebalance_chooses_the_draft_active_replicas(decode_group):
    meta = decode_group
    recorder = ed.get_draft_expert_distribution_recorder()
    pointers = (
        meta.logical_to_active_physical_map.data_ptr(),
        meta.logical_to_active_physical_map_num_valid.data_ptr(),
    )
    # Stage 0: expert 5 takes half of the tokens; every expert gets one in each stage.
    hot = torch.cat([torch.full((DRAFT + 1,), 5), torch.arange(DRAFT)])
    for p in range(4):
        _draft_pass(recorder, p, lambda stage: hot if stage == 0 else torch.arange(DRAFT))
    with patch.object(eplb_manager.logger, "info") as info:
        eplb_manager.EPLBManager._switch_draft_active_replicas(None)
    # Logged apart from the target's "active replicas: " lines, with the window's rank
    # load under the new set and the one it replaced.
    (_, label, text, _), _ = info.call_args
    assert label == "draft active set"
    after, before = re.search(r"rank load max/mean ([\d.]+) \(before ([\d.]+)\)", text).groups()
    assert float(after) < float(before)

    active, num_valid = meta.logical_to_active_physical_map, meta.logical_to_active_physical_map_num_valid
    assert pointers == (active.data_ptr(), num_valid.data_ptr())  # in place: graphs see it
    # DeepInfer's 40 extras over EP24: every GPU runs 7 of its 32 draft experts per stage.
    assert int(num_valid.sum()) == STAGES * (DRAFT + 40)
    valid = active >= 0
    for stage in range(STAGES):
        per_rank = torch.bincount(active[stage][valid[stage]].long() // PER_RANK, minlength=EP)
        assert per_rank.tolist() == [7] * EP
        # Every active replica holds its expert.
        p2l = meta.physical_to_logical_map_cpu[stage]
        experts = torch.arange(DRAFT).unsqueeze(1).expand_as(active[stage])
        assert torch.equal(p2l[active[stage][valid[stage]].long()], experts[valid[stage]])
    # The hot expert runs on every node.
    assert int(num_valid[0, 5]) == NNODES

    # The window restarts at the rebalance; one without counts keeps the set.
    kept = active.clone()
    eplb_manager.EPLBManager._switch_draft_active_replicas(None)
    assert torch.equal(meta.logical_to_active_physical_map, kept)


def test_the_draft_stages_record_into_the_draft_recorder(decode_group):
    dspark = pytest.importorskip("decoupled_engine.srt.models.deepseek_v4_dspark")

    class Target(ed.ExpertDistributionRecorder):
        disabled = False

        @contextmanager
        def disable_this_region(self):
            self.disabled = True
            try:
                yield
            finally:
                self.disabled = False

    target = Target()
    draft = ed.get_draft_expert_distribution_recorder()
    seen = []

    def stage(positions, x, forward_batch, pre):
        seen.append((draft._current_layer_idx.value, target.disabled))
        return x, pre

    model = SimpleNamespace(stages=[stage] * STAGES, hc_pre_from_prev_sublayer=False)
    ed.set_global_expert_distribution_recorder(target)
    try:
        with patch.object(dspark, "_is_cuda", False):
            dspark.DeepseekV4ForCausalLMDSpark._forward_impl(
                model, None, None, None, torch.zeros(2, 4)
            )
    finally:
        ed.set_global_expert_distribution_recorder(None)
    assert seen == [(stage_id, True) for stage_id in range(STAGES)]
