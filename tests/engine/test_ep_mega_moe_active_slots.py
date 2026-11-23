# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""The Mega MoE active-slot store of ``--ep-dispatch-algorithm active``: DeepGEMM's Mega MoE
addresses at most 2048 experts per EP group, so an EP24 group over 96 resident rows per GPU
shows the kernel each rank's 17 active slots, copies of its active rows.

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

from decoupled_engine.srt.eplb import active_replicas  # noqa: E402
from decoupled_engine.srt.eplb import eplb_manager  # noqa: E402
from decoupled_engine.srt.eplb import expert_distribution as ed  # noqa: E402
from decoupled_engine.srt.eplb import expert_location as el  # noqa: E402
from decoupled_engine.srt.eplb.expert_location_dispatch import (  # noqa: E402
    ExpertLocationDispatchInfo,
    topk_ids_logical_to_physical,
)
from decoupled_engine.srt.layers.moe import mega_moe  # noqa: E402
from decoupled_engine.srt.layers.moe.mega_gate import MegaGateRouting  # noqa: E402
from decoupled_engine.srt.runtime_context import (  # noqa: E402
    get_context,
    get_parallel,
    get_resources,
)

LOGICAL, NNODES, EP, LAYERS = 384, 6, 24, 2
ROWS, SLOTS = 96, 17


def _rank(rank):
    return get_parallel().override(
        tp_size=EP, attn_tp_size=EP, attn_dp_size=1, attn_cp_size=1,
        moe_ep_size=EP, moe_tp_size=1, moe_ep_rank=rank, moe_tp_rank=0,
    )


@pytest.fixture
def decode_group():
    config = get_context().override_server_args(
        device="cpu", tp_size=EP, ep_size=EP, nnodes=NNODES, moe_a2a_backend="megamoe",
        ep_placement_scope="node", ep_dispatch_algorithm="active", enable_eplb=True,
    )
    config.install()
    model = el.ModelConfigForExpertLocation(num_layers=LAYERS, num_logical_experts=LOGICAL)
    gen = torch.Generator().manual_seed(0)
    node = torch.stack([torch.randperm(LOGICAL, generator=gen) for _ in range(LAYERS)])
    with patch.object(el.ModelConfigForExpertLocation, "from_model_config", return_value=model):
        meta = el.ExpertLocationMetadata.init_by_mapping(None, node, moe_ep_rank=5)
    with patch.object(get_resources(), "expert_location_metadata", meta):
        yield meta
    mega_moe._MEGA_MOE_ACTIVE_SLOTS.clear()
    config.restore()


def _experts(layer=1, shared=0, num_rows=ROWS):
    """One layer's experts on a rank: row r of every weight holds r. The scales are MN-major,
    as DeepGEMM lays them out (strides (k * mn, 1, mn))."""
    rows = torch.arange(num_rows, dtype=torch.float32).view(num_rows, 1, 1).expand(num_rows, 2, 3).contiguous()
    packed = torch.arange(num_rows, dtype=torch.uint8).view(num_rows, 1).expand(num_rows, 4).contiguous()
    scales = torch.empty_strided((num_rows, 8, 3), (24, 1, 8), dtype=torch.int32)
    scales.copy_(torch.arange(num_rows, dtype=torch.int32).view(num_rows, 1, 1).expand(num_rows, 8, 3))
    return SimpleNamespace(
        layer_id=layer,
        uses_expert_location=True,
        num_fused_shared_experts=shared,
        num_experts=EP * num_rows,
        w13_weight=torch.empty(num_rows, 1),
        mega_l1_weights=(packed, scales),
        mega_l2_weights=(rows[:, 1], rows[:, 1, 0]),
        mega_l1_alphas=torch.arange(num_rows, dtype=torch.float32),
    )


def _check_store(meta, slots, layer, rank):
    rows = meta.active_slots[layer, rank]
    held = rows >= 0
    assert int(held.sum()) >= 16  # every rank runs 16 or 17 active experts
    for tensor in (*slots.tensors["mega_l1_weights"], slots.tensors["mega_l2_weights"][1],
                   slots.tensors["mega_l1_alphas"]):
        assert tensor.shape[0] == SLOTS
        assert torch.equal(tensor[held].reshape(int(held.sum()), -1)[:, 0].long(), rows[held])
    # The kernel reads the copies with the rows' layout (DeepGEMM checks the scales' strides).
    assert slots.tensors["mega_l1_weights"][1].stride() == (24, 1, 8)


def test_the_kernel_addresses_17_active_slots_per_rank(decode_group):
    meta = decode_group
    assert meta.active_layout.store and meta.active_slot_ids.shape == (LAYERS, EP * ROWS + 1)
    experts = _experts()
    with _rank(5):
        # 24 x 17 = 408 experts, as DeepSeek's EP24 decode registers; 24 x 96 = 2304
        # resident rows exceed the kernel's 2048.
        assert mega_moe._mega_moe_num_experts(experts) == EP * SLOTS == 408
        slots = mega_moe.mega_moe_active_slots(experts)
    _check_store(meta, slots, layer=1, rank=5)
    assert slots.ids.data_ptr() == meta.active_slot_ids[1].data_ptr()  # the table's row


def test_active_replicas_translate_into_their_slots(decode_group):
    meta = decode_group
    with _rank(5):
        slots = mega_moe.mega_moe_active_slots(_experts())
    info = ExpertLocationDispatchInfo.init_new(1)
    logical = torch.randint(0, LOGICAL, (512, 6), generator=torch.Generator().manual_seed(1))
    physical = topk_ids_logical_to_physical(logical, info)
    padded = torch.cat([physical, torch.full((2, 6), -1, dtype=physical.dtype)])
    kernel = slots.ids[padded]
    assert bool((kernel[:-2] >= 0).all()) and bool((kernel[-2:] == -1).all())
    rank, slot = kernel[:-2] // SLOTS, kernel[:-2] % SLOTS
    assert torch.equal(rank, physical // ROWS)
    assert torch.equal(meta.active_slots[1][rank, slot], physical % ROWS)


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_a_switch_copies_the_new_active_rows_in_place(decode_group):
    meta = decode_group
    with _rank(5):
        slots = mega_moe.mega_moe_active_slots(_experts())
    pointers = [t.data_ptr() for t in slots.tensors["mega_l1_weights"]] + [
        slots.ids.data_ptr(), slots.kernel_map.data_ptr()
    ]
    before = meta.active_slots.clone()
    counts = torch.randint(10, 30, (8, LAYERS, LOGICAL), generator=torch.Generator().manual_seed(2)).float()
    counts[:, :, :16] *= 50  # hot experts: extra replicas move the active rows
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{_free_port()}", rank=0, world_size=1
    )
    try:
        eplb_manager.EPLBManager._switch_active_replicas(None, counts)
    finally:
        dist.destroy_process_group()
    assert not torch.equal(before, meta.active_slots)
    # Captured CUDA graphs keep reading the same storage.
    assert pointers == [t.data_ptr() for t in slots.tensors["mega_l1_weights"]] + [
        slots.ids.data_ptr(), slots.kernel_map.data_ptr()
    ]
    _check_store(meta, slots, layer=1, rank=5)
    physical = meta.logical_to_active_physical_map[1]
    held = physical >= 0
    assert bool((slots.ids[physical[held].long()] >= 0).all())
    # The gate's map in the kernel's ids follows the switch.
    assert torch.equal(slots.kernel_map[held].long(), slots.ids[physical[held].long()])
    assert bool((slots.kernel_map[~held] == -1).all())


def test_the_kernel_counts_slots_and_the_recorder_adds_them_to_their_rows(decode_group):
    meta = decode_group
    with patch.object(ed, "get_device", return_value="cpu"):
        gatherer = ed._MegaMoeSinglePassGatherer(meta, 5)
    row = gatherer.kernel_count_row(1)
    assert row.shape == (SLOTS,) and row.dtype == torch.int32
    assert row.data_ptr() == gatherer.kernel_count_row(1).data_ptr()  # captured graphs keep it
    rows = meta.active_slots[1, 5]
    held = rows >= 0
    counts = torch.arange(1, SLOTS + 1, dtype=torch.int32) * held  # a free slot receives nothing
    row.add_(counts)
    physical = gatherer.collect()["global_physical_count"]
    expected = torch.zeros(EP * ROWS, dtype=physical.dtype)
    expected[5 * ROWS + rows[held]] = counts[held]
    assert torch.equal(physical[1], expected) and int(physical[0].sum()) == 0
    gatherer.reset()
    assert int(gatherer.kernel_count_row(1).sum()) == 0
    assert int(gatherer.collect()["global_physical_count"].sum()) == 0


@pytest.mark.parametrize("kernel_counts", [True, False])
def test_the_gate_writes_slot_ids_when_the_kernel_counts(decode_group, kernel_counts):
    # With the kernel's counts nothing else reads the gate's ids: it writes the
    # store's slot ids, and no gather translates them. A recorder that counts
    # selections needs the physical ids, so then the gate writes those.
    experts = _experts()
    experts.moe_runner_config = SimpleNamespace(swiglu_limit=None)
    with _rank(5):
        slots = mega_moe.mega_moe_active_slots(experts)
    moe = SimpleNamespace(
        config=SimpleNamespace(hidden_size=8, moe_intermediate_size=8, num_experts_per_tok=6),
        experts=experts, num_fused_shared_experts=0, n_shared_experts=1,
        mega_shared_l1_weights=None, mega_shared_l2_weights=None, is_hash=False,
        routed_scaling_factor_fused_in_topk=True, routed_scaling_factor=1.0,
        topk=SimpleNamespace(is_draft=False),
    )
    row = torch.zeros(SLOTS, dtype=torch.int32)
    recorder = SimpleNamespace(
        mega_moe_count_buffer=lambda: row if kernel_counts else None,
        disable_this_region=nullcontext,
        on_select_experts=lambda topk_ids: None,
    )
    gate_calls, kernel_calls = [], []
    buf = SimpleNamespace(topk_idx=torch.zeros(4, 6, dtype=torch.int64))
    with patch.dict(sys.modules, {"deep_gemm": SimpleNamespace()}), patch.multiple(
        mega_moe,
        _device_sm=100,
        _mega_moe_buffer=lambda moe: buf,
        should_use_mega_gate=lambda *args: True,
        run_mega_gate=lambda *args, **kwargs: (
            gate_calls.append(kwargs) or MegaGateRouting(None, None, 1.0, True)
        ),
        _mega_moe_mma_type=lambda experts: "fp8xfp4",
        _mega_moe_max_num_sms=lambda: None,
        get_global_expert_distribution_recorder=lambda: recorder,
        run_mega_routed_experts=lambda *args, **kwargs: kernel_calls.append(kwargs),
    ):
        mega_moe._run_mega_routed(moe, torch.zeros(4, 8), object(), None, 4)
    ((gate,), (kernel,)) = gate_calls, kernel_calls
    assert (gate["dispatch_map"] is slots.kernel_map) == kernel_counts
    assert gate["dispatch_map"] is None or kernel_counts
    assert kernel["slot_ids_in_buffer"] == kernel_counts
    assert kernel["cumulative_local_expert_recv_stats"] is (row if kernel_counts else None)


def test_draft_layers_keep_every_row(decode_group):
    experts = _experts()
    experts.uses_expert_location = False  # a draft layer: not the target's placement
    assert mega_moe.mega_moe_active_slots(experts) is None
    assert mega_moe._mega_moe_num_experts(experts) == EP * ROWS


def test_the_per_rank_shared_slot_does_not_fit_the_store(decode_group):
    with _rank(5), pytest.raises(ValueError, match="enforce-shared-experts-fusion"):
        mega_moe.mega_moe_active_slots(_experts(shared=1))


# The DSpark draft over EP24: 128 experts on every node, so 32 resident rows per rank. With the
# store forced (SGLANG_OPT_DEEPGEMM_MEGA_MOE_ACTIVE_SLOTS=1) its kernel addresses 7 active slots
# per rank, the 168 experts of DeepInfer's EP24 draft kernel, instead of 768 rows.
DRAFT_LAYERS, DRAFT_LOGICAL, DRAFT_ROWS, DRAFT_SLOTS = 3, 128, 32, 7


@pytest.fixture
def draft_store(decode_group, monkeypatch):
    monkeypatch.setenv("SGLANG_OPT_DEEPGEMM_MEGA_MOE_ACTIVE_SLOTS", "1")
    with _rank(5):
        draft = el.init_draft_expert_location_metadata(DRAFT_LAYERS, DRAFT_LOGICAL)
    try:
        yield decode_group, draft
    finally:
        el.set_draft_expert_location_metadata(None)


def _draft_experts(layer):
    experts = _experts(layer=layer, num_rows=DRAFT_ROWS)
    experts.uses_expert_location, experts.is_draft = False, True
    return experts


def test_a_draft_layer_addresses_the_slots_of_its_own_placement(draft_store):
    target, draft = draft_store
    assert draft.active_layout.store and draft.active_layout.slots_per_rank == DRAFT_SLOTS
    experts = _draft_experts(layer=2)
    with _rank(5):
        assert mega_moe._mega_moe_num_experts(experts) == EP * DRAFT_SLOTS == 168
        slots = mega_moe.mega_moe_active_slots(experts)
    # The draft's placement and layer ids, not the target's.
    assert slots.metadata is draft and slots.ids.data_ptr() == draft.active_slot_ids[2].data_ptr()
    rows = draft.active_slots[2, 5]
    held = rows >= 0
    assert bool(held.any())
    assert torch.equal(slots.tensors["mega_l1_alphas"][held].long(), rows[held])
    # What the draft's recorder hands the kernel matches what the kernel addresses
    # (DeepGEMM asserts it: cumulative_local_expert_recv_stats->numel() == num_experts_per_rank).
    with patch.object(ed, "get_device", return_value="cpu"):
        gatherer = ed._MegaMoeSinglePassGatherer(draft, 5)
    assert gatherer.kernel_count_row(2).shape == (DRAFT_SLOTS,)


def test_a_draft_switch_copies_the_drafts_slots_only(draft_store):
    target, draft = draft_store
    with _rank(5):
        target_slots = mega_moe.mega_moe_active_slots(_experts())
        draft_slots = mega_moe.mega_moe_active_slots(_draft_experts(layer=0))
    before = draft.active_slots.clone()
    counts = torch.randint(
        10, 30, (8, DRAFT_LAYERS, DRAFT_LOGICAL), generator=torch.Generator().manual_seed(3)
    ).float()
    counts[:, :, :8] *= 50  # hot experts: extra replicas move the active rows
    extra = active_replicas.resolve_num_extra_experts(DRAFT_LOGICAL, EP, EP)  # 40: 168 = 24 x 7
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{_free_port()}", rank=0, world_size=1
    )
    try:
        with patch.object(target_slots, "refresh", wraps=target_slots.refresh) as target_refresh, \
                patch.object(draft_slots, "refresh", wraps=draft_slots.refresh) as draft_refresh:
            eplb_manager._install_active_replicas(draft, counts, extra, label="draft active set")
    finally:
        dist.destroy_process_group()
    assert draft_refresh.call_count == 1 and target_refresh.call_count == 0
    assert not torch.equal(before, draft.active_slots)
    rows = draft.active_slots[0, 5]
    held = rows >= 0
    assert int(held.sum()) == DRAFT_SLOTS  # 168 active replicas fill every rank's slots
    assert torch.equal(draft_slots.tensors["mega_l1_alphas"][held].long(), rows[held])
