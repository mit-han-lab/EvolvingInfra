# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""``--ep-dispatch-algorithm active``: one shared set of active replicas per logical
expert over a node placement, switched by EPLB without moving weights.

Needs torch and the engine (``decoupled_engine``); skips without them.
"""
import socket
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

import torch.distributed as dist  # noqa: E402

from decoupled_engine.srt.eplb import active_replicas as ar  # noqa: E402
from decoupled_engine.srt.eplb import eplb_manager  # noqa: E402
from decoupled_engine.srt.eplb import expert_location as el  # noqa: E402
from decoupled_engine.srt.eplb.expert_location_dispatch import (  # noqa: E402
    ExpertLocationDispatchInfo,
    topk_ids_logical_to_physical,
)
from decoupled_engine.srt.runtime_context import get_context, get_resources  # noqa: E402

# V4.1-Flash's decode group: 384 experts, 4 GPUs per node, 6 nodes, 96 rows per GPU.
LOGICAL, NNODES, EP, LAYERS = 384, 6, 24, 2
ROWS = LOGICAL // (EP // NNODES)


def _node_placement(layers=LAYERS, seed=0):
    """One node's placement per layer (a random permutation), repeated on every node."""
    gen = torch.Generator().manual_seed(seed)
    node = torch.stack([torch.randperm(LOGICAL, generator=gen) for _ in range(layers)])
    return node.repeat(1, NNODES)


def _skewed_counts(p2l, steps=8, seed=1):
    """Per-step counts ``[steps, layers, logical]`` in which two experts of each
    GPU position (rows 0-1 of every 96) are 20x hotter; returns them per layer."""
    gen = torch.Generator().manual_seed(seed)
    layers = p2l.shape[0]
    counts = torch.randint(10, 30, (steps, layers, LOGICAL), generator=gen).float()
    hot = []
    for layer in range(layers):
        experts = p2l[layer, [row for g in range(4) for row in (g * ROWS, g * ROWS + 1)]]
        counts[:, layer, experts] *= 20
        hot.append(set(experts.tolist()))
    return counts, hot


def _rank_of(slot):
    return slot // ROWS


def _check_map(p2l, layout, active, num_valid):
    """Check the invariants; return the active experts per rank of every layer."""
    assert active.dtype == torch.int32 and num_valid.dtype == torch.int32
    counts = []
    for layer in range(p2l.shape[0]):
        per_rank = torch.zeros(EP, dtype=torch.int64)
        for expert in range(LOGICAL):
            n = int(num_valid[layer, expert])
            assert n >= 1
            slots = active[layer, expert, :n].long()
            assert bool((active[layer, expert, n:] == -1).all())
            assert torch.equal(p2l[layer, slots], torch.full((n,), expert))
            ranks = _rank_of(slots)
            assert len(set(ranks.tolist())) == n  # no two replicas on one rank
            per_rank.index_add_(0, ranks, torch.ones(n, dtype=torch.int64))
        assert int(per_rank.max()) <= layout.slots_per_rank
        counts.append(per_rank.tolist())
    return counts


def test_layout_without_a_kernel_limit_addresses_every_row():
    layout = ar.resolve_active_layout(
        num_logical_experts=LOGICAL, num_physical_experts=EP * ROWS, ep_size=EP,
        num_extra_replicas=EP, mega_moe=False,
    )
    assert (layout.store, layout.slots_per_rank, layout.kernel_experts_per_rank) == (False, 17, ROWS)


def test_mega_moe_addresses_the_active_slots_of_a_group_beyond_its_limit():
    layout = ar.resolve_active_layout(
        num_logical_experts=LOGICAL, num_physical_experts=EP * ROWS, ep_size=EP,
        num_extra_replicas=EP, mega_moe=True,
    )
    # 24 x 96 = 2304 resident rows > 2048: the kernel addresses 24 x 17 = 408 slots,
    # DeepSeek's EP24 decode layout.
    assert layout.store and layout.kernel_experts_per_rank == 17
    assert EP * layout.kernel_experts_per_rank == 408 <= ar.MEGA_MOE_MAX_EXPERTS


def test_groups_within_the_kernel_limit_address_every_row():
    draft = ar.resolve_active_layout(
        num_logical_experts=128, num_physical_experts=EP * 32, ep_size=EP,
        num_extra_replicas=0, mega_moe=True,
    )
    assert not draft.store and draft.kernel_experts_per_rank == 32
    # A prefill node (EP4) and a two-node group (EP8) address their 96 rows.
    node = dict(num_logical_experts=LOGICAL, num_physical_experts=4 * ROWS, ep_size=4,
                num_extra_replicas=4, mega_moe=True)
    assert not ar.resolve_active_layout(**node).store
    # Forcing the store needs fewer slots than rows: a prefill node runs all of them.
    assert not ar.resolve_active_layout(**node, force_store=True).store
    two = dict(num_logical_experts=LOGICAL, num_physical_experts=8 * ROWS, ep_size=8,
               num_extra_replicas=8, mega_moe=True)
    assert ar.resolve_active_layout(**two).kernel_experts_per_rank == ROWS
    forced = ar.resolve_active_layout(**two, force_store=True)
    assert forced.store and forced.kernel_experts_per_rank == 49  # ceil(392 / 8)


def test_active_slots_number_each_ranks_active_rows():
    layout = ar.resolve_active_layout(
        num_logical_experts=LOGICAL, num_physical_experts=EP * ROWS, ep_size=EP,
        num_extra_replicas=EP, mega_moe=True,
    )
    p2l = _node_placement()
    counts, _ = _skewed_counts(p2l)
    active, num_valid = ar.build_active_map(p2l, counts, layout, LOGICAL, num_extra_replicas=EP)
    slots = ar.assign_active_slots(active, layout)
    assert slots.shape == (LAYERS, EP, 17) and slots.dtype == torch.int64
    ids = ar.active_slot_ids(slots, layout)
    assert ids.shape == (LAYERS, EP * ROWS + 1) and bool((ids[:, -1] == -1).all())
    for layer in range(LAYERS):
        physical = active[layer][active[layer] >= 0].long()
        kernel = ids[layer, physical]
        # Every active replica has its own slot on its own rank, within the kernel's 408.
        assert len(set(kernel.tolist())) == len(physical) == LOGICAL + EP
        assert bool((kernel >= 0).all()) and int(kernel.max()) < EP * 17
        assert torch.equal(kernel // 17, physical // ROWS)
        assert torch.equal(slots[layer, kernel // 17, kernel % 17], physical % ROWS)
        inactive = torch.ones(EP * ROWS, dtype=torch.bool)
        inactive[physical] = False
        assert bool((ids[layer, :-1][inactive] == -1).all())
    # The same map gives the same slots on every rank.
    assert torch.equal(ar.assign_active_slots(active.clone(), layout), slots)
    # The active map in the kernel's ids, and the row each kernel expert copies.
    kernel_map = ar.active_kernel_map(active, ids)
    assert kernel_map.dtype == torch.int32 and kernel_map.shape == active.shape
    assert torch.equal(kernel_map < 0, active < 0)
    physical_of = ar.active_slot_physical_ids(slots, layout)
    assert physical_of.shape == (LAYERS, EP * 17)
    held = active >= 0
    for layer in range(LAYERS):
        assert torch.equal(physical_of[layer, kernel_map[layer][held[layer]].long()],
                           active[layer][held[layer]].long())


def test_one_node_runs_each_expert_on_its_only_replica():
    # A prefill node of the node placement: every expert has one row, so the active
    # map is the placement itself and no extra replica fits.
    layout = ar.resolve_active_layout(
        num_logical_experts=LOGICAL, num_physical_experts=4 * ROWS, ep_size=4,
        num_extra_replicas=4, mega_moe=True,
    )
    p2l = _node_placement(seed=4)[:, :LOGICAL]
    counts, _ = _skewed_counts(p2l)
    active, num_valid = ar.build_active_map(p2l, counts, layout, LOGICAL, num_extra_replicas=4)
    assert bool((num_valid == 1).all())
    for layer in range(LAYERS):
        assert torch.equal(p2l[layer, active[layer, :, 0].long()], torch.arange(LOGICAL))


@pytest.mark.parametrize("mega_moe", [False, True])
def test_balanced_start_runs_each_expert_once(mega_moe):
    layout = ar.resolve_active_layout(
        num_logical_experts=LOGICAL, num_physical_experts=EP * ROWS, ep_size=EP,
        num_extra_replicas=EP, mega_moe=mega_moe,
    )
    p2l = _node_placement()
    active, num_valid = ar.build_active_map(p2l, None, layout, LOGICAL, num_extra_replicas=EP)
    assert bool((num_valid == 1).all())
    assert _check_map(p2l, layout, active, num_valid) == [[16] * EP] * LAYERS


@pytest.mark.parametrize("mega_moe", [False, True])
def test_statistics_give_hot_experts_extra_replicas(mega_moe):
    layout = ar.resolve_active_layout(
        num_logical_experts=LOGICAL, num_physical_experts=EP * ROWS, ep_size=EP,
        num_extra_replicas=EP, mega_moe=mega_moe,
    )
    p2l = _node_placement()
    counts, hot = _skewed_counts(p2l)
    active, num_valid = ar.build_active_map(p2l, counts, layout, LOGICAL, num_extra_replicas=EP)
    # 408 = 24 x 17 slots: every rank runs 17 experts, DeepSeek's EP24 decode layout.
    assert _check_map(p2l, layout, active, num_valid) == [[17] * EP] * LAYERS
    for layer in range(LAYERS):
        replicated = set(torch.nonzero(num_valid[layer] > 1).flatten().tolist())
        assert int(num_valid[layer].sum()) == LOGICAL + EP
        assert hot[layer] <= replicated
    again = ar.build_active_map(p2l, counts, layout, LOGICAL, num_extra_replicas=EP)
    assert torch.equal(again[0], active) and torch.equal(again[1], num_valid)


def test_a_long_window_is_summed_into_buckets_of_consecutive_steps():
    counts = torch.randint(0, 9, (100, LAYERS, LOGICAL), generator=torch.Generator().manual_seed(5))
    buckets = ar.bucket_steps(counts)
    assert buckets.shape == (ar.MAX_STEP_BUCKETS, LAYERS, LOGICAL)
    assert torch.equal(buckets.sum(0), counts.sum(0)) and torch.equal(buckets[0], counts[:4].sum(0))
    assert torch.equal(ar.bucket_steps(counts[:8]), counts[:8])
    layout = ar.resolve_active_layout(
        num_logical_experts=LOGICAL, num_physical_experts=EP * ROWS, ep_size=EP,
        num_extra_replicas=EP, mega_moe=True,
    )
    p2l = _node_placement()
    whole = ar.build_active_map(p2l, counts, layout, LOGICAL, num_extra_replicas=EP)
    bucketed = ar.build_active_map(p2l, buckets, layout, LOGICAL, num_extra_replicas=EP)
    assert torch.equal(whole[0], bucketed[0]) and torch.equal(whole[1], bucketed[1])


def test_hot_experts_spread_the_rank_load():
    layout = ar.resolve_active_layout(
        num_logical_experts=LOGICAL, num_physical_experts=EP * ROWS, ep_size=EP,
        num_extra_replicas=EP, mega_moe=True,
    )
    p2l = _node_placement()
    counts, _ = _skewed_counts(p2l)
    start = ar.build_active_map(p2l, None, layout, LOGICAL, num_extra_replicas=EP)
    tuned = ar.build_active_map(p2l, counts, layout, LOGICAL, num_extra_replicas=EP)

    def balance(maps):
        text = ar.describe_active_replicas(*maps, counts, layout)
        return float(text.rsplit(" ", 1)[1])

    assert balance(tuned) < balance(start)


@pytest.mark.parametrize("nnodes", [1, NNODES])
def test_a_node_placement_defaults_to_active_dispatch(monkeypatch, nnodes):
    # With EPLB on, a prefill node of the placement and the decode group both switch
    # active replicas, so neither moves weights away from the shared rows.
    from types import SimpleNamespace

    from decoupled_engine.srt.arg_groups import parallel_hook as hook

    cfg = SimpleNamespace(
        enable_eplb=True, expert_distribution_recorder_mode="stat", ep_placement_scope="node",
        nnodes=nnodes, ep_dispatch_algorithm=None, init_expert_location="trivial",
        ep_join_mode=None, elastic_ep_backend=None, ep_redundant_experts_mode="static",
    )
    monkeypatch.setattr(hook, "resolving_view", lambda _: cfg)
    monkeypatch.setattr(hook, "resolved_view",
                        lambda _: SimpleNamespace(moe_a2a_backend="megamoe", ep_size=4 * nnodes))
    monkeypatch.setattr(hook, "declare_resolution", lambda _args, _by, **fields: vars(cfg).update(fields))
    hook.handle_eplb_and_dispatch(None)
    assert cfg.ep_dispatch_algorithm == "active"
    cfg.ep_placement_scope, cfg.ep_dispatch_algorithm = "group", None
    hook.handle_eplb_and_dispatch(None)
    assert cfg.ep_dispatch_algorithm == "static"
    cfg.ep_dispatch_algorithm = "active"
    with pytest.raises(ValueError):
        hook.handle_eplb_and_dispatch(None)


@pytest.fixture
def decode_group():
    """The decode group with active dispatch, a published node placement on rank 7."""
    config = get_context().override_server_args(
        device="cpu", tp_size=EP, ep_size=EP, nnodes=NNODES, moe_a2a_backend="megamoe",
        ep_placement_scope="node", ep_dispatch_algorithm="active", enable_eplb=True,
    )
    config.install()
    model = el.ModelConfigForExpertLocation(num_layers=LAYERS, num_logical_experts=LOGICAL)
    with patch.object(el.ModelConfigForExpertLocation, "from_model_config", return_value=model):
        p2l = _node_placement()[:, :LOGICAL]
        meta = el.ExpertLocationMetadata.init_by_mapping(None, p2l, moe_ep_rank=7)
    with patch.object(get_resources(), "expert_location_metadata", meta):
        yield meta
    config.restore()


def test_dispatch_goes_to_the_active_replicas_only(decode_group):
    meta = decode_group
    assert meta.num_physical_experts == EP * ROWS
    info = ExpertLocationDispatchInfo.init_new(1)
    assert info.ep_dispatch_algorithm == "active"
    assert torch.equal(info.partial_logical_to_all_physical_map, meta.logical_to_active_physical_map[1])
    logical = torch.randint(0, LOGICAL, (64, 6), generator=torch.Generator().manual_seed(3))
    physical = topk_ids_logical_to_physical(logical, info)
    assert physical.dtype == logical.dtype
    p2l = meta.physical_to_logical_map_cpu[1]
    assert torch.equal(p2l[physical], logical)
    active_slots = set(meta.logical_to_active_physical_map[1].flatten().tolist()) - {-1}
    assert set(physical.flatten().tolist()) <= active_slots
    # Weight loading still sees every resident row of rank 7.
    assert meta.logical_to_all_physical_map_num_valid.max() == 1


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_eplb_switches_the_active_set_in_place_without_moving_weights(decode_group):
    meta = decode_group
    counts, hot = _skewed_counts(meta.physical_to_logical_map_cpu)
    pointers = (
        meta.logical_to_active_physical_map.data_ptr(),
        meta.logical_to_active_physical_map_num_valid.data_ptr(),
    )
    before = meta.logical_to_active_physical_map.clone()
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{_free_port()}", rank=0, world_size=1
    )
    try:
        with patch.object(
            eplb_manager, "update_expert_location_with_recovery", side_effect=AssertionError
        ):
            eplb_manager.EPLBManager._switch_active_replicas(None, counts)
    finally:
        dist.destroy_process_group()
    assert pointers == (
        meta.logical_to_active_physical_map.data_ptr(),
        meta.logical_to_active_physical_map_num_valid.data_ptr(),
    )
    assert not torch.equal(before, meta.logical_to_active_physical_map)
    assert int(meta.logical_to_active_physical_map_num_valid.sum()) == LAYERS * (LOGICAL + EP)
    replicated = torch.nonzero(meta.logical_to_active_physical_map_num_valid[0] > 1).flatten()
    assert hot[0] <= set(replicated.tolist())


def test_a_hot_expert_runs_on_every_node_that_holds_it(decode_group):
    # Every node holds each expert in the same row of the same GPU position. Under
    # Mega MoE (2304 resident rows > its 2048 experts) its replicas may still run on
    # any of the six nodes: no row is tied to the even or the odd nodes.
    meta = decode_group
    p2l = meta.physical_to_logical_map_cpu
    hot = [int(p2l[layer, 0]) for layer in range(LAYERS)]  # row 0 of GPU position 0
    counts = torch.full((8, LAYERS, LOGICAL), 10.0)
    for layer in range(LAYERS):
        counts[:, layer, hot[layer]] = 10_000.0
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{_free_port()}", rank=0, world_size=1
    )
    try:
        eplb_manager.EPLBManager._switch_active_replicas(None, counts)
    finally:
        dist.destroy_process_group()
    for layer in range(LAYERS):
        n = int(meta.logical_to_active_physical_map_num_valid[layer, hot[layer]])
        replicas = meta.logical_to_active_physical_map[layer, hot[layer], :n].long()
        assert sorted(_rank_of(replicas).tolist()) == [0, 4, 8, 12, 16, 20]
