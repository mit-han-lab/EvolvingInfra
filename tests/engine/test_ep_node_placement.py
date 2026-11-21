# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""``--ep-placement-scope node``: one node's expert placement, repeated on every node.

Needs torch and the engine (``decoupled_engine``); skips without them.
"""
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.eplb import expert_location as el  # noqa: E402
from decoupled_engine.srt.runtime_context import get_context  # noqa: E402

LAYERS, LOGICAL = 2, 8
NNODES, EP = 3, 6  # two GPUs per node


@pytest.fixture
def placement():
    """Install an EP group and return a builder of ExpertLocationMetadata."""
    installed = []

    def configure(scope="node", redundant=0, nnodes=NNODES, ep=EP):
        config = get_context().override_server_args(
            device="cpu",
            tp_size=ep,
            ep_size=ep,
            nnodes=nnodes,
            moe_a2a_backend="megamoe",
            ep_placement_scope=scope,
            ep_num_redundant_experts=redundant,
        )
        config.install()
        installed.append(config)

    model = el.ModelConfigForExpertLocation(num_layers=LAYERS, num_logical_experts=LOGICAL)
    with patch.object(el.ModelConfigForExpertLocation, "from_model_config", return_value=model):
        yield configure
    for config in reversed(installed):
        config.restore()


def _units(p2l, per_unit):
    return [p2l[:, start:start + per_unit] for start in range(0, p2l.shape[1], per_unit)]


def test_physical_count_is_one_node_times_nodes(placement):
    placement(redundant=0)
    assert el.num_placement_units() == NNODES
    assert el.num_physical_routed_experts(LOGICAL) == 24
    placement(redundant=2)
    assert el.num_physical_routed_experts(LOGICAL) == 30
    placement(scope="group", redundant=4)
    assert el.num_placement_units() == 1
    assert el.num_physical_routed_experts(LOGICAL) == 12


@pytest.mark.parametrize("redundant", [0, 2])
def test_trivial_placement_repeats_on_every_node(placement, redundant):
    placement(redundant=redundant)
    per_node = LOGICAL + redundant
    meta = el.ExpertLocationMetadata.init_trivial(None, moe_ep_rank=0)
    p2l = meta.physical_to_logical_map_cpu
    assert tuple(p2l.shape) == (LAYERS, NNODES * per_node)
    expected = (torch.arange(per_node) % LOGICAL).repeat(LAYERS, 1)
    for unit in _units(p2l, per_node):
        assert torch.equal(unit, expected)


def test_one_node_map_is_repeated(placement):
    placement()
    node_map = torch.stack([torch.randperm(LOGICAL, generator=torch.Generator().manual_seed(s))
                            for s in range(LAYERS)])
    meta = el.ExpertLocationMetadata.init_by_mapping(None, node_map, moe_ep_rank=0)
    for unit in _units(meta.physical_to_logical_map_cpu, LOGICAL):
        assert torch.equal(unit, node_map)


@pytest.mark.parametrize("redundant", [0, 2])
def test_every_rank_loads_each_of_its_rows_once(placement, redundant):
    # FusedMoE.weight_loader loads logical e into logical_to_all_physical(layer, e) and
    # keeps the slots inside the rank's range: every physical slot is filled exactly once.
    placement(redundant=redundant)
    num_physical = NNODES * (LOGICAL + redundant)
    per_rank = num_physical // EP
    for layer in range(LAYERS):
        loaded = {}
        for rank in range(EP):
            meta = el.ExpertLocationMetadata.init_trivial(None, moe_ep_rank=rank)
            for expert in range(LOGICAL):
                for slot in meta.logical_to_all_physical(layer, expert):
                    if rank * per_rank <= slot < (rank + 1) * per_rank:
                        assert slot not in loaded
                        loaded[slot] = expert
        p2l = meta.physical_to_logical_map_cpu[layer].tolist()
        assert loaded == {slot: p2l[slot] for slot in range(num_physical)}


def test_group_scope_is_unchanged(placement):
    placement(scope="group", redundant=4)
    meta = el.ExpertLocationMetadata.init_trivial(None, moe_ep_rank=0)
    assert torch.equal(meta.physical_to_logical_map_cpu, (torch.arange(12) % LOGICAL).repeat(LAYERS, 1))


@pytest.fixture
def v41_counts():
    """V4.1-Flash's shape (384 experts, 4 GPUs per node) and per-step counts."""
    model = el.ModelConfigForExpertLocation(num_layers=LAYERS, num_logical_experts=384)
    counts = torch.randint(1, 1000, (4, LAYERS, 384), generator=torch.Generator().manual_seed(2))
    installed = []

    def placement(nnodes):
        config = get_context().override_server_args(
            device="cpu", tp_size=4 * nnodes, ep_size=4 * nnodes, nnodes=nnodes,
            moe_a2a_backend="megamoe", ep_placement_scope="node",
        )
        config.install()
        installed.append(config)
        with patch.object(el.ModelConfigForExpertLocation, "from_model_config", return_value=model):
            meta = el.ExpertLocationMetadata.init_by_eplb(None, counts, moe_ep_rank=0)
        config.restore()
        return meta.physical_to_logical_map_cpu

    yield placement, counts.sum(0)
    for config in reversed(installed):
        config.restore()


def test_a_prefill_node_and_the_decode_group_hold_the_same_rows(v41_counts):
    placement, _ = v41_counts
    prefill, decode = placement(1), placement(6)
    assert prefill.shape == (LAYERS, 384) and decode.shape == (LAYERS, 6 * 384)
    for unit in _units(decode, 384):
        assert torch.equal(unit, prefill)


def test_the_hottest_third_of_a_gpu_sits_in_the_rows_every_node_addresses(v41_counts):
    placement, load = v41_counts
    p2l = placement(1)
    for layer in range(LAYERS):
        for gpu in range(4):
            rows = p2l[layer, gpu * 96 : (gpu + 1) * 96]
            weights = load[layer, rows]
            assert int(weights[32:64].min()) >= int(torch.cat([weights[:32], weights[64:]]).max())
            first, last = int(weights[:32].sum()), int(weights[64:].sum())
            assert abs(first - last) <= int(weights.max())  # dealt alternately: about even


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_counts_on_the_device_place_one_node_and_repeat_it():
    # The engine moves the counts to its device; DeepSeek's EPLB returns the map on the CPU.
    model = el.ModelConfigForExpertLocation(num_layers=LAYERS, num_logical_experts=384)
    counts = torch.randint(1, 1000, (4, LAYERS, 384), generator=torch.Generator().manual_seed(2))
    config = get_context().override_server_args(
        device="cuda", tp_size=8, ep_size=8, nnodes=2, moe_a2a_backend="megamoe", ep_placement_scope="node",
    )
    config.install()
    try:
        with patch.object(el.ModelConfigForExpertLocation, "from_model_config", return_value=model):
            meta = el.ExpertLocationMetadata.init_by_eplb(None, counts, moe_ep_rank=0)
    finally:
        config.restore()
    first, second = _units(meta.physical_to_logical_map_cpu, 384)
    assert torch.equal(first, second) and sorted(first[0].tolist()) == list(range(384))


def test_counts_place_one_node_and_repeat_it(placement):
    placement()
    counts = torch.arange(1, LOGICAL + 1, dtype=torch.int64).repeat(LAYERS, 1)
    meta = el.ExpertLocationMetadata.init_by_eplb(None, counts, moe_ep_rank=0)
    units = _units(meta.physical_to_logical_map_cpu, LOGICAL)
    assert len(units) == NNODES
    for unit in units:
        assert torch.equal(unit, units[0])
        assert sorted(unit[0].tolist()) == list(range(LOGICAL))
