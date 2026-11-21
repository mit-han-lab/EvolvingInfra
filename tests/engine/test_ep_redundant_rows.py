# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""``--ep-redundant-experts-mode runtime``: redundant rows around one base placement per
node, rewritten from the live load with copies inside the node; DeepInfer's EPLB
algorithm (``deepinfer_global``) and its in-node shuffle.

Needs torch and the engine (``decoupled_engine``); skips without them.
"""
import random
import socket
from types import SimpleNamespace
from unittest.mock import patch

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

import torch.distributed as dist  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from decoupled_engine.srt.eplb import eplb_algorithms, eplb_manager  # noqa: E402
from decoupled_engine.srt.eplb import expert_location as el  # noqa: E402
from decoupled_engine.srt.eplb import node_shuffle as ns  # noqa: E402
from decoupled_engine.srt.eplb import redundant_rows as rr  # noqa: E402
from decoupled_engine.srt.eplb.eplb_algorithms import deepinfer_global  # noqa: E402
from decoupled_engine.srt.runtime_context import get_context, get_resources  # noqa: E402

LAYERS, LOGICAL, GPUS, R = 3, 32, 4, 2  # 8 base rows per GPU, then 2 redundant rows
BASE_ROWS = LOGICAL // GPUS


def _base(seed=0):
    """``[layers, gpus, base rows]``: a random base per layer."""
    gen = torch.Generator().manual_seed(seed)
    return np.stack(
        [torch.randperm(LOGICAL, generator=gen).numpy().reshape(GPUS, BASE_ROWS) for _ in range(LAYERS)]
    )


def _counts(seed=1, hot=(3, 5), buckets=6, factor=30):
    """``[buckets, layers, logical]`` with ``hot`` experts ``factor`` times hotter."""
    gen = torch.Generator().manual_seed(seed)
    counts = torch.randint(10, 30, (buckets, LAYERS, LOGICAL), generator=gen).double()
    counts[:, :, list(hot)] *= factor
    return counts.numpy()


def _peak_sum(counts, node_map):
    """Summed over buckets and layers: the busiest GPU's load."""
    fractions = rr.replica_fractions(node_map, LOGICAL, GPUS)
    return float(np.einsum("ble,leg->blg", counts, fractions).max(-1).sum())


def _check_rows(rows, base_gpu):
    assert rows.shape == (LAYERS, GPUS, R) and (rows >= 0).all()
    for layer in range(LAYERS):
        for gpu in range(GPUS):
            experts = rows[layer, gpu].tolist()
            assert len(set(experts)) == R  # one replica of an expert per GPU
            assert all(base_gpu[layer, e] != gpu for e in experts)  # never a GPU's own base expert


# --- DeepInfer's algorithm ----------------------------------------------------------------


def test_deepinfer_global_separates_experts_that_peak_together():
    # Experts 0 and 1 are hot in step 0, experts 2 and 3 in step 1: summed over the window all
    # four weigh the same, but only experts that peak in different steps may share a rank.
    tokens = torch.ones(2, 1, 8)
    tokens[0, 0, [0, 1]] = 100
    tokens[1, 0, [2, 3]] = 100
    p2l, _, count = deepinfer_global.rebalance_experts_global(tokens, 8, 4)
    rank = {int(e): slot // 4 for slot, e in enumerate(p2l[0].tolist())}
    assert rank[0] != rank[1] and rank[2] != rank[3]
    assert count.tolist() == [[1] * 8]


def test_deepinfer_global_replicates_the_hottest_expert():
    tokens = torch.ones(4, 1, 8)
    tokens[:, 0, 5] = 50
    p2l, l2p, count = deepinfer_global.rebalance_experts_global(tokens, 10, 5)
    assert int(count[0, 5]) == 3 and int(count.sum()) == 10
    for expert in range(8):
        slots = [s for s in l2p[0, expert].tolist() if s >= 0]
        assert len(slots) == int(count[0, expert])
        assert all(int(p2l[0, s]) == expert for s in slots)


def test_deepinfer_global_is_an_eplb_algorithm():
    tokens = torch.randint(1, 100, (4, 2, 8)).float()
    algorithm = eplb_algorithms.compute_algorithm("deepinfer_global", num_groups=None, num_nodes=1)
    p2l, l2p, count = eplb_algorithms.rebalance_experts(
        tokens, 12, 3, num_groups=None, num_nodes=1, algorithm=algorithm
    )
    assert p2l.dtype == l2p.dtype == count.dtype == torch.int64
    assert p2l.shape == (2, 12) and int(count.sum()) == 24


# --- the planner ------------------------------------------------------------------------------


def test_redundant_rows_copy_experts_of_other_gpus():
    base = _base()
    base_gpu = rr.base_gpu_of(base, LOGICAL)
    rows = rr.plan_redundant_rows(_counts(), base_gpu, np.full((LAYERS, GPUS, R), -1))
    _check_rows(rows, base_gpu)
    again = rr.plan_redundant_rows(_counts(), base_gpu, np.full((LAYERS, GPUS, R), -1))
    assert np.array_equal(rows, again)  # deterministic: every rank's plan would agree


def test_the_same_counts_move_no_row():
    base_gpu = rr.base_gpu_of(_base(), LOGICAL)
    first = rr.plan_redundant_rows(_counts(), base_gpu, rr.trivial_redundant_rows(base_gpu, GPUS, R))
    second = rr.plan_redundant_rows(_counts(), base_gpu, first)
    assert np.array_equal(first, second)


def test_hot_experts_get_copies_and_the_busiest_gpu_carries_less():
    base = _base()
    base_gpu = rr.base_gpu_of(base, LOGICAL)
    counts = _counts(hot=(3, 5, 11))
    rows = rr.plan_redundant_rows(counts, base_gpu, np.full((LAYERS, GPUS, R), -1))
    for layer in range(LAYERS):
        held = set(rows[layer].flatten().tolist())
        assert {3, 5, 11} <= held
    no_rows = rr.compose_node_map(base, np.zeros((LAYERS, GPUS, 0), dtype=np.int64))
    assert _peak_sum(counts, rr.compose_node_map(base, rows)) < _peak_sum(counts, no_rows)


def test_trivial_rows_and_the_layout_round_trip():
    base = _base()
    base_gpu = rr.base_gpu_of(base, LOGICAL)
    rows = rr.trivial_redundant_rows(base_gpu, GPUS, R)
    _check_rows(rows, base_gpu)
    again_base, again_rows = rr.split_node_map(rr.compose_node_map(base, rows), GPUS, R)
    assert np.array_equal(again_base, base) and np.array_equal(again_rows, rows)
    with pytest.raises(ValueError):
        rr.base_gpu_of(np.zeros_like(base), LOGICAL)  # a base must hold every expert once


# --- DeepInfer's in-node shuffle: the plan, run for every rank ------------------------------------


def _run_plans(origin, current, num_local, num_ranks):
    """What the ranks hold after running their plans: every mirror is filled before any rank writes."""
    weights = [list(origin[r * num_local : (r + 1) * num_local]) for r in range(num_ranks)]
    plans = [ns.plan_layer(origin, current, num_local, r, num_ranks) for r in range(num_ranks)]
    mirrors = [[weights[r][s] for s in plans[r].mirror_sources] for r in range(num_ranks)]
    for r, plan in enumerate(plans):
        for dst, row in plan.intra:
            weights[r][dst] = mirrors[r][row]
        for dst, sender, row in plan.reads:
            weights[r][dst] = mirrors[sender][row]
        for dst, src in plan.fixups:
            weights[r][dst] = weights[r][src]
    return [e for w in weights for e in w], max(p.max_mirror_rows for p in plans)


def test_a_rewrite_of_redundant_rows_reaches_the_new_rows_with_a_small_mirror():
    base = _base()
    base_gpu = rr.base_gpu_of(base, LOGICAL)
    start = rr.trivial_redundant_rows(base_gpu, GPUS, R)
    new = rr.plan_redundant_rows(_counts(), base_gpu, start)
    origin, current = rr.compose_node_map(base, start), rr.compose_node_map(base, new)
    for layer in range(LAYERS):
        got, mirror_rows = _run_plans(origin[layer].tolist(), current[layer].tolist(), BASE_ROWS + R, GPUS)
        assert got == current[layer].tolist()
        assert mirror_rows <= GPUS * R


def test_the_shuffle_plan_also_handles_a_full_re_placement():
    rng = random.Random(0)
    num_local = BASE_ROWS + R
    for _ in range(20):
        origin = [rng.randrange(LOGICAL) for _ in range(GPUS * num_local)]
        current = [rng.choice(origin) for _ in range(GPUS * num_local)]
        got, _ = _run_plans(origin, current, num_local, GPUS)
        assert got == current


# --- the engine's placement metadata -------------------------------------------------------------


@pytest.fixture
def runtime():
    """Install an EP group with runtime redundant rows; return a builder."""
    installed = []

    def configure(nnodes=1, redundant=GPUS * R):
        config = get_context().override_server_args(
            device="cpu", tp_size=GPUS * nnodes, ep_size=GPUS * nnodes, nnodes=nnodes,
            moe_a2a_backend="megamoe", ep_placement_scope="node", ep_dispatch_algorithm="active",
            ep_num_redundant_experts=redundant, ep_redundant_experts_mode="runtime",
        )
        config.install()
        installed.append(config)

    model = el.ModelConfigForExpertLocation(num_layers=LAYERS, num_logical_experts=LOGICAL)
    with patch.object(el.ModelConfigForExpertLocation, "from_model_config", return_value=model):
        yield configure
    for config in reversed(installed):
        config.restore()


def test_a_one_node_engine_holds_base_rows_then_redundant_rows_all_active(runtime):
    runtime()
    assert el.num_redundant_rows_per_rank() == R and el.rewrites_redundant_rows()
    meta = el.ExpertLocationMetadata.init_trivial(None, moe_ep_rank=0)
    p2l = meta.physical_to_logical_map_cpu.numpy()
    assert p2l.shape == (LAYERS, GPUS * (BASE_ROWS + R))
    base, rows = rr.split_node_map(p2l, GPUS, R)
    _check_rows(rows, rr.base_gpu_of(base, LOGICAL))
    # Every replica is active, in a width of one per GPU.
    assert meta.logical_to_active_physical_map.shape == (LAYERS, LOGICAL, GPUS)
    replicas = torch.from_numpy(rr.replica_fractions(p2l, LOGICAL, GPUS) > 0).sum(-1)
    assert torch.equal(meta.logical_to_active_physical_map_num_valid.long(), replicas)


def test_a_prefill_node_and_the_decode_group_start_with_the_same_rows(runtime):
    counts = torch.randint(1, 1000, (6, LAYERS, LOGICAL), generator=torch.Generator().manual_seed(4))
    runtime(nnodes=1)
    one_node = el.ExpertLocationMetadata.init_by_eplb(None, counts, moe_ep_rank=0)
    runtime(nnodes=6)
    assert el.num_redundant_rows_per_rank() == R and not el.rewrites_redundant_rows()
    decode = el.ExpertLocationMetadata.init_by_eplb(None, counts, moe_ep_rank=0)
    unit = GPUS * (BASE_ROWS + R)
    node = one_node.physical_to_logical_map_cpu
    for start in range(0, decode.physical_to_logical_map_cpu.shape[1], unit):
        assert torch.equal(decode.physical_to_logical_map_cpu[:, start : start + unit], node)
    # The decode group keeps choosing active replicas among base and redundant rows.
    assert decode.logical_to_active_physical_map_num_valid.sum() < decode.num_physical_experts * LAYERS


@pytest.mark.parametrize("nnodes,rank", [(1, 0), (1, 3), (6, 0), (6, 13)])
def test_the_vectorized_replica_lists_match_the_loop(runtime, nnodes, rank):
    runtime(nnodes=nnodes)
    p2l = el.ExpertLocationMetadata.init_trivial(None, moe_ep_rank=rank).physical_to_logical_map_cpu
    ep = GPUS * nnodes
    loop = el._compute_logical_to_all_physical_map(p2l, LOGICAL, ep, rank)
    loop = F.pad(loop, (0, p2l.shape[1] - loop.shape[-1]), value=-1)
    assert torch.equal(el.logical_to_all_physical_map_vectorized(p2l, LOGICAL, ep, rank), loop)


def test_installing_new_rows_keeps_the_storage(runtime):
    runtime()
    meta = el.ExpertLocationMetadata.init_trivial(None, moe_ep_rank=0)
    tensors = (
        meta.physical_to_logical_map, meta.physical_to_logical_map_cpu,
        meta.logical_to_all_physical_map, meta.logical_to_all_physical_map_num_valid,
        meta.logical_to_active_physical_map, meta.logical_to_active_physical_map_num_valid,
    )
    pointers = [t.data_ptr() for t in tensors]
    base, rows = rr.split_node_map(meta.physical_to_logical_map_cpu.numpy(), GPUS, R)
    new = torch.from_numpy(rr.compose_node_map(base, rr.plan_redundant_rows(_counts(), rr.base_gpu_of(base, LOGICAL), rows)))
    meta.set_redundant_rows(new)
    assert [t.data_ptr() for t in tensors] == pointers  # captured CUDA graphs see the new rows
    assert torch.equal(meta.physical_to_logical_map_cpu, new)
    fresh = el.ExpertLocationMetadata.init_by_mapping(None, new, moe_ep_rank=0)
    assert torch.equal(meta.logical_to_all_physical_map_cpu, fresh.logical_to_all_physical_map_cpu)
    assert torch.equal(meta.logical_to_active_physical_map, fresh.logical_to_active_physical_map)


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_a_rebalance_follows_a_shift_of_the_hot_experts_inside_the_node(runtime):
    # A one-node engine with r = 0 holds each expert once, so its EPLB cannot replicate a hot
    # expert; with runtime redundant rows a rebalance copies the new hot experts in.
    runtime()
    meta = el.ExpertLocationMetadata.init_trivial(None, moe_ep_rank=0)
    origin = meta.physical_to_logical_map_cpu.clone()
    hot = (7, 17, 26)
    counts = torch.from_numpy(_counts(hot=hot)).float()
    calls = []
    shuffle = SimpleNamespace(shuffle=lambda o, c, w, ids: calls.append((o.clone(), c.clone(), list(ids))) or 0)
    manager = SimpleNamespace(
        _node_shuffle=shuffle,
        _get_model=lambda: SimpleNamespace(routed_experts_weights_of_layer={l: [] for l in range(LAYERS)}),
    )
    pointer = meta.logical_to_active_physical_map.data_ptr()
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{_free_port()}", rank=0, world_size=1)
    try:
        with patch.object(get_resources(), "expert_location_metadata", meta), patch.object(
            eplb_manager, "update_expert_location_with_recovery", side_effect=AssertionError
        ):
            eplb_manager.EPLBManager._rewrite_redundant_rows(manager, counts)
    finally:
        dist.destroy_process_group()
    (shuffled_from, shuffled_to, layer_ids), = calls
    assert torch.equal(shuffled_from, origin) and layer_ids == list(range(LAYERS))
    assert torch.equal(shuffled_to, meta.physical_to_logical_map_cpu)
    base_before, _ = rr.split_node_map(origin.numpy(), GPUS, R)
    base_after, rows = rr.split_node_map(shuffled_to.numpy(), GPUS, R)
    assert np.array_equal(base_before, base_after)  # the base rows never move
    for layer in range(LAYERS):
        assert set(hot) <= set(rows[layer].flatten().tolist())
        assert all(int(meta.logical_to_active_physical_map_num_valid[layer, e]) >= 2 for e in hot)
    assert meta.logical_to_active_physical_map.data_ptr() == pointer


def test_runtime_rows_need_the_node_scope_and_whole_rows(monkeypatch):
    from decoupled_engine.srt.arg_groups import parallel_hook as hook

    cfg = SimpleNamespace(
        enable_eplb=True, expert_distribution_recorder_mode="stat", ep_placement_scope="node",
        nnodes=1, ep_dispatch_algorithm=None, init_expert_location="trivial", ep_join_mode=None,
        elastic_ep_backend=None, ep_redundant_experts_mode="runtime", ep_num_redundant_experts=16,
    )
    monkeypatch.setattr(hook, "resolving_view", lambda _: cfg)
    monkeypatch.setattr(hook, "resolved_view", lambda _: SimpleNamespace(moe_a2a_backend="megamoe", ep_size=4))
    monkeypatch.setattr(hook, "declare_resolution", lambda _args, _by, **fields: vars(cfg).update(fields))
    hook.handle_eplb_and_dispatch(None)
    assert cfg.ep_dispatch_algorithm == "active"
    cfg.ep_num_redundant_experts = 6  # not a whole number of rows per GPU
    with pytest.raises(ValueError):
        hook.handle_eplb_and_dispatch(None)
    cfg.ep_num_redundant_experts, cfg.ep_placement_scope, cfg.ep_dispatch_algorithm = 16, "group", None
    with pytest.raises(ValueError):
        hook.handle_eplb_and_dispatch(None)
