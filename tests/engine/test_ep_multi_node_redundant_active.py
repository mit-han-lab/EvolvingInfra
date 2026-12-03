# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Multi-node intra-node redundant-row rewrite for EP active-replica dispatch
(``SGLANG_OPT_DECODE_NODE_REDUNDANT_ROW_REWRITE``).

Verifies that each node rewrites only its R intra-node redundant rows per GPU
(base rows untouched on every node, zero cross-node weight moves), that active
replicas respect the fixed CUDA-graph buffer width and per-rank slot limits,
and that 4-quarter rank load imbalance collapses to ~1.01-1.05 max/mean.

Needs torch, numpy, and the engine (``decoupled_engine``); skips without them.
"""

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.environ import envs  # noqa: E402
from decoupled_engine.srt.eplb import active_replicas as ar  # noqa: E402
from decoupled_engine.srt.eplb import expert_location as el  # noqa: E402
from decoupled_engine.srt.eplb import node_shuffle as ns  # noqa: E402
from decoupled_engine.srt.eplb import redundant_rows as rr  # noqa: E402


def _make_node_p2l(layers: int, logical: int, gpus: int, r: int, nnodes: int, seed: int = 0):
    """Build [layers, nnodes * gpus * (logical // gpus + r)] with identical base
    rows per node and trivial initial redundant rows."""
    gen = torch.Generator().manual_seed(seed)
    base_rows = logical // gpus
    base = np.stack(
        [
            torch.randperm(logical, generator=gen).numpy().reshape(gpus, base_rows)
            for _ in range(layers)
        ]
    )
    base_gpu = rr.base_gpu_of(base, logical)
    triv = rr.trivial_redundant_rows(base_gpu, gpus, r)
    node_map = rr.compose_node_map(base, triv)
    p2l = torch.from_numpy(np.tile(node_map, (1, nnodes)).astype(np.int64))
    return p2l, base, base_gpu


def _check_all_invariants(
    p2l_new: torch.Tensor,
    base_orig: np.ndarray,
    base_gpu: np.ndarray,
    active: torch.Tensor,
    num_valid: torch.Tensor,
    layout: ar.ActiveLayout,
    logical: int,
    gpus: int,
    r: int,
    active_width: int,
):
    layers, num_phys = p2l_new.shape
    nnodes = layout.ep_size // gpus
    rows = layout.rows_per_rank
    base_rows = rows - r
    assert num_phys == layout.ep_size * rows
    assert active.shape == (layers, logical, active_width) and active.dtype == torch.int32
    assert num_valid.shape == (layers, logical) and num_valid.dtype == torch.int32

    p2l_4d = p2l_new.cpu().numpy().reshape(layers, nnodes, gpus, rows)
    # 1. Base rows are strictly unchanged on every node (Pillar 1 + Pillar 2).
    for n in range(nnodes):
        assert np.array_equal(p2l_4d[:, n, :, :base_rows], base_orig)

    # 2. Every GPU's R redundant rows hold R distinct non-home experts.
    for l_idx in range(layers):
        for n_idx in range(nnodes):
            for g_idx in range(gpus):
                red = p2l_4d[l_idx, n_idx, g_idx, base_rows:].tolist()
                assert len(red) == r and len(set(red)) == r
                assert all(0 <= e < logical for e in red)
                assert all(int(base_gpu[l_idx, e]) != g_idx for e in red)

    # 3. Every active replica points to a matching physical slot on distinct ranks.
    p2l_cpu = p2l_new.cpu()
    for l_idx in range(layers):
        per_rank = torch.zeros(layout.ep_size, dtype=torch.int64)
        for e_idx in range(logical):
            nv = int(num_valid[l_idx, e_idx])
            assert 1 <= nv <= active_width
            slots = active[l_idx, e_idx, :nv].long()
            assert bool((active[l_idx, e_idx, nv:] == -1).all())
            assert torch.equal(p2l_cpu[l_idx, slots], torch.full((nv,), e_idx, dtype=p2l_cpu.dtype))
            ranks = slots // rows
            assert len(set(ranks.tolist())) == nv
            per_rank.index_add_(0, ranks, torch.ones(nv, dtype=torch.int64))
        assert int(per_rank.max()) <= layout.slots_per_rank


def test_env_flag_defaults_off():
    assert envs.SGLANG_OPT_DECODE_NODE_REDUNDANT_ROW_REWRITE.default is False
    assert callable(el.rewrites_multi_node_redundant_rows)
    assert callable(ar.build_active_map_with_redundant_rows)


@pytest.mark.parametrize(
    ("nnodes", "extra", "slots"),
    [
        (6, 24, 17),  # 6P:6D EP24 (384 + 24 = 408 = 24 * 17)
        (5, 36, 21),  # 7P:5D EP20 (384 + 36 = 420 = 20 * 21)
        (2, 8, 49),   # 2-node EP8  (384 + 8 = 392 = 8 * 49)
    ],
)
def test_multi_node_redundant_active_beats_static_and_preserves_invariants(nnodes, extra, slots):
    layers, logical, gpus, r = 6, 384, 4, 4
    ep = nnodes * gpus
    rows = logical // gpus + r
    active_width = 2 * nnodes
    layout = ar.ActiveLayout(ep_size=ep, rows_per_rank=rows, slots_per_rank=slots, store=True)
    p2l, base, base_gpu = _make_node_p2l(layers, logical, gpus, r, nnodes, seed=7)

    # Strongly quarter-skewed Zipf counts (mimicking real DSv4.1-Flash decode load).
    rng = np.random.default_rng(123)
    toks = np.zeros((8, layers, logical), dtype=np.float64)
    for l_idx in range(layers):
        w = 1.0 / (np.arange(1, logical + 1) ** 1.1)
        rng.shuffle(w)
        # Boost quarter 0 by 1.5x so quarter-trapped static active_replicas > 1.75.
        q0 = base_gpu[l_idx] == 0
        w[q0] *= 1.5
        toks[:, l_idx, :] = w[None, :] * rng.lognormal(0.0, 0.15, size=(8, logical)) * 1e4
    counts_t = torch.from_numpy(toks)

    base_active, base_valid = ar.build_active_map(p2l, counts_t, layout, logical, extra)
    lb_static = ar._rank_load_balance(base_active, base_valid, counts_t.sum(0).float(), layout)

    new_p2l, new_active, new_valid = ar.build_active_map_with_redundant_rows(
        p2l, counts_t, layout, logical, extra, gpus, r, active_width
    )
    _check_all_invariants(
        new_p2l, base, base_gpu, new_active, new_valid, layout, logical, gpus, r, active_width
    )
    lb_new = ar._rank_load_balance(new_active, new_valid, counts_t.sum(0).float(), layout)

    assert lb_static > 1.35
    assert lb_new < 1.08, f"expected near-1.0 balance, got {lb_new:.4f} (static {lb_static:.4f})"

    # Determinism & stickiness: re-running with the same counts changes zero redundant rows.
    again_p2l, again_active, again_valid = ar.build_active_map_with_redundant_rows(
        new_p2l, counts_t, layout, logical, extra, gpus, r, active_width
    )
    assert torch.equal(again_p2l, new_p2l)
    assert torch.equal(again_active, new_active)
    assert torch.equal(again_valid, new_valid)


def test_extreme_single_quarter_load_and_intra_node_shuffle_plans():
    layers, logical, gpus, r, nnodes = 4, 384, 4, 4, 6
    ep, rows, slots, extra = nnodes * gpus, logical // gpus + r, 17, 24
    active_width = 2 * nnodes
    layout = ar.ActiveLayout(ep_size=ep, rows_per_rank=rows, slots_per_rank=slots, store=True)
    p2l, base, base_gpu = _make_node_p2l(layers, logical, gpus, r, nnodes, seed=99)

    # Adversarial: 99% of load concentrated on quarter 0.
    toks = np.ones((4, layers, logical), dtype=np.float64)
    for l_idx in range(layers):
        toks[:, l_idx, base_gpu[l_idx] == 0] = 500.0
    counts_t = torch.from_numpy(toks)

    new_p2l, new_active, new_valid = ar.build_active_map_with_redundant_rows(
        p2l, counts_t, layout, logical, extra, gpus, r, active_width
    )
    _check_all_invariants(
        new_p2l, base, base_gpu, new_active, new_valid, layout, logical, gpus, r, active_width
    )
    assert not torch.equal(new_p2l, p2l), "extreme single-quarter load should rewrite redundant rows"
    base_active, base_valid = ar.build_active_map(p2l, counts_t, layout, logical, extra)
    lb_static = ar._rank_load_balance(base_active, base_valid, counts_t.sum(0).float(), layout)
    lb_new = ar._rank_load_balance(new_active, new_valid, counts_t.sum(0).float(), layout)
    assert lb_new < lb_static * 0.85, f"expected big drop on 1-quarter skew: {lb_new:.4f} vs {lb_static:.4f}"

    # Verify every node's intra-node NodeShuffle plan moves weights strictly within the 4 GPUs
    # of that node, never exceeds the gpus * r mirror budget, and yields the exact new_p2l weights.
    node_slots = gpus * rows
    for n_idx in range(nnodes):
        lo, hi = n_idx * node_slots, (n_idx + 1) * node_slots
        for l_idx in range(layers):
            orig = p2l[l_idx, lo:hi].tolist()
            curr = new_p2l[l_idx, lo:hi].tolist()
            weights = [list(orig[g * rows : (g + 1) * rows]) for g in range(gpus)]
            plans = [ns.plan_layer(orig, curr, rows, g, gpus) for g in range(gpus)]
            assert all(p.max_mirror_rows <= gpus * r for p in plans)
            mirrors = [[weights[g][s] for s in plans[g].mirror_sources] for g in range(gpus)]
            for g, plan in enumerate(plans):
                for dst, mrow in plan.intra:
                    weights[g][dst] = mirrors[g][mrow]
                for dst, sender, mrow in plan.reads:
                    weights[g][dst] = mirrors[sender][mrow]
                for dst, src in plan.fixups:
                    weights[g][dst] = weights[g][src]
            assert [e for row in weights for e in row] == curr


def test_set_redundant_rows_with_explicit_active_replicas_preserves_storage():
    layers, logical, gpus, r, nnodes = 2, 32, 4, 2, 2
    ep, rows, slots, extra = nnodes * gpus, logical // gpus + r, 5, 8
    active_width = 2 * nnodes
    layout = ar.ActiveLayout(ep_size=ep, rows_per_rank=rows, slots_per_rank=slots, store=True)
    p2l, base, base_gpu = _make_node_p2l(layers, logical, gpus, r, nnodes, seed=11)

    # Construct ExpertLocationMetadata directly with fixed-width active buffers.
    all_phys = el.logical_to_all_physical_map_vectorized(
        p2l, num_logical_experts=logical, ep_size=ep, moe_ep_rank=None
    )
    all_phys_padded = torch.nn.functional.pad(
        all_phys, (0, ep * rows - all_phys.shape[-1]), value=-1
    )
    init_active, init_valid = ar.build_active_map(p2l, None, layout, logical, 0)
    assert init_active.shape[-1] == active_width
    init_slots = ar.assign_active_slots(init_active, layout)
    init_slot_ids = ar.active_slot_ids(init_slots, layout)
    meta = el.ExpertLocationMetadata(
        physical_to_logical_map=p2l.clone(),
        physical_to_logical_map_cpu=p2l.clone(),
        logical_to_all_physical_map=all_phys_padded.clone(),
        logical_to_all_physical_map_cpu=all_phys_padded.clone(),
        logical_to_all_physical_map_num_valid=(all_phys != -1).sum(-1),
        ep_size=ep,
        logical_to_rank_dispatch_physical_map=None,
        logical_to_active_physical_map=init_active.clone(),
        logical_to_active_physical_map_num_valid=init_valid.clone(),
        active_layout=layout,
        active_slots=init_slots.clone(),
        active_slot_ids=init_slot_ids.clone(),
        logical_to_active_kernel_map=ar.active_kernel_map(init_active, init_slot_ids).clone(),
        active_slot_physical_ids=ar.active_slot_physical_ids(init_slots, layout).clone(),
        moe_ep_rank=None,
    )
    ptrs_before = (
        meta.physical_to_logical_map.data_ptr(),
        meta.logical_to_active_physical_map.data_ptr(),
        meta.logical_to_active_kernel_map.data_ptr(),
        meta.active_slot_physical_ids.data_ptr(),
    )

    toks = torch.ones((4, layers, logical), dtype=torch.float64)
    toks[:, :, base_gpu[0] == 0] = 50.0
    new_p2l, new_active, new_valid = ar.build_active_map_with_redundant_rows(
        p2l, toks, layout, logical, extra, gpus, r, active_width
    )
    meta.set_redundant_rows(new_p2l, active_replicas=(new_active, new_valid))

    # All CUDA-graph-observed buffers must keep identical storage addresses.
    assert (
        meta.physical_to_logical_map.data_ptr(),
        meta.logical_to_active_physical_map.data_ptr(),
        meta.logical_to_active_kernel_map.data_ptr(),
        meta.active_slot_physical_ids.data_ptr(),
    ) == ptrs_before
    assert torch.equal(meta.physical_to_logical_map_cpu, new_p2l)
    assert torch.equal(meta.logical_to_active_physical_map, new_active)
    assert torch.equal(meta.logical_to_active_physical_map_num_valid, new_valid)
    # Every kernel active slot maps back to the matching logical expert in new_p2l.
    for l_idx in range(layers):
        for e_idx in range(logical):
            nv = int(meta.logical_to_active_physical_map_num_valid[l_idx, e_idx])
            k_ids = meta.logical_to_active_kernel_map[l_idx, e_idx, :nv].long()
            phys_ids = meta.active_slot_physical_ids[l_idx, k_ids].long()
            assert torch.equal(new_p2l[l_idx, phys_ids], torch.full((nv,), e_idx, dtype=new_p2l.dtype))


@pytest.mark.parametrize("fill_value", [1.0, 0.0])
def test_uniform_and_zero_load_preserves_invariants(fill_value):
    layers, logical, gpus, r, nnodes = 3, 384, 4, 4, 6
    ep, rows, slots, extra = nnodes * gpus, logical // gpus + r, 17, 24
    active_width = 2 * nnodes
    layout = ar.ActiveLayout(ep_size=ep, rows_per_rank=rows, slots_per_rank=slots, store=True)
    p2l, base, base_gpu = _make_node_p2l(layers, logical, gpus, r, nnodes, seed=42)
    counts_t = torch.full((4, layers, logical), fill_value, dtype=torch.float64)

    new_p2l, new_active, new_valid = ar.build_active_map_with_redundant_rows(
        p2l, counts_t, layout, logical, extra, gpus, r, active_width
    )
    _check_all_invariants(
        new_p2l, base, base_gpu, new_active, new_valid, layout, logical, gpus, r, active_width
    )
    assert int(new_valid.sum()) == layers * (logical + extra)
