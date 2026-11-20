# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""The DSpark draft MoE under ``--ep-dispatch-algorithm active``: its 128 experts per node
(32 per GPU, 768 over an EP24 group), dispatched to one active replica each.

Needs torch and the engine (``decoupled_engine``); skips without them.
"""
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.eplb import expert_location as el  # noqa: E402
from decoupled_engine.srt.eplb.expert_location_dispatch import (  # noqa: E402
    ExpertLocationDispatchInfo,
    topk_ids_logical_to_physical,
)
from decoupled_engine.srt.layers.moe.fused_moe_triton.layer import FusedMoE  # noqa: E402
from decoupled_engine.srt.layers.moe.utils import (  # noqa: E402
    draft_model_build_scope,
    initialize_moe_config,
)
from decoupled_engine.srt.layers.quantization.unquant import (  # noqa: E402
    UnquantizedFusedMoEMethod,
)
from decoupled_engine.srt.runtime_context import (  # noqa: E402
    get_context,
    get_parallel,
    get_resources,
)

DRAFT, STAGES, NNODES, EP = 128, 3, 6, 24
PER_RANK = DRAFT * NNODES // EP  # 32


def _rank(rank):
    return get_parallel().override(
        tp_size=EP, attn_tp_size=EP, attn_dp_size=1, attn_cp_size=1,
        moe_ep_size=EP, moe_tp_size=1, moe_ep_rank=rank, moe_tp_rank=0,
    )


@pytest.fixture
def decode_group(request):
    algorithm = getattr(request, "param", "active")
    config = get_context().override_server_args(
        device="cpu", tp_size=EP, ep_size=EP, nnodes=NNODES, moe_a2a_backend="megamoe",
        ep_placement_scope="node", ep_dispatch_algorithm=algorithm,
    )
    config.install()
    initialize_moe_config()
    yield
    el.set_draft_expert_location_metadata(None)
    config.restore()


def _publish(rank):
    with _rank(rank):
        return el.init_draft_expert_location_metadata(STAGES, DRAFT)


def test_every_node_holds_the_draft_experts_once(decode_group):
    meta = _publish(7)
    assert el.get_draft_expert_location_metadata() is meta
    assert (meta.num_layers, meta.num_physical_experts) == (STAGES, DRAFT * NNODES)
    assert meta.num_local_physical_experts == PER_RANK
    expected = (torch.arange(DRAFT * NNODES) % DRAFT).repeat(STAGES, 1)
    assert torch.equal(meta.physical_to_logical_map_cpu, expected)
    # One active replica per expert, spread evenly: 128 over 24 ranks.
    assert bool((meta.logical_to_active_physical_map_num_valid == 1).all())
    active = meta.logical_to_active_physical_map[..., 0].long()
    assert torch.equal(meta.physical_to_logical_map_cpu.gather(1, active), torch.arange(DRAFT).repeat(STAGES, 1))
    per_rank = torch.bincount(active[0] // PER_RANK, minlength=EP)
    assert int(per_rank.min()) == 5 and int(per_rank.max()) == 6
    # The target's metadata is not touched.
    assert get_resources().expert_location_metadata is None


@pytest.mark.parametrize("decode_group", ["static"], indirect=True)
def test_other_algorithms_keep_the_draft_on_logical_ids(decode_group):
    assert _publish(0) is None
    assert ExpertLocationDispatchInfo.init_new(0, is_draft=True) is None


def test_draft_dispatch_reaches_its_active_replicas(decode_group):
    meta = _publish(7)
    info = ExpertLocationDispatchInfo.init_new(1, is_draft=True)
    assert info.ep_dispatch_algorithm == "active"
    assert info.num_physical_experts == DRAFT * NNODES
    logical = torch.randint(0, DRAFT, (64, 3), generator=torch.Generator().manual_seed(0))
    physical = topk_ids_logical_to_physical(logical, info)
    assert torch.equal(meta.physical_to_logical_map_cpu[1][physical], logical)
    active = set(meta.logical_to_active_physical_map[1].flatten().tolist()) - {-1}
    assert set(physical.flatten().tolist()) <= active


def _draft_layer(rank, num_experts):
    method = UnquantizedFusedMoEMethod()
    with draft_model_build_scope(), patch.object(method, "create_weights"), _rank(rank):
        return FusedMoE(
            num_experts=num_experts, hidden_size=2, intermediate_size=2, layer_id=0,
            top_k=3, quant_method=method,
        )


def test_every_draft_slot_loads_its_expert(decode_group):
    loaded = []
    for rank in range(EP):
        _publish(rank)
        layer = _draft_layer(rank, DRAFT * NNODES)
        assert layer._draft_expert_location is el.get_draft_expert_location_metadata()
        assert layer.num_local_experts == PER_RANK
        weights = torch.nn.Parameter(torch.zeros((PER_RANK, 2, 2)), requires_grad=False)
        with _rank(rank):
            for expert in range(DRAFT):
                layer.weight_loader(
                    param=weights, loaded_weight=torch.eye(2) * (expert + 1),
                    weight_name="experts.w2_weight", shard_id="w2", expert_id=expert,
                )
        loaded += [int(w) for w in weights[:, 0, 0].tolist()]
    assert loaded == [p % DRAFT + 1 for p in range(DRAFT * NNODES)]


def test_a_draft_layer_must_match_the_placement(decode_group):
    _publish(0)
    with pytest.raises(ValueError, match="draft placement"):
        _draft_layer(0, DRAFT * 2 * NNODES)
    with draft_model_build_scope():
        assert el.draft_num_redundant_experts(DRAFT) == DRAFT * (NNODES - 1)
    assert el.draft_num_redundant_experts(DRAFT) == 0  # outside a draft build
