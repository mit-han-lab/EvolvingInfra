# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""EPLB weight loading fills every local replica of an expert.

Backport of sgl-project/sglang#45363: with an a2a backend the dispatch map keeps one
replica per expert, but the weight loaders must fill every slot the layout assigns.
Needs the engine (``decoupled-engine``).
"""
import types

import pytest

torch = pytest.importorskip("torch", reason="needs the engine (decoupled-engine)")
pytest.importorskip("decoupled_engine", reason="needs the engine (decoupled-engine)")

from decoupled_engine.srt.eplb.expert_location import (  # noqa: E402
    ExpertLocationMetadata,
    get_global_expert_location_metadata,
    set_global_expert_location_metadata,
)
from decoupled_engine.srt.layers.moe.fused_moe_triton.layer import FusedMoE  # noqa: E402

# EP 2, 4 logical experts + 2 redundant: rank 0 holds slots 0-2, rank 1 slots 3-5.
# Logical expert 3 has both replicas on rank 1; logical expert 0 one on each rank.
LAYOUT = [[0, 1, 2, 3, 3, 0]]
PER_RANK = 3


def _metadata(narrowed):
    """The fields logical_to_all_physical reads; `narrowed` is the dispatch map
    after the a2a collapse to one replica per expert."""
    metadata = types.SimpleNamespace(
        physical_to_logical_map_cpu=torch.tensor(LAYOUT),
        logical_to_all_physical_map=torch.tensor([narrowed]),
        logical_to_all_physical_map_cpu=torch.tensor([narrowed]),
        num_logical_experts=4,
    )
    metadata.logical_to_all_physical = types.MethodType(
        ExpertLocationMetadata.logical_to_all_physical, metadata
    )
    return metadata


def _logical_to_all_physical(metadata, expert):
    return metadata.logical_to_all_physical(0, expert)


def test_lookup_returns_every_replica_not_the_dispatch_pick():
    metadata = _metadata([[5, -1], [1, -1], [2, -1], [3, -1]])
    assert _logical_to_all_physical(metadata, 3) == [3, 4]
    assert _logical_to_all_physical(metadata, 0) == [0, 5]


def test_lookup_rejects_an_expert_outside_the_logical_range():
    with pytest.raises(IndexError):
        _logical_to_all_physical(_metadata([[0, 5], [1, -1], [2, -1], [3, 4]]), 4)


@pytest.mark.parametrize("rank", [0, 1])
def test_weight_loader_fills_every_local_slot_with_its_expert(rank):
    layer = types.SimpleNamespace(
        quant_config=None,
        quant_method=None,
        uses_expert_location=True,
        layer_id=0,
        moe_ep_size=2,
        num_local_experts=PER_RANK,
        num_fused_shared_experts=0,
        _has_fused_shared=False,
        _expert_storage_rank=rank,
        _num_local_routed=PER_RANK,
        _num_global_routed=len(LAYOUT[0]),
    )
    for name in (
        "_map_global_expert_id_to_local_expert_id",
        "_local_routed_expert_ids",
        "_weight_loader_physical",
    ):
        if hasattr(FusedMoE, name):
            setattr(layer, name, types.MethodType(getattr(FusedMoE, name), layer))
    written = {}

    def impl(*, param, loaded_weight, weight_name, shard_id, expert_id):
        written[expert_id] = int(loaded_weight)

    layer._weight_loader_impl = impl
    param = torch.nn.Parameter(torch.empty(0), requires_grad=False)
    metadata = _metadata([[5, -1], [1, -1], [2, -1], [4, -1]])

    previous = get_global_expert_location_metadata()
    set_global_expert_location_metadata(metadata, allow_overwrite=True)
    try:
        for expert in range(4):
            FusedMoE.weight_loader(layer, param, torch.tensor(expert), "w13_weight", "w1", expert)
    finally:
        set_global_expert_location_metadata(previous, allow_overwrite=True)

    own = LAYOUT[0][rank * PER_RANK : (rank + 1) * PER_RANK]
    assert written == dict(enumerate(own))
