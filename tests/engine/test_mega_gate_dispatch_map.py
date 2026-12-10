# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""The Mega MoE gate's static dispatch map: an int32 copy of the expert-location metadata's
map, built with it and updated in place with it, so a captured gate reads the copy instead
of casting the int64 map in front of every MoE layer of every replay.

Needs torch and the engine (``decoupled_engine``); skips without them.
"""
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.eplb import expert_location as el  # noqa: E402
from decoupled_engine.srt.eplb.expert_location_dispatch import (  # noqa: E402
    ExpertLocationDispatchInfo,
)
from decoupled_engine.srt.layers.moe import mega_gate  # noqa: E402
from decoupled_engine.srt.runtime_context import get_context, get_resources  # noqa: E402

LOGICAL, EP, LAYERS = 384, 4, 3


@pytest.fixture
def static_group():
    """An EP4 Mega MoE group with EPLB's static dispatch, as the V4.1 roles run."""
    config = get_context().override_server_args(
        device="cpu", tp_size=EP, ep_size=EP, nnodes=1, moe_a2a_backend="megamoe",
        ep_dispatch_algorithm="static", enable_eplb=True,
    )
    config.install()
    model = el.ModelConfigForExpertLocation(num_layers=LAYERS, num_logical_experts=LOGICAL)
    with patch.object(el.ModelConfigForExpertLocation, "from_model_config", return_value=model):
        yield
    config.restore()


def test_the_gate_reads_the_int32_copy_of_the_static_map(static_group):
    meta = el.ExpertLocationMetadata.init_trivial(None, moe_ep_rank=0)
    copy = meta.logical_to_rank_dispatch_physical_map_int32
    assert copy.dtype == torch.int32
    assert torch.equal(copy.long(), meta.logical_to_rank_dispatch_physical_map)
    with patch.object(get_resources(), "expert_location_metadata", meta):
        info = ExpertLocationDispatchInfo.init_new(1)
    assert info.ep_dispatch_algorithm == "static"
    to_physical, count = mega_gate._physical_dispatch_maps(info)
    # A view of the copy, in the layout the cast gave: nothing to launch in front of the gate.
    assert to_physical.data_ptr() == copy[1].data_ptr()
    assert to_physical.dtype == torch.int32 and to_physical.shape == (LOGICAL, 1)
    assert to_physical.is_contiguous()
    assert torch.equal(to_physical[:, 0].long(), meta.logical_to_rank_dispatch_physical_map[1])
    assert count.dtype == torch.int32 and torch.equal(count, torch.ones(LOGICAL, dtype=torch.int32))


def test_an_eplb_update_rewrites_the_copy_in_place(static_group):
    meta = el.ExpertLocationMetadata.init_trivial(None, moe_ep_rank=0)
    copy = meta.logical_to_rank_dispatch_physical_map_int32
    pointer = copy.data_ptr()
    p2l = meta.physical_to_logical_map_cpu.clone()
    p2l[1] = torch.roll(p2l[1], 5)  # layer 1's experts move to other rows
    new = el.ExpertLocationMetadata.init_by_mapping(None, p2l, moe_ep_rank=0)
    meta.update(new, update_layer_ids=[1])
    # The same storage, so captured CUDA graphs dispatch to the new rows.
    assert meta.logical_to_rank_dispatch_physical_map_int32.data_ptr() == pointer
    assert torch.equal(copy.long(), meta.logical_to_rank_dispatch_physical_map)
    assert torch.equal(copy[1], new.logical_to_rank_dispatch_physical_map_int32[1])
    assert not torch.equal(copy[1], copy[0])
