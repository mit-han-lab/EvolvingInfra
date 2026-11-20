# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""The Mega MoE expert window of ``--ep-dispatch-algorithm active``: DeepGEMM's Mega MoE
addresses at most 2048 experts per EP group (64 per rank on its fast epilogue), so an
EP24 group over 96 resident rows per GPU shows the kernel 64 of them per rank.

Needs torch and the engine (``decoupled_engine``); skips without them.
"""
from types import SimpleNamespace
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.eplb import expert_location as el  # noqa: E402
from decoupled_engine.srt.eplb.expert_location_dispatch import (  # noqa: E402
    ExpertLocationDispatchInfo,
    topk_ids_logical_to_physical,
)
from decoupled_engine.srt.layers.moe import mega_moe  # noqa: E402
from decoupled_engine.srt.runtime_context import (  # noqa: E402
    get_context,
    get_parallel,
    get_resources,
)

LOGICAL, NNODES, EP, LAYERS = 384, 6, 24, 1
ROWS = 96


def _rank(rank):
    return get_parallel().override(
        tp_size=EP, attn_tp_size=EP, attn_dp_size=1, attn_cp_size=1,
        moe_ep_size=EP, moe_tp_size=1, moe_ep_rank=rank, moe_tp_rank=0,
    )


@pytest.fixture
def decode_group():
    config = get_context().override_server_args(
        device="cpu", tp_size=EP, ep_size=EP, nnodes=NNODES, moe_a2a_backend="megamoe",
        ep_placement_scope="node", ep_dispatch_algorithm="active",
    )
    config.install()
    model = el.ModelConfigForExpertLocation(num_layers=LAYERS, num_logical_experts=LOGICAL)
    node = torch.randperm(LOGICAL, generator=torch.Generator().manual_seed(0)).view(1, LOGICAL)
    with patch.object(el.ModelConfigForExpertLocation, "from_model_config", return_value=model):
        meta = el.ExpertLocationMetadata.init_by_mapping(None, node, moe_ep_rank=5)
    with patch.object(get_resources(), "expert_location_metadata", meta):
        yield meta
    config.restore()


def _experts(shared=0):
    rows = torch.arange(ROWS * 6, dtype=torch.float32).view(ROWS, 2, 3)
    return SimpleNamespace(
        uses_expert_location=True,
        num_fused_shared_experts=shared,
        num_experts=EP * ROWS,
        w13_weight=torch.empty(ROWS, 1),
        mega_l1_weights=(rows, rows[:, 0]),
        mega_l2_weights=(rows[:, 1], rows[:, 1, 0]),
    )


def test_the_group_shows_the_kernel_64_rows_per_rank(decode_group):
    layout = decode_group.active_layout
    assert layout.windowed and layout.window == 64
    experts = _experts()
    with _rank(5):  # node 1: the last 64 rows
        window = mega_moe.mega_moe_window(experts)
        assert (window.start, window.size) == (32, 64)
        assert mega_moe._mega_moe_num_experts(experts) == EP * 64 <= 2048
    weights = experts.mega_l1_weights[0]
    view = mega_moe._window_rows(weights, window)
    assert view.shape[0] == 64 and view.is_contiguous()
    assert view.data_ptr() == weights[32].data_ptr()  # a view: no weight is copied
    with _rank(4):  # node 1 too
        assert mega_moe.mega_moe_window(_experts()).start == 32
    with _rank(3):  # node 0: the first 64 rows
        assert mega_moe.mega_moe_window(_experts()).start == 0


def test_active_replicas_translate_into_the_windows(decode_group):
    meta = decode_group
    with _rank(5):
        window = mega_moe.mega_moe_window(_experts())
    info = ExpertLocationDispatchInfo.init_new(0)
    logical = torch.randint(0, LOGICAL, (512, 6), generator=torch.Generator().manual_seed(1))
    physical = topk_ids_logical_to_physical(logical, info)
    padded = torch.cat([physical, torch.full((2, 6), -1, dtype=physical.dtype)])
    kernel = window.ids[padded]
    assert bool((kernel[:-2] >= 0).all()) and bool((kernel[-2:] == -1).all())
    rank = kernel[:-2] // 64
    offsets = torch.tensor(meta.active_layout.offsets)[rank]
    assert torch.equal(rank * ROWS + kernel[:-2] % 64 + offsets, physical)


def test_small_groups_and_drafts_keep_every_row(decode_group):
    experts = _experts()
    experts.uses_expert_location = False  # a draft layer: not the target's placement
    assert mega_moe.mega_moe_window(experts) is None
    assert mega_moe._mega_moe_num_experts(experts) == EP * ROWS


def test_the_per_rank_shared_slot_does_not_fit_a_window(decode_group):
    with _rank(5), pytest.raises(ValueError, match="enforce-shared-experts-fusion"):
        mega_moe.mega_moe_window(_experts(shared=1))
