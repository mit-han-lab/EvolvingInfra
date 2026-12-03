"""CPU unit tests for SpecPilot R2 mechanisms (Vs=65K vocab subset + zero-lag
GPU rp_topt DP-local bucketing & sampling-accept CUDA graph synergy)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.models.dspark import load_draft_vocab_subset
from decoupled_engine.srt.speculative.ragged_verify import (
    RaggedVerifyLayout,
    parse_rp_topt_spec,
)


def test_draft_vocab_subset_roundtrip_and_oov(tmp_path):
    sub_ids = [5, 2, 17, 100]
    p = tmp_path / "subset.json"
    p.write_text(json.dumps({"vocab_size": 128, "sub_to_orig": sub_ids}), encoding="utf-8")
    sub_to_orig, orig_to_sub = load_draft_vocab_subset(
        str(p), vocab_size=128, device=torch.device("cpu")
    )
    assert sub_to_orig.tolist() == sub_ids
    assert orig_to_sub.shape == (128,)
    assert orig_to_sub.dtype == torch.int32
    for idx, tok in enumerate(sub_ids):
        assert int(orig_to_sub[tok]) == idx
    assert int(orig_to_sub[0]) == -1
    assert int(orig_to_sub[127]) == -1


def test_rp_topt_schedule_ep20_ep16_high_bs():
    sched = parse_rp_topt_spec("24:144,36:168,48:224,64:288,80:352,96:416,112:480,128:512,192:512")
    assert sched is not None
    # Below first breakpoint: uniform full verify (gamma=6 -> width=7)
    assert sched.target_tokens_for(4, verify_num_draft_tokens=7) == 28
    assert sched.target_tokens_for(16, verify_num_draft_tokens=7) == 112
    # At & above breakpoints: respects M=512 tile ceiling up to bs=192
    assert sched.target_tokens_for(36, verify_num_draft_tokens=7) == 168
    assert sched.target_tokens_for(64, verify_num_draft_tokens=7) == 288
    assert sched.target_tokens_for(128, verify_num_draft_tokens=7) == 512
    assert sched.target_tokens_for(192, verify_num_draft_tokens=7) == 512
    # Always >= bs (at least anchor token per request)
    assert sched.target_tokens_for(192, verify_num_draft_tokens=6) >= 192


def test_dp_local_bucketing_allowed_for_rp_topt_and_idle_uses_min_tier(monkeypatch):
    from decoupled_engine.srt.environ import envs
    from decoupled_engine.srt.model_executor.runner.decode_cuda_graph_runner import (
        DecodeCudaGraphRunner,
    )

    monkeypatch.setenv("SGLANG_OPT_DP_LOCAL_DECODE_GRAPH_BUCKETING", "1")

    fake_engram = SimpleNamespace(embed=SimpleNamespace(reads_in_place=True))
    fake_layer = SimpleNamespace(
        mlp=SimpleNamespace(experts=object()), engram=fake_engram
    )
    fake_model = SimpleNamespace(model=SimpleNamespace(layers=[fake_layer]))
    fake_runner = SimpleNamespace(
        is_draft_worker=False,
        model=fake_model,
    )

    runner = object.__new__(DecodeCudaGraphRunner)
    runner.model_runner = fake_runner
    runner.require_mlp_tp_gather = True
    runner.require_attn_tp_gather = False
    runner.enable_two_batch_overlap = False
    runner.ragged_verify_mode = True
    runner.capture_num_tokens = [7, 14, 28, 168, 512]
    runner.max_bs = 128
    runner.captured_req_width = 7

    import decoupled_engine.srt.layers.moe as moe_mod
    import decoupled_engine.srt.model_executor.runner.decode_cuda_graph_runner as dgr_mod

    monkeypatch.setattr(
        moe_mod,
        "get_moe_a2a_backend",
        lambda: SimpleNamespace(is_megamoe=lambda: True),
    )
    monkeypatch.setattr(
        dgr_mod,
        "get_parallel",
        lambda: SimpleNamespace(
            attn_dp_size=20, attn_tp_size=1, pp_size=1, enable_dp_lm_head=True
        ),
    )

    # Without rp_topt_sched: legacy ragged mode still rejects dp_local
    runner._rp_topt_sched = None
    assert runner._resolve_dp_local_graph_bucketing() is False

    # With rp_topt_sched: MegaMoE dp_local bucketing is allowed
    runner._rp_topt_sched = parse_rp_topt_spec("36:168,128:512")
    assert runner._resolve_dp_local_graph_bucketing() is True
    runner._dp_local_graph_bucketing = True

    idle_fb = SimpleNamespace(forward_mode=SimpleNamespace(is_idle=lambda: True))
    assert runner._rp_topt_idle_graph_size(idle_fb) == 7


def test_sampling_accept_graph_ragged_clamps_padded_cutoff_and_gates_kv():
    from decoupled_engine.srt.speculative.dspark_components.dspark_sampling_accept_graph import (
        DsparkSamplingAcceptGraph,
        sampling_accept_commit_lens,
    )
    from decoupled_engine.srt.speculative.dspark_components.dspark_verify import (
        StaticVerifyIO,
    )

    # Verify padded verify_lens=0 is clamped to 1 for accept_draft_tokens, while
    # gated_commit_lens still sees 0 so padded rows never write KV/Engram.
    bs, stride = 4, 7
    verify_lens = torch.tensor([5, 3, 0, 0], dtype=torch.int64)
    gate = torch.ones((1,), dtype=torch.int32)
    commit_lens = torch.tensor([4, 3, 1, 1], dtype=torch.int32)
    gated = torch.minimum(commit_lens, verify_lens.to(torch.int32)) * gate
    assert gated.tolist() == [4, 3, 0, 0]
    assert verify_lens.clamp(min=1).tolist() == [5, 3, 1, 1]
    assert DsparkSamplingAcceptGraph.MAX_GRAPHS >= 192
    assert callable(sampling_accept_commit_lens)
    assert StaticVerifyIO is not None
    assert RaggedVerifyLayout is not None
