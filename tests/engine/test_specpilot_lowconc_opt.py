# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Unit tests for SpecPilot low/mid-concurrency lossless optimizations:
- SGLANG_OPT_DSV41_DSPARK_DRAFT_PINNED_RING (8-slot zero-alloc pinned ring)
- SGLANG_OPT_DSV41_RP_TOPT_FINE_BUCKETS (exact uniform tiers + 16-tok snap + max_fit_bs).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.environ import envs
from decoupled_engine.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from decoupled_engine.srt.speculative.dspark_components.dspark_draft import (
    DraftBlockProposer,
)


def test_new_specpilot_flags_default_off():
    assert envs.SGLANG_OPT_DSV41_RP_TOPT_FINE_BUCKETS.default is False
    assert envs.SGLANG_OPT_DSV41_DSPARK_DRAFT_PINNED_RING.default is False


def test_draft_pinned_ring_bit_exact_and_no_overlap_clobber(monkeypatch):
    monkeypatch.setenv("SGLANG_OPT_DSV41_DSPARK_DRAFT_PINNED_RING", "1")
    proposer = object.__new__(DraftBlockProposer)
    proposer.draft_model_runner = SimpleNamespace(device="cpu")
    proposer._dp_moe_sync = True
    proposer._num_token_non_padded = torch.empty((1,), dtype=torch.int32)
    proposer._draft_block_spec_info = SimpleNamespace(speculative_num_draft_tokens=7)
    proposer._dp_sync_ring_depth = 8
    proposer._dp_sync_ring_idx = 0

    import decoupled_engine.srt.speculative.dspark_components.dspark_draft as dd_mod

    monkeypatch.setattr(dd_mod, "is_pin_memory_available", lambda _d: False)
    monkeypatch.setattr(dd_mod, "enable_num_token_non_padded", lambda: True)
    monkeypatch.setattr(
        dd_mod,
        "spec_scale_global_num_tokens",
        lambda _si, gnt, gnt_lp: ([x * 7 for x in gnt], [x * 7 for x in gnt_lp]),
    )

    # Run 4 consecutive steps; verify each step's tensors stay distinct (zero clobber)
    # and numerically identical to expected values.
    outputs = []
    for step in range(8):
        n_tok = (step + 1) * 7
        gnt = [step + 1, step + 2, step + 3, step + 4]
        gnt_lp = [step + 1, step + 2, step + 3, step + 4]
        fb = SimpleNamespace(input_ids=torch.zeros((n_tok,), dtype=torch.int64))
        batch = SimpleNamespace(
            can_run_decode_cuda_graph=True,
            is_extend_in_batch=False,
            dp_spec_prefill_coordination_applied=False,
            global_num_tokens=gnt,
            global_num_tokens_for_logprob=gnt_lp,
        )
        proposer._fill_dp_moe_sync_metadata(fb, batch)
        outputs.append((n_tok, gnt, fb))

    for n_tok, gnt, fb in outputs:
        assert fb.num_token_non_padded.shape == (1,)
        assert int(fb.num_token_non_padded.item()) == n_tok
        assert fb.global_num_token_non_padded.shape == ()
        assert int(fb.global_num_token_non_padded.item()) == n_tok
        assert fb.global_num_tokens_gpu.tolist() == [x * 7 for x in gnt]
        assert fb.global_num_tokens_for_logprob_gpu.tolist() == [x * 7 for x in gnt]

    # Distinct data pointers across all 4 ring slots
    ptrs = {fb.global_num_tokens_gpu.data_ptr() for _, _, fb in outputs}
    assert len(ptrs) == 8


def test_rp_topt_fine_buckets_preserves_uniform_tiers_and_16_snap(monkeypatch):
    monkeypatch.setenv("SGLANG_RAGGED_VERIFY_MODE", "compact")
    monkeypatch.setenv(
        "SGLANG_OPT_DSV41_RP_TOPT_SPEC",
        "16:112,32:224,48:336,64:384,96:480,128:544",
    )
    runner = object.__new__(DecodeCudaGraphRunner)
    runner.capture_bs = [1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 56, 64, 80, 96, 128]
    runner.max_bs = 128
    runner.captured_req_width = 7  # gamma=6

    monkeypatch.setenv("SGLANG_OPT_DSV41_RP_TOPT_FINE_BUCKETS", "0")
    coarse = runner._build_ragged_verify_token_buckets()
    # Coarse snaps uniform bs=24 (168) -> 192 and bs=28 (196) -> 224
    assert 168 not in coarse
    assert 196 not in coarse

    monkeypatch.setenv("SGLANG_OPT_DSV41_RP_TOPT_FINE_BUCKETS", "1")
    fine = runner._build_ragged_verify_token_buckets()
    # Fine preserves exact bs*7 uniform tiers: 20*7=140, 24*7=168, 28*7=196, 36*7=252, 40*7=280, 44*7=308
    for exact in (140, 168, 196, 224, 252, 280, 308, 336):
        assert exact in fine
    # And compacted bs=56 -> target 360 snaps to 16-multiple 368 (not 384)
    assert 368 in fine
