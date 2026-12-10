# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Tests for opt-in DSpark in-place markov_w2 bias accumulation
(SGLANG_OPT_DSV41_DSPARK_INPLACE_MARKOV_W2)."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.environ import envs  # noqa: E402
from decoupled_engine.srt.models.dspark import VanillaMarkov  # noqa: E402
from decoupled_engine.srt.speculative.dspark_components.dspark_draft import (  # noqa: E402
    DraftNoise,
    draft_markov_block,
)


class _NoOpTpSync:
    def sync(self, site, tensor):
        del site
        return tensor


def test_dspark_inplace_markov_w2_flag_default_off():
    assert envs.SGLANG_OPT_DSV41_DSPARK_INPLACE_MARKOV_W2.default is False


@pytest.mark.parametrize("greedy_draft", [False, True])
def test_inplace_markov_w2_matches_reference(monkeypatch, greedy_draft):
    torch.manual_seed(7)
    bs, gamma, vocab, rank = 4, 5, 64, 16
    head = VanillaMarkov(vocab_size=vocab, markov_rank=rank).to(torch.float32)
    base = torch.randn((bs, gamma, vocab), dtype=torch.float32)
    anchor = torch.randint(0, vocab, (bs,), dtype=torch.int64)
    temps = torch.tensor([0.0, 0.7, 1.0, 1.2], dtype=torch.float32)
    sync = _NoOpTpSync()

    monkeypatch.setenv("SGLANG_OPT_DSV41_DSPARK_INPLACE_MARKOV_W2", "0")
    ref_lse = None if greedy_draft else torch.empty((bs, gamma), dtype=torch.float32)
    ref_tokens, ref_logits = draft_markov_block(
        markov_head=head,
        base_logits=base.clone(),
        anchor_tokens=anchor,
        draft_hidden=None,
        step_temperatures=temps,
        noise=DraftNoise(key=12345, offset=torch.zeros(1, dtype=torch.int64)),
        tp_sync=sync,
        lse_out=ref_lse,
        greedy_draft=greedy_draft,
    )

    monkeypatch.setenv("SGLANG_OPT_DSV41_DSPARK_INPLACE_MARKOV_W2", "1")
    opt_buf = base.clone()
    opt_lse = None if greedy_draft else torch.empty((bs, gamma), dtype=torch.float32)
    opt_tokens, opt_logits = draft_markov_block(
        markov_head=head,
        base_logits=opt_buf,
        anchor_tokens=anchor,
        draft_hidden=None,
        step_temperatures=temps,
        noise=DraftNoise(key=12345, offset=torch.zeros(1, dtype=torch.int64)),
        tp_sync=sync,
        logits_out=None if greedy_draft else opt_buf,
        lse_out=opt_lse,
        greedy_draft=greedy_draft,
    )

    assert torch.equal(opt_tokens, ref_tokens)
    if not greedy_draft:
        assert opt_logits is opt_buf
        assert torch.allclose(opt_logits, ref_logits, atol=1e-5, rtol=1e-5)
        assert torch.allclose(opt_lse, ref_lse, atol=1e-5, rtol=1e-5)
