# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""A sampled DSpark verify step whose requests use top-k draws with block-wise rejection
(SGLANG_OPT_DSV41_BLOCKWISE_REJECTION) instead of the dense accept, which wrote the target's top-k
and the draft's softmax into full-vocabulary tensors every step. The block-wise kernels read the
target's logits at or above each row's k-th largest logit (ties with it kept, as the sampler's
top-k), so the step stays exact in law: its first emitted token follows the target's top-k
distribution. The law checks run the torch reference on CPU and the Triton kernels on a GPU."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
br = pytest.importorskip("decoupled_engine.kernels.ops.speculative.dspark.blockwise_rejection")
verify = pytest.importorskip("decoupled_engine.srt.speculative.dspark_components.dspark_verify")
from decoupled_engine.srt.speculative.dspark_components.dspark_draft import (  # noqa: E402
    DraftBlockResult,
)

STRIDE = 3  # the anchor and 2 drafts per request


def sampling_info(bs, top_k, device="cpu", top_p=False):
    return SimpleNamespace(
        temperatures=torch.ones(bs, 1, device=device),
        top_ks=torch.full((bs,), top_k, dtype=torch.int32, device=device),
        top_ps=torch.ones(bs, device=device),
        need_top_k_sampling=True,
        need_top_p_sampling=top_p,
        is_all_greedy=False,
        is_any_greedy=False,
    )


def test_a_top_k_step_takes_the_block_wise_accept(monkeypatch):
    def dense(*args, **kwargs):
        raise AssertionError("the top-k step took the dense accept")

    monkeypatch.setattr(verify.AcceptSampling, "execute", dense)
    bs, vocab = 4, 12
    gen = torch.Generator().manual_seed(0)
    candidates = torch.randint(0, vocab, (bs, STRIDE), generator=gen)
    block = DraftBlockResult(
        draft_tokens=candidates[:, 1:],
        corrected_logits=torch.randn(bs, STRIDE - 1, vocab, generator=gen),
        greedy_mask=torch.zeros(bs, dtype=torch.bool),
        temperatures=torch.ones(bs),
        greedy_draft=False,
    )
    correct_len, bonus, trim = verify.accept_draft_tokens(
        candidates=candidates,
        target_logits=torch.randn(bs * STRIDE, vocab, generator=gen),
        draft_block=block,
        sampling_info=sampling_info(bs, 2),
        draft_input=SimpleNamespace(max_top_k=2, uniform_top_k_value=2),
        gamma=STRIDE - 1,
        verify_num_draft_tokens=STRIDE,
        rejection_noise=br.make_rejection_noise(0, "cpu"),
    )
    assert correct_len.shape == bonus.shape == trim.shape == (bs,)


@pytest.mark.parametrize(
    ("top_p", "max_top_k", "noise", "applies"),
    [(False, 1024, True, True), (False, 4096, True, True), (False, 4097, True, False),
     (False, 1 << 30, True, False), (True, 1024, True, False), (False, 1024, False, False)],
    ids=["top-k 1024", "widest", "too wide", "a request without top-k", "top-p", "no noise"],
)
def test_block_wise_rejection_takes_a_top_k_no_wider_than_its_bound(top_p, max_top_k, noise, applies):
    assert verify.blockwise_rejection_applies(
        sampling_info=sampling_info(2, 7, top_p=top_p),
        draft_input=SimpleNamespace(max_top_k=max_top_k, uniform_top_k_value=None),
        rejection_noise=br.make_rejection_noise(0, "cpu") if noise else None,
        block_verification=False,
    ) is applies


def test_thresholds_keep_every_logit_tied_with_the_kth():
    vocab = 12
    rows = torch.tensor([
        [5.0, 4.0, 4.0, 4.0, 1.0] + [0.0] * 7,
        [9.0, 8.0] + [float(7 - i) for i in range(10)],
        [1.0] * 4 + [0.0] * 8,
    ])
    logits = torch.cat([rows, rows])  # request 0 has k = 2, request 1 no top-k
    top_ks = torch.tensor([2, vocab + 5], dtype=torch.int32)
    inf = float("inf")
    expected = torch.tensor([4.0, 8.0, 1.0, -inf, -inf, -inf])
    for width, uniform in ((2, 2), (4, None)):
        got = br.top_k_thresholds(logits, top_ks, stride=STRIDE, width=width, uniform_top_k=uniform)
        assert torch.equal(got, expected), (width, uniform, got)


def law_case(n, vocab, device):
    """n copies of one request: top-k 2 over target rows whose 2nd largest logit is tied three
    times (4 tokens kept), and a draft that puts most of its mass outside them."""
    t = torch.full((vocab,), -8.0)
    t[:5] = torch.tensor([2.0, 1.5, 1.5, 1.5, 1.0])
    d = torch.full((vocab,), -8.0)
    d[[0, 1, 4, vocab - 1]] = torch.tensor([1.0, 0.0, 2.0, 1.5])
    target = t.to(device).repeat(n * STRIDE, 1)
    draft = d.to(device).repeat(n, STRIDE - 1, 1)
    gen = torch.Generator(device=device).manual_seed(1)
    q = torch.softmax(d.to(device), -1)
    candidates = torch.zeros(n, STRIDE, dtype=torch.int64, device=device)
    for j in range(1, STRIDE):
        candidates[:, j] = torch.multinomial(q, n, replacement=True, generator=gen)
    p = torch.softmax(torch.where(t >= 1.5, t, torch.tensor(-float("inf"))), -1)
    return target, draft, candidates, p


def check_law(run, n, vocab, device, calls=1):
    target, draft, candidates, p = law_case(n, vocab, device)
    thresholds = br.top_k_thresholds(
        target, torch.full((n,), 2, device=device), stride=STRIDE, width=2, uniform_top_k=2
    )
    assert torch.equal(thresholds.cpu(), torch.full((n * STRIDE,), 1.5))
    noise = br.make_rejection_noise(0, device)
    first, bonus_after_all = [], []
    for _ in range(calls):
        correct_len, bonus, trim = run(
            candidates=candidates, target_logits=target, draft_logits=draft,
            target_temperatures=torch.ones(n, device=device), draft_temperatures=torch.ones(n, device=device),
            noise=noise, target_thresholds=thresholds,
        )
        assert torch.all(trim == 0)
        first.append(torch.where(correct_len >= 1, candidates[:, 1], bonus).cpu())
        bonus_after_all.append(bonus[correct_len == STRIDE - 1].cpu())
    total = n * calls
    for tokens, count in ((torch.cat(first), total), (torch.cat(bonus_after_all), None)):
        count = count or tokens.numel()
        freq = torch.bincount(tokens, minlength=vocab).double() / count
        # Nothing outside the target's top-k (with ties): the draft's favourite tokens 4 and vocab-1 never survive.
        assert torch.all(freq[p == 0] == 0), freq
        sigma = torch.sqrt(p.double() * (1 - p.double()) / count)
        assert torch.all((freq - p.double()).abs() <= 5 * sigma + 1e-9), (freq, p)


def test_block_wise_top_k_accept_is_exact_in_law_torch_reference():
    check_law(br.blockwise_rejection_torch, n=200_000, vocab=12, device="cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_block_wise_top_k_accept_is_exact_in_law_triton():
    # 9,000 tokens: two 8,192-token stats blocks and nine resample blocks.
    check_law(br.blockwise_rejection_triton, n=50_000, vocab=9000, device="cuda", calls=4)
