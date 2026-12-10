# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Tests for opt-in BF16 target-verify logits, bit-exact BF16 radix top-k thresholds,
BF16 draft step logits, and fused draft LSE in MarkovSampleStep + BlockwiseRejection."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")
pytest.importorskip("triton")

from decoupled_engine.kernels.ops.speculative.dspark import (  # noqa: E402
    blockwise_rejection as br,
)
from decoupled_engine.kernels.ops.speculative.dspark.markov_sample import (  # noqa: E402
    MarkovSampleStep,
)
from decoupled_engine.srt.environ import envs  # noqa: E402
from decoupled_engine.srt.layers.logits_processor import (  # noqa: E402
    LogitsMetadata,
    LogitsProcessor,
)
from decoupled_engine.srt.model_executor.graph_shared_output import (  # noqa: E402
    GraphSharedOutput,
)


def test_m2_flags_default_off():
    assert envs.SGLANG_OPT_DSV41_BF16_VERIFY_LOGITS.default is False
    assert envs.SGLANG_OPT_DSV41_FAST_TOPK_THRESHOLDS.default is False
    assert envs.SGLANG_OPT_DSV41_DSPARK_STEP_LOGITS_BF16.default is False
    assert envs.SGLANG_OPT_DSV41_DSPARK_FUSED_DRAFT_LSE.default is False


def test_graph_shared_output_keys_by_dtype():
    shared = GraphSharedOutput(device=torch.device("cpu"), max_rows=16)
    buf_fp32 = shared.get_logits_buffer(128, rows=6)
    buf_bf16 = shared.get_logits_buffer(128, rows=6, dtype=torch.bfloat16)
    assert buf_fp32.dtype == torch.float32
    assert buf_bf16.dtype == torch.bfloat16
    assert buf_fp32.data_ptr() != buf_bf16.data_ptr()
    assert shared.get_logits_buffer(128, rows=4, dtype=torch.bfloat16).data_ptr() == (
        buf_bf16.data_ptr()
    )


def test_logits_processor_bf16_buffer_no_cast():
    lp = LogitsProcessor.__new__(LogitsProcessor)
    torch.nn.Module.__init__(lp)
    lp.vocab_size = 64
    lp.use_fp32_lm_head = False
    lp.use_fp32_lm_head_output = False
    lp.rl_on_policy_target = None

    lm_head = SimpleNamespace(
        weight=torch.randn(64, 32, dtype=torch.bfloat16),
        quant_method=None,
    )
    hidden = torch.randn(6, 32, dtype=torch.bfloat16)
    buf = torch.empty((6, 64), dtype=torch.bfloat16)
    logits = lp._compute_lm_head(hidden, lm_head, out=buf)
    assert logits is buf
    assert logits.dtype == torch.bfloat16

    meta = SimpleNamespace(next_token_logits_buffer=buf)
    copied = lp._copy_logits_to_buffer(logits, meta, use_buffer=True, softcap=None)
    assert copied is buf
    assert copied.dtype == torch.bfloat16

    other = torch.randn(6, 64, dtype=torch.bfloat16)
    copied2 = lp._copy_logits_to_buffer(other, meta, use_buffer=True, softcap=None)
    assert copied2 is buf
    assert torch.equal(copied2, other)


@pytest.mark.parametrize("step_dtype", [torch.float32, torch.bfloat16])
def test_markov_sample_step_fused_lse_cpu(step_dtype):
    gen = torch.Generator().manual_seed(42)
    bs, gamma, vocab = 5, 3, 256
    base = torch.randn(bs, gamma, vocab, dtype=torch.bfloat16, generator=gen)
    bias = torch.randn(bs, gamma, vocab, dtype=torch.bfloat16, generator=gen)
    temps = torch.tensor([1.0, 0.7, 0.0, 1.3, 0.5], dtype=torch.float32)
    offset = torch.zeros(1, dtype=torch.int64)
    step_logits = torch.empty(bs, gamma, vocab, dtype=step_dtype)
    step_lse = torch.empty(bs, gamma, dtype=torch.float32)
    for step in range(gamma):
        tok_ref = MarkovSampleStep.torch(
            base_logits=base[:, step],
            bias=bias[:, step],
            temperatures=temps,
            key=12345,
            offset=offset,
            step=step,
            step_dtype=step_dtype,
            logits_out=step_logits[:, step],
            has_sampled_rows=None,
        )
        tok_lse = MarkovSampleStep.torch(
            base_logits=base[:, step],
            bias=bias[:, step],
            temperatures=temps,
            key=12345,
            offset=offset,
            step=step,
            step_dtype=step_dtype,
            logits_out=step_logits[:, step],
            has_sampled_rows=None,
            lse_out=step_lse[:, step],
        )
        assert torch.equal(tok_ref, tok_lse)
        safe_t = torch.where(temps != 0, temps, 1.0)[:, None]
        expected_lse = torch.logsumexp(step_logits[:, step].float() / safe_t, dim=-1)
        assert torch.allclose(step_lse[:, step], expected_lse, atol=1e-5, rtol=1e-5)


def test_blockwise_rejection_torch_with_draft_lse():
    gen = torch.Generator().manual_seed(7)
    bs, stride, vocab = 4, 6, 64
    gamma = stride - 1
    candidates = torch.randint(0, vocab, (bs, stride), generator=gen)
    target_logits = torch.randn(bs * stride, vocab, dtype=torch.bfloat16, generator=gen)
    draft_logits = torch.randn(bs, gamma, vocab, dtype=torch.bfloat16, generator=gen)
    t_temps = torch.tensor([1.0, 0.8, 1.2, 0.9], dtype=torch.float32)
    d_temps = torch.tensor([1.0, 0.8, 1.2, 0.9], dtype=torch.float32)
    draft_lse = torch.logsumexp(
        draft_logits.float() / d_temps.view(bs, 1, 1), dim=-1
    )

    n1 = br.make_rejection_noise(99, "cpu")
    n2 = br.make_rejection_noise(99, "cpu")
    ref = br.blockwise_rejection_torch(
        candidates=candidates,
        target_logits=target_logits,
        draft_logits=draft_logits,
        target_temperatures=t_temps,
        draft_temperatures=d_temps,
        noise=n1,
    )
    got = br.blockwise_rejection_torch(
        candidates=candidates,
        target_logits=target_logits,
        draft_logits=draft_logits,
        target_temperatures=t_temps,
        draft_temperatures=d_temps,
        noise=n2,
        draft_lse=draft_lse,
    )
    for r, g in zip(ref, got):
        assert torch.equal(r, g)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_fast_bf16_top_k_thresholds_bit_exact_cuda():
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(123)
    bs, stride, vocab = 8, 6, 129280
    logits = torch.randn(
        (bs * stride, vocab), dtype=torch.bfloat16, device=device, generator=gen
    ) * 5.0
    # Inject edge cases: -0.0, +0.0, -inf, +inf, ties.
    logits[0, 0] = float("-inf")
    logits[0, 1] = -0.0
    logits[0, 2] = 0.0
    logits[1, :20] = 3.5
    logits[2, 10] = float("inf")
    top_ks = torch.tensor(
        [1, 16, 1024, 1024, 4096, vocab, vocab + 100, 1024],
        dtype=torch.int32,
        device=device,
    )
    got = br.fast_bf16_top_k_thresholds(logits, top_ks, stride=stride)
    # Reference via exact torch.topk on float32 view of the same BF16 values.
    logits_f = logits.float()
    expected = torch.empty((bs * stride,), dtype=torch.float32, device=device)
    for req in range(bs):
        k = int(top_ks[req].item())
        for s in range(stride):
            row = req * stride + s
            if k >= vocab:
                expected[row] = float("-inf")
            else:
                expected[row] = torch.topk(logits_f[row], k, largest=True).values.min()
    assert torch.equal(got, expected), (
        (got - expected).abs().max().item(),
        got[:12],
        expected[:12],
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_fused_draft_lse_and_bf16_rejection_cuda():
    from decoupled_engine.kernels.ops.speculative.row_argmax import row_argmax

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(321)
    bs, stride, vocab = 6, 6, 16384
    gamma = stride - 1
    base = torch.randn((bs, gamma, vocab), dtype=torch.bfloat16, device=device, generator=gen)
    bias = torch.randn((bs, gamma, vocab), dtype=torch.bfloat16, device=device, generator=gen)
    temps = torch.tensor([1.0, 0.8, 1.1, 0.9, 1.0, 0.7], dtype=torch.float32, device=device)
    offset = torch.zeros(1, dtype=torch.int64, device=device)
    step_logits = torch.empty((bs, gamma, vocab), dtype=torch.bfloat16, device=device)
    step_lse = torch.empty((bs, gamma), dtype=torch.float32, device=device)
    tokens = []
    for step in range(gamma):
        t = MarkovSampleStep.triton(
            base_logits=base[:, step],
            bias=bias[:, step],
            temperatures=temps,
            key=777,
            offset=offset,
            step=step,
            step_dtype=torch.bfloat16,
            logits_out=step_logits[:, step],
            has_sampled_rows=None,
            lse_out=step_lse[:, step],
        )
        tokens.append(t)
        ref_lse = torch.logsumexp(step_logits[:, step].float() / temps[:, None], dim=-1)
        assert torch.allclose(step_lse[:, step], ref_lse, atol=1e-4, rtol=1e-4)

    candidates = torch.cat(
        [torch.zeros((bs, 1), dtype=torch.int64, device=device), torch.stack(tokens, dim=1)],
        dim=1,
    )
    target_logits = torch.randn(
        (bs * stride, vocab), dtype=torch.bfloat16, device=device, generator=gen
    )
    assert torch.equal(row_argmax(target_logits), torch.argmax(target_logits.float(), dim=-1))

    top_ks = torch.full((bs,), 1024, dtype=torch.int32, device=device)
    th = br.fast_bf16_top_k_thresholds(target_logits, top_ks, stride=stride)
    n1 = br.make_rejection_noise(55, device)
    n2 = br.make_rejection_noise(55, device)
    ref = br.blockwise_rejection_triton(
        candidates=candidates,
        target_logits=target_logits,
        draft_logits=step_logits,
        target_temperatures=temps,
        draft_temperatures=temps,
        noise=n1,
        target_thresholds=th,
    )
    got = br.blockwise_rejection_triton(
        candidates=candidates,
        target_logits=target_logits,
        draft_logits=step_logits,
        target_temperatures=temps,
        draft_temperatures=temps,
        noise=n2,
        target_thresholds=th,
        draft_lse=step_lse,
    )
    for r, g in zip(ref, got):
        assert torch.equal(r, g)
