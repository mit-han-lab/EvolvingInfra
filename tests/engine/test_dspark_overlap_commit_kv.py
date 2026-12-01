# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Tests for same-step overlapped commit KV projection (SGLANG_OPT_DSV41_OVERLAP_COMMIT_KV_PROJ)."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.environ import envs  # noqa: E402
from decoupled_engine.srt.speculative.dspark_components.dspark_deferred_commit import (  # noqa: E402
    OverlappedCommitKvProj,
)
from decoupled_engine.srt.speculative.dspark_components.dspark_verify import (  # noqa: E402
    TargetVerifyExecutor,
)


def test_overlap_commit_kv_flag_default_off():
    assert envs.SGLANG_OPT_DSV41_OVERLAP_COMMIT_KV_PROJ.default is False


def test_overlap_commit_kv_consume_and_discard_lifecycle():
    overlap = OverlappedCommitKvProj(
        device=torch.device("cpu"), kv_injector=SimpleNamespace()
    )
    assert overlap.consume() is None
    # Non-CUDA tensor refuses cleanly without altering state.
    pool = SimpleNamespace(set_swa_key_buffer_radix_fused_norm_rope=object())
    overlap._kv_injector = SimpleNamespace(
        draft_model_runner=SimpleNamespace(token_to_kv_pool=pool),
        draft_model=SimpleNamespace(),
    )
    assert overlap.start(torch.zeros((18, 32))) is False
    assert overlap.consume() is None

    # Simulated pending projection: consume returns it once and clears pending.
    fake_kvs = [torch.ones((18, 16)) for _ in range(3)]
    overlap._pending_kvs = fake_kvs
    got = overlap.consume()
    assert got is fake_kvs
    assert overlap.consume() is None

    # Discard drops unconsumed projection safely.
    overlap._pending_kvs = fake_kvs
    overlap.discard()
    assert overlap.consume() is None


def test_commit_hidden_consumes_preprojected_kvs_or_falls_back():
    called = {}

    class _FakeInjector:
        swa_ring_size = None

        def ids_for(self, plan):
            return plan

        def store_preprojected_target_hidden(self, **kwargs):
            called["preprojected"] = kwargs

        def inject_target_hidden(self, **kwargs):
            called["eager"] = kwargs

    overlap = OverlappedCommitKvProj(
        device=torch.device("cpu"), kv_injector=SimpleNamespace()
    )
    overlap._pending_kvs = [torch.ones((18, 16)) for _ in range(3)]

    executor = TargetVerifyExecutor.__new__(TargetVerifyExecutor)
    executor.verify_num_draft_tokens = 6
    executor.kv_injector = _FakeInjector()
    executor._overlap_commit_kv = overlap

    bs = 3
    window = SimpleNamespace(
        kv_loc_plan=torch.arange(bs * 6, dtype=torch.int64),
        verify_cache_loc_2d=torch.zeros((bs, 6), dtype=torch.int64),
        positions_2d=torch.arange(bs * 6, dtype=torch.int64).view(bs, 6),
    )
    batch = SimpleNamespace(req_pool_indices=torch.arange(bs, dtype=torch.int64))
    commit_lens = torch.full((bs,), 3, dtype=torch.int32)
    logits_out = SimpleNamespace(hidden_states=torch.zeros((bs * 6, 32)))

    # Pending projection present -> consumes preprojected KVs.
    executor.commit_hidden(
        batch=batch,
        layout=None,
        hidden_strided=None,
        verify_window=window,
        logits_output=logits_out,
        commit_lens=commit_lens,
        bs=bs,
        run_compact=False,
        can_run_cuda_graph=True,
    )
    assert "preprojected" in called and "eager" not in called
    assert len(called["preprojected"]["kvs"]) == 3
    assert called["preprojected"]["kvs"][0].shape == (18, 16)

    # Next call with no pending projection -> falls back to inject_target_hidden.
    called.clear()
    executor.commit_hidden(
        batch=batch,
        layout=None,
        hidden_strided=None,
        verify_window=window,
        logits_output=logits_out,
        commit_lens=commit_lens,
        bs=bs,
        run_compact=False,
        can_run_cuda_graph=False,
    )
    assert "eager" in called and "preprojected" not in called


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_overlap_commit_kv_cuda_stream_roundtrip():
    device = torch.device("cuda")
    pool = SimpleNamespace(set_swa_key_buffer_radix_fused_norm_rope=object())

    class _FakeDraft:
        def project_commit_kv(self, *, main_hidden, pool):
            del pool
            return [main_hidden[:, :16] * 2.0, main_hidden[:, 16:32] + 1.0]

    injector = SimpleNamespace(
        draft_model_runner=SimpleNamespace(token_to_kv_pool=pool),
        draft_model=_FakeDraft(),
    )
    overlap = OverlappedCommitKvProj(device=device, kv_injector=injector)
    x = torch.randn((18, 32), device=device, dtype=torch.bfloat16)
    assert overlap.start(x) is True
    kvs = overlap.consume()
    assert kvs is not None and len(kvs) == 2
    assert torch.equal(kvs[0], x[:, :16] * 2.0)
    assert torch.equal(kvs[1], x[:, 16:32] + 1.0)
