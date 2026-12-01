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


def test_overlap_commit_kv_can_use_checks_exact_graph_bucket():
    overlap = OverlappedCommitKvProj(
        max_bs=8, stride=6, device=torch.device("cpu"), kv_injector=SimpleNamespace()
    )
    overlap.kvs = [torch.zeros((48, 16)) for _ in range(3)]
    overlap._captured_bs = {2, 4, 8}
    capture_bs = [1, 2, 4, 8]

    assert overlap.can_use(1, capture_bs) is False  # bucket 1 was not captured
    assert overlap.can_use(2, capture_bs) is True  # bucket 2 captured
    assert overlap.can_use(3, capture_bs) is True  # pads to bucket 4 (captured)
    assert overlap.can_use(5, capture_bs) is True  # pads to bucket 8 (captured)
    assert overlap.can_use(9, capture_bs) is False  # exceeds max_bs=8

    kvs_3 = overlap.kvs_for(3)
    assert len(kvs_3) == 3
    assert all(kv.shape == (18, 16) for kv in kvs_3)


def test_commit_hidden_uses_preprojected_kvs_when_graph_ran():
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
        max_bs=8, stride=6, device=torch.device("cpu"), kv_injector=SimpleNamespace()
    )
    overlap.kvs = [torch.ones((48, 16)) for _ in range(3)]
    overlap._captured_bs = {4}

    executor = TargetVerifyExecutor.__new__(TargetVerifyExecutor)
    executor.verify_num_draft_tokens = 6
    executor.kv_injector = _FakeInjector()
    executor._overlap_commit_kv = overlap
    executor.target_worker = SimpleNamespace(
        model_runner=SimpleNamespace(
            decode_cuda_graph_runner=SimpleNamespace(capture_bs=[2, 4, 8])
        )
    )

    bs = 3
    window = SimpleNamespace(
        kv_loc_plan=torch.arange(bs * 6, dtype=torch.int64),
        verify_cache_loc_2d=torch.zeros((bs, 6), dtype=torch.int64),
        positions_2d=torch.arange(bs * 6, dtype=torch.int64).view(bs, 6),
    )
    batch = SimpleNamespace(req_pool_indices=torch.arange(bs, dtype=torch.int64))
    commit_lens = torch.full((bs,), 3, dtype=torch.int32)
    logits_out = SimpleNamespace(hidden_states=torch.zeros((bs * 6, 32)))

    # Graph ran -> uses preprojected KVs (bucket 4 captured).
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

    # Eager verify -> falls back to inject_target_hidden.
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
