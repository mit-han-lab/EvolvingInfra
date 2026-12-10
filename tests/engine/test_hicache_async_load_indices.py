# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Unit tests for SGLANG_OPT_HICACHE_ASYNC_LOAD_INDICES and SGLANG_OPT_HICACHE_LOAD_BLOCK_QUOTA."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.environ import envs  # noqa: E402
from decoupled_engine.srt.managers.cache_controller import (  # noqa: E402
    HiCacheController,
)
from decoupled_engine.srt.mem_cache.pool_host.common import (  # noqa: E402
    HICACHE_LOAD_BLOCK_QUOTA,
    PinnedH2DStagingRing,
    hicache_load_block_quota,
)


def test_hicache_async_load_flags_default_off():
    assert envs.SGLANG_OPT_HICACHE_ASYNC_LOAD_INDICES.default is False
    assert envs.SGLANG_OPT_HICACHE_LOAD_BLOCK_QUOTA.default == 0


def test_hicache_load_block_quota_override(monkeypatch):
    monkeypatch.setenv("SGLANG_OPT_HICACHE_LOAD_BLOCK_QUOTA", "0")
    assert hicache_load_block_quota() == HICACHE_LOAD_BLOCK_QUOTA == 16
    monkeypatch.setenv("SGLANG_OPT_HICACHE_LOAD_BLOCK_QUOTA", "4")
    assert hicache_load_block_quota() == 4
    monkeypatch.setenv("SGLANG_OPT_HICACHE_LOAD_BLOCK_QUOTA", "-1")
    assert hicache_load_block_quota() == HICACHE_LOAD_BLOCK_QUOTA


def test_pinned_h2d_staging_ring_cpu_passthrough():
    ring = PinnedH2DStagingRing(num_slots=2)
    src = torch.arange(16, dtype=torch.int64)
    out = ring.copy_to_device(src, "cpu")
    assert torch.equal(out, src)
    empty = torch.empty(0, dtype=torch.int64)
    out_empty = ring.copy_to_device(empty, "cpu")
    assert out_empty.numel() == 0


def test_move_load_op_indices_sets_and_restores_stream(monkeypatch):
    monkeypatch.setenv("SGLANG_OPT_HICACHE_ASYNC_LOAD_INDICES", "1")
    ctrl = HiCacheController.__new__(HiCacheController)
    ctrl.io_backend = "kernel"
    ctrl.device = "cpu"
    sentinel_stream = object()
    ctrl.l2_transfer_engine = SimpleNamespace(host_to_device_stream=sentinel_stream)
    ctrl.host_dedup = None

    observed_streams = []

    class FakeRing:
        def copy_to_device(self, src, device, stream=None):
            observed_streams.append((device, stream))
            return src.clone()

    ctrl._pinned_h2d_ring = FakeRing()
    op = SimpleNamespace(
        host_indices=torch.arange(8, dtype=torch.int64),
        device_indices=torch.arange(8, dtype=torch.int64),
    )

    h, d, extra = ctrl._move_load_op_indices(op)
    assert extra is None
    assert torch.equal(h, op.host_indices)
    assert torch.equal(d, op.device_indices)
    assert observed_streams == [("cpu", sentinel_stream)]
    assert getattr(ctrl, "_load_index_stream", None) is None

    # Explicit custom stream overrides l2_transfer_engine.host_to_device_stream.
    custom_stream = object()
    ctrl._move_load_op_indices(op, stream=custom_stream)
    assert observed_streams[-1] == ("cpu", custom_stream)
    assert getattr(ctrl, "_load_index_stream", None) is None
