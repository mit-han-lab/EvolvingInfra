# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for SGLANG_OPT_HICACHE_STAGED_BATCH_ALL_SIZES."""

from __future__ import annotations

import pytest

pytest.importorskip("decoupled_engine")

import torch

from decoupled_engine.kernels.ops.kvcache import hicache
from decoupled_engine.srt.environ import envs


def test_staged_batch_all_sizes_default_off(monkeypatch):
    monkeypatch.delenv("SGLANG_OPT_HICACHE_STAGED_BATCH_ALL_SIZES", raising=False)
    assert envs.SGLANG_OPT_HICACHE_STAGED_BATCH_ALL_SIZES.get() is False
    assert hicache._default_staged_min_batch_bytes() == 128 * 1024


def test_staged_batch_all_sizes_enables_zero_threshold(monkeypatch):
    monkeypatch.setenv("SGLANG_OPT_HICACHE_STAGED_BATCH_ALL_SIZES", "1")
    assert envs.SGLANG_OPT_HICACHE_STAGED_BATCH_ALL_SIZES.get() is True
    assert hicache._default_staged_min_batch_bytes() == 0

    calls = []

    def fake_load_jit(name, *args, **kwargs):
        calls.append((name, args, kwargs))
        return object()

    monkeypatch.setattr(hicache, "load_jit", fake_load_jit)
    fn = hicache._jit_hicache_staged_module.__wrapped__
    fn(element_size=17408, unroll=1, block_quota=2, min_batch_bytes=128 * 1024)
    fn(element_size=17408, unroll=1, block_quota=2, min_batch_bytes=0)

    assert len(calls) == 2
    assert calls[0][1] == ("17408", "1", "2", "1024")
    assert calls[1][1] == ("17408", "1", "2", "1024", "0")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("num_layers", "item_bytes", "num_pages"),
    [
        (1, 17408, 32),  # c1_indexer (17 KiB/page)
        (1, 73728, 16),  # c1 (72 KiB/page)
        (3, 8704, 24),   # c2_indexer (25.5 KiB/page)
    ],
)
def test_staged_batch_all_sizes_cuda_bitwise(
    monkeypatch, num_layers: int, item_bytes: int, num_pages: int
):
    monkeypatch.setenv("SGLANG_OPT_HICACHE_STAGED_BATCH_ALL_SIZES", "1")
    device = torch.device("cuda")
    total_dev_pages = num_pages * 2
    total_host_pages = num_pages * 2
    dev_layers = [
        torch.randint(
            0, 256, (total_dev_pages, item_bytes), dtype=torch.uint8, device=device
        )
        for _ in range(num_layers)
    ]
    ptr_src = torch.tensor(
        [t.data_ptr() for t in dev_layers], dtype=torch.uint64, device=device
    )
    staging = torch.empty(
        (16, num_layers, item_bytes), dtype=torch.uint8, device=device
    )
    dst = torch.zeros(
        (total_host_pages, num_layers, item_bytes),
        dtype=torch.uint8,
        pin_memory=True,
    )
    src_idx = torch.randperm(total_dev_pages, dtype=torch.int64, device=device)[:num_pages]
    dst_idx = torch.randperm(total_host_pages, dtype=torch.int64)[:num_pages]

    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        hicache.transfer_hicache_all_layer_mla_staged_lf_pf(
            ptr_src=ptr_src,
            src_indices=src_idx,
            dst_indices=dst_idx,
            staging=staging,
            dst=dst,
            page_size=1,
            element_size=item_bytes,
        )
    stream.synchronize()

    src_idx_cpu = src_idx.cpu()
    for layer_id in range(num_layers):
        expected = dev_layers[layer_id].cpu()[src_idx_cpu]
        actual = dst[dst_idx, layer_id]
        assert torch.equal(actual, expected)
