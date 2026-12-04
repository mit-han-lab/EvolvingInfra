# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for SGLANG_OPT_DSV41_DECODE_ENGRAM_PREFETCH."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("decoupled_engine")

import torch

from decoupled_engine.srt.environ import envs
from decoupled_engine.srt.layers.engram import EngramPrefetch
from decoupled_engine.srt.model_executor.forward_batch_info import ForwardMode
from decoupled_engine.srt.models.deepseek_v4 import DeepseekV4Model


def _fake_model(stream):
    engram_l1 = SimpleNamespace(
        layer_hash_index=0, embed=SimpleNamespace(reads_in_place=True)
    )
    engram_l14 = SimpleNamespace(
        layer_hash_index=1, embed=SimpleNamespace(reads_in_place=True)
    )
    layers = [SimpleNamespace(engram=None) for _ in range(16)]
    layers[1] = SimpleNamespace(engram=engram_l1)
    layers[14] = SimpleNamespace(engram=engram_l14)
    model = object.__new__(DeepseekV4Model)
    model.start_layer = 0
    model.end_layer = len(layers)
    model.layers = layers
    model.late_layer_start = None
    model.engram_stream = stream
    model._engram_prefetch_layers = None
    model._engram_decode_prefetch_layers = None
    return model


def test_decode_engram_prefetch_default_off(monkeypatch):
    monkeypatch.delenv("SGLANG_OPT_DSV41_DECODE_ENGRAM_PREFETCH", raising=False)
    assert envs.SGLANG_OPT_DSV41_DECODE_ENGRAM_PREFETCH.get() is False
    model = _fake_model(stream=object())
    for mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY):
        fb = SimpleNamespace(forward_mode=mode)
        assert model._engram_prefetch(fb, in_graph=False) is None


def test_decode_engram_prefetch_opt_in_skips_idle(monkeypatch):
    monkeypatch.setenv("SGLANG_OPT_DSV41_DECODE_ENGRAM_PREFETCH", "1")
    stream = object()
    model = _fake_model(stream=stream)
    for mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY):
        fb = SimpleNamespace(forward_mode=mode)
        prefetch = model._engram_prefetch(fb, in_graph=False)
        assert isinstance(prefetch, EngramPrefetch)
        assert prefetch.stream is stream
        assert len(prefetch.engrams) == 2
        assert prefetch.in_graph is False
    idle_fb = SimpleNamespace(forward_mode=ForwardMode.IDLE)
    assert model._engram_prefetch(idle_fb, in_graph=False) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_decode_engram_prefetch_captures_in_full_cuda_graph():
    device = torch.device("cuda")
    tables = [
        torch.randn((256, 32), dtype=torch.bfloat16, device=device),
        torch.randn((256, 32), dtype=torch.bfloat16, device=device),
    ]

    class _FakeEmbed:
        reads_in_place = True

        def __init__(self, tbl):
            self.tbl = tbl

        def new_rows(self, idx):
            return torch.empty((*idx.shape, 32), dtype=torch.bfloat16, device=idx.device)

        def lookup_in_place(self, idx, out):
            out.copy_(self.tbl[idx])

    engrams = [
        SimpleNamespace(layer_hash_index=0, embed=_FakeEmbed(tables[0])),
        SimpleNamespace(layer_hash_index=1, embed=_FakeEmbed(tables[1])),
    ]
    side_stream = torch.cuda.Stream(device=device)
    static_ids = torch.randint(0, 256, (24, 2, 4), dtype=torch.int64, device=device)
    out_bufs = []

    # Warmup before capture
    p_warm = EngramPrefetch(side_stream, engrams, in_graph=False)
    p_warm.issue(static_ids)
    _ = p_warm.wait(0) + p_warm.wait(1)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        p = EngramPrefetch(side_stream, engrams, in_graph=False)
        p.issue(static_ids)
        r0 = p.wait(0)
        r1 = p.wait(1)
        out_bufs.append((r0, r1))

    # Replay with brand-new ids and verify bitwise equality
    new_ids = torch.randint(0, 256, (24, 2, 4), dtype=torch.int64, device=device)
    static_ids.copy_(new_ids)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_bufs[0][0], tables[0][new_ids[:, 0]])
    assert torch.equal(out_bufs[0][1], tables[1][new_ids[:, 1]])


def test_engram_persistent_sms_default_off(monkeypatch):
    monkeypatch.delenv("SGLANG_OPT_DSV41_ENGRAM_PERSISTENT_SMS", raising=False)
    assert envs.SGLANG_OPT_DSV41_ENGRAM_PERSISTENT_SMS.get() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_engram_gather_peer_persistent_bit_exact():
    from decoupled_engine.kernels.ops.embeddings.engram_gather import engram_gather_peer

    device = torch.device("cuda")
    n_rows, dim, blk, n_cols, t = 4096, 128, 32, 8, 517
    w_tbl = torch.randint(0, 127, (n_rows, dim), dtype=torch.uint8, device=device).view(
        torch.float8_e4m3fn
    )
    s_tbl = torch.randint(120, 130, (n_rows, dim // blk), dtype=torch.uint8, device=device)
    starts = torch.tensor([0, 1024, 2048, 3072], dtype=torch.int64, device=device)
    w_bias = torch.tensor([w_tbl.data_ptr()] * 4, dtype=torch.int64, device=device)
    s_bias = torch.tensor([s_tbl.data_ptr()] * 4, dtype=torch.int64, device=device)
    ids = torch.randint(0, n_rows, (t, n_cols), dtype=torch.int64, device=device)

    out_orig = torch.empty((t, n_cols, dim), dtype=torch.bfloat16, device=device)
    out_pers = torch.empty((t, n_cols, dim), dtype=torch.bfloat16, device=device)
    engram_gather_peer(ids, out_orig, w_bias, s_bias, starts, dim, blk, max_ctas=0)
    engram_gather_peer(ids, out_pers, w_bias, s_bias, starts, dim, blk, max_ctas=16)
    torch.cuda.synchronize()
    assert torch.equal(out_orig, out_pers)
