# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""DeepSeek-V4.1 kv_source layers: one GEMM makes the compressor's projection and the
indexer's head weights (SGLANG_OPT_DSV41_MERGE_INDEX_WEIGHTS, as DeepInfer's
current_hidden_proj). The fused ratio-1/2 write kernels and the index-query kernel read
their columns of that output in place.

CPU: the load-time merge, the merged GEMM's split and the head-weight hand-over.
Blackwell: the three kernels give the same bytes on a strided slice as on a contiguous copy.
Needs torch and the engine (``decoupled_engine``); skips without them.
"""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")
sparse = pytest.importorskip("decoupled_engine.srt.layers.attention.dsv4.dsv41_sparse")
v4 = pytest.importorskip("decoupled_engine.srt.models.deepseek_v4")

from torch import nn  # noqa: E402

HIDDEN, HEAD_DIM, HEADS = 64, 16, 4


def _pair(ratio):
    torch.manual_seed(ratio)
    compressor = sparse.DeepseekV41Compressor(
        hidden_size=HIDDEN, head_dim=HEAD_DIM, compress_ratio=ratio, eps=1e-6, fused_compress=True
    )
    for p in compressor.parameters():
        nn.init.normal_(p)
    indexer = SimpleNamespace(weights_proj=nn.Linear(HIDDEN, HEADS, bias=False, dtype=torch.bfloat16))
    nn.init.normal_(indexer.weights_proj.weight)
    return compressor, indexer


def _projection(compressor):
    return compressor.wkv_gate if compressor.use_fused_gate else compressor.wkv


@pytest.mark.parametrize("ratio", [1, 2])
def test_the_merge_keeps_both_weights_as_views_of_one_tensor(ratio):
    compressor, indexer = _pair(ratio)
    proj_before = _projection(compressor).weight.detach().clone()
    head_before = indexer.weights_proj.weight.detach().clone()
    compressor.merge_index_head_weights(indexer)
    merged = compressor.merged_weight
    rows = proj_before.shape[0]
    assert merged.shape == (rows + HEADS, HIDDEN) and compressor.index_head_rows == HEADS
    assert torch.equal(_projection(compressor).weight, proj_before)
    assert torch.equal(indexer.weights_proj.weight, head_before)
    # Views, not copies: a later in-place weight update reaches the merged GEMM.
    assert _projection(compressor).weight.data_ptr() == merged.data_ptr()
    assert indexer.weights_proj.weight.data_ptr() == merged[rows:].data_ptr()
    assert indexer.weights_proj.weight.is_contiguous()


@pytest.mark.parametrize("ratio", [1, 2])
def test_the_merged_gemm_splits_into_the_projection_and_the_head_weights(ratio, monkeypatch):
    # The ratio-2 projection is fp32; on CPU stand in for the CUDA bf16 x bf16 -> fp32 GEMM.
    monkeypatch.setattr(sparse, "linear_bf16_fp32", lambda x, w: x.float() @ w.float().t())
    compressor, indexer = _pair(ratio)
    x = torch.randn(5, HIDDEN, dtype=torch.bfloat16)
    want_proj = (
        compressor.project_fused(x) if ratio == 2 else compressor.wkv(x)
    )
    want_head = indexer.weights_proj(x)
    compressor.merge_index_head_weights(indexer)
    proj, head = compressor.project_with_index_head_weights(x)
    assert proj.dtype == want_proj.dtype and proj.shape == want_proj.shape
    torch.testing.assert_close(proj, want_proj, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(head.float(), want_head.float(), rtol=2e-2, atol=2e-2)
    # The projection's columns are read in place: rows a wider stride apart.
    assert proj.stride(0) == proj.shape[1] + HEADS


def _indexer(heads=HEADS):
    indexer = object.__new__(sparse.DeepseekV41Indexer)
    indexer._merged_head_weights = None
    indexer.softmax_scale = 128**-0.5
    indexer.n_heads = heads
    return indexer


def test_the_indexer_takes_the_head_weights_once_and_only_for_its_rows():
    indexer = _indexer()
    hw = torch.randn(3, HEADS + 2)[:, 2:]
    indexer.stash_head_weights(hw)
    assert indexer.take_head_weights(4) is None  # another batch's rows
    assert indexer.take_head_weights(3) is None  # the mismatch cleared it
    indexer.stash_head_weights(hw)
    assert indexer.take_head_weights(3) is hw
    assert indexer.take_head_weights(3) is None


def test_scaled_head_weights_round_like_weights_proj():
    indexer = _indexer()
    raw = torch.randn(3, HEADS, dtype=torch.float32)
    indexer.stash_head_weights(raw)
    got = indexer.head_weights(torch.zeros(3, HIDDEN))
    want = raw.to(torch.bfloat16) * indexer.head_weight_scale
    assert got.dtype == torch.bfloat16 and torch.equal(got, want)


def test_only_cuda_kv_source_layers_with_fused_writes_merge(monkeypatch):
    compressor, _ = _pair(2)
    indexer = object.__new__(sparse.DeepseekV41Indexer)
    attn = SimpleNamespace(compressor=compressor, indexer=indexer)
    monkeypatch.setenv("SGLANG_OPT_DSV41_MERGE_INDEX_WEIGHTS", "1")
    monkeypatch.setattr(v4, "_is_cuda", True)
    assert v4.merge_index_head_weights_enabled(attn)
    # Index-only layers (no compressor) and compressor-only layers keep their GEMMs.
    assert not v4.merge_index_head_weights_enabled(SimpleNamespace(compressor=compressor, indexer=None))
    assert not v4.merge_index_head_weights_enabled(SimpleNamespace(compressor=None, indexer=indexer))
    monkeypatch.setattr(v4, "_is_cuda", False)
    assert not v4.merge_index_head_weights_enabled(attn)
    monkeypatch.setattr(v4, "_is_cuda", True)
    compressor.use_fused_compress = False
    assert not v4.merge_index_head_weights_enabled(attn)
    compressor.use_fused_compress = True
    monkeypatch.setenv("SGLANG_OPT_DSV41_MERGE_INDEX_WEIGHTS", "0")
    assert not v4.merge_index_head_weights_enabled(attn)


def _blackwell():
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10


D, ROPE, PAGE, INDEX_HEADS = 512, 64, 64, 32


def _cache_inputs(n):
    from decoupled_engine.kernels.ops.attention.dsv4.kv_layout import KVLayout

    layout = KVLayout.V4
    cache = torch.zeros(16, layout.page_bytes(PAGE), dtype=torch.uint8, device="cuda")
    freqs = torch.randn(4096, ROPE, device="cuda")
    norm_weight = torch.randn(D, device="cuda", dtype=torch.bfloat16)
    return layout, cache, freqs, norm_weight


@pytest.mark.skipif(not _blackwell(), reason="the fused ratio-1/2 kernels are built for Blackwell here")
def test_ratio1_write_reads_a_strided_slice_in_place():
    from decoupled_engine.kernels.ops.attention.dsv4.low_ratio_compress import c1_decode_norm_rope_store

    n = 24
    layout, cache, freqs, norm_weight = _cache_inputs(n)
    full = torch.randn(n, D + INDEX_HEADS, device="cuda", dtype=torch.bfloat16)
    positions = torch.randint(1, 4000, (n,), device="cuda")
    out_loc = torch.randperm(16 * PAGE - 1, device="cuda")[:n] + 1
    out_loc[3] = 0  # a padded row writes nothing
    results = []
    for kv_input in (full[:, :D], full[:, :D].contiguous()):
        c = cache.clone()
        latent = c1_decode_norm_rope_store(
            kv_input, norm_weight, positions, out_loc, 1e-6, freqs, c, page_size=PAGE, layout=layout
        )
        results.append((latent, c))
    assert torch.equal(results[0][0], results[1][0]) and torch.equal(results[0][1], results[1][1])


@pytest.mark.skipif(not _blackwell(), reason="the fused ratio-1/2 kernels are built for Blackwell here")
@pytest.mark.parametrize("draft_len", [1, 6])
def test_ratio2_write_reads_a_strided_slice_in_place(draft_len):
    from decoupled_engine.kernels.ops.attention.dsv4.low_ratio_compress import c2_decode_norm_rope_store

    reqs, ring = 8, 8
    n = reqs * draft_len
    layout, cache, freqs, norm_weight = _cache_inputs(n)
    full = torch.randn(n, 2 * D + INDEX_HEADS, device="cuda")
    req = torch.arange(reqs, device="cuda").repeat_interleave(draft_len)
    start = torch.randint(1, 3000, (reqs,), device="cuda").repeat_interleave(draft_len)
    positions = start + torch.arange(draft_len, device="cuda").repeat(reqs)
    raw_out_loc = (torch.randperm(16 * PAGE - 1, device="cuda")[:n] + 1) * 2
    state = torch.randn(reqs * ring, 2 * D, device="cuda")
    results = []
    for kv_input in (full[:, : 2 * D], full[:, : 2 * D].contiguous()):
        c, s = cache.clone(), state.clone()
        latent = c2_decode_norm_rope_store(
            kv_input, s, norm_weight, positions, req, raw_out_loc, 1e-6, freqs, c,
            page_size=PAGE, ring_size=ring, draft_len=draft_len, layout=layout,
        )
        results.append((latent, c, s))
    # Only a row that completes a pair (odd position) writes its latent; the others stay unset.
    done = positions % 2 == 1
    assert torch.equal(results[0][0][done], results[1][0][done])
    assert torch.equal(results[0][1], results[1][1]) and torch.equal(results[0][2], results[1][2])


@pytest.mark.skipif(not _blackwell(), reason="the JIT index-query kernel is built for Blackwell here")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_index_queries_read_strided_head_weights_in_place(dtype):
    from decoupled_engine.kernels.ops.attention.dsv4.fp4_indexer_rope import index_q_rope_pack_weights

    tokens = 40
    queries = torch.randn(tokens, INDEX_HEADS, 128, device="cuda", dtype=torch.bfloat16)
    freqs = torch.randn(4096, ROPE, device="cuda")
    positions = torch.randint(0, 4096, (tokens,), device="cuda")
    full = torch.randn(tokens, 2 * D + INDEX_HEADS, device="cuda", dtype=dtype)
    strided = full[:, 2 * D :]
    # The reference is weights_proj's own output: bf16, contiguous.
    reference = strided.to(torch.bfloat16).contiguous()
    got = index_q_rope_pack_weights(queries, freqs, positions, strided, 0.0625)
    want = index_q_rope_pack_weights(queries, freqs, positions, reference, 0.0625)
    for g, w in zip(got, want):
        assert torch.equal(g, w)
