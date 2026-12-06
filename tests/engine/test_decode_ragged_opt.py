"""Unit tests for decode ragged-verify, MegaMoE tile heuristic, 1D indexer, and fast EPLB planning."""

from __future__ import annotations

import types

import pytest
import torch

pytest.importorskip("decoupled_engine")


def test_new_decode_ragged_opt_flags_default_off(monkeypatch):
    from decoupled_engine.srt.environ import envs

    monkeypatch.delenv("SGLANG_OPT_DSV41_COMPACT_RAGGED_ACCEPT", raising=False)
    monkeypatch.delenv("SGLANG_OPT_EPLB_FAST_PLAN", raising=False)
    assert envs.SGLANG_OPT_DSV41_COMPACT_RAGGED_ACCEPT.get() is False
    assert envs.SGLANG_OPT_EPLB_FAST_PLAN.get() is False


@pytest.mark.parametrize("dev_str", ["cpu", "cuda"])
def test_build_compact_row_map_and_swa_commit(dev_str):
    if dev_str == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from decoupled_engine.kernels.ops.speculative.dspark.commit_swa import (
        build_compact_row_map,
        committed_ring_swa_locations_compact,
        committed_swa_locations,
        committed_swa_locations_compact,
    )

    device = torch.device(dev_str)
    stride = 6
    # Include varied lens (1..6), trailing padded graph slots (0), and extra compact pad rows.
    verify_lens = torch.tensor([6, 1, 4, 2, 5, 0, 0, 0], dtype=torch.int32, device=device)
    real_total = int(verify_lens.sum().item())
    num_rows = real_total + 7  # trailing compact padding rows

    extend_start, row_to_req, row_within = build_compact_row_map(verify_lens, num_rows)
    assert extend_start.tolist() == [0, 6, 7, 11, 13, 18, 18, 18]
    exp_req = [0] * 6 + [1] * 1 + [2] * 4 + [3] * 2 + [4] * 5 + [-1] * 7
    exp_win = [0, 1, 2, 3, 4, 5, 0, 0, 1, 2, 3, 0, 1, 0, 1, 2, 3, 4] + [0] * 7
    assert row_to_req.tolist() == exp_req
    assert row_within.tolist() == exp_win

    # Also check middle zero and all-zero edge cases.
    vl_mid = torch.tensor([3, 0, 2, 0], dtype=torch.int32, device=device)
    es_m, r2r_m, rw_m = build_compact_row_map(vl_mid, 8)
    assert es_m.tolist() == [0, 3, 3, 5]
    assert r2r_m.tolist() == [0, 0, 0, 2, 2, -1, -1, -1]
    assert rw_m.tolist() == [0, 1, 2, 0, 1, 0, 0, 0]

    vl_zero = torch.zeros((4,), dtype=torch.int32, device=device)
    _, r2r_z, rw_z = build_compact_row_map(vl_zero, 5)
    assert r2r_z.tolist() == [-1] * 5
    assert rw_z.tolist() == [0] * 5

    # Compare compact SWA locations vs strided reference.
    bs_slots = verify_lens.shape[0]
    commit_lens = torch.tensor([4, 1, 4, 1, 3, 0, 0, 0], dtype=torch.int32, device=device)
    full_to_swa = torch.arange(1000, 1256, dtype=torch.int32, device=device)
    strided_cache_loc = torch.arange(bs_slots * stride, dtype=torch.int64, device=device) % 256
    compact_cache_loc = torch.zeros((num_rows,), dtype=torch.int64, device=device)
    strided_pos = torch.arange(100, 100 + bs_slots * stride, dtype=torch.int64, device=device)
    compact_pos = torch.zeros((num_rows,), dtype=torch.int64, device=device)
    for m in range(real_total):
        r = int(row_to_req[m].item())
        w = int(row_within[m].item())
        compact_cache_loc[m] = strided_cache_loc[r * stride + w]
        compact_pos[m] = strided_pos[r * stride + w]

    swa_compact = committed_swa_locations_compact(
        compact_cache_loc, full_to_swa, commit_lens, row_to_req, row_within
    )
    if dev_str == "cuda":
        swa_strided = committed_swa_locations(
            strided_cache_loc, full_to_swa, commit_lens, stride
        ).view(bs_slots, stride)
        for m in range(num_rows):
            r = int(row_to_req[m].item())
            w = int(row_within[m].item())
            expected = -1 if r < 0 else int(swa_strided[r, w].item())
            assert int(swa_compact[m].item()) == expected
    else:
        for m in range(num_rows):
            r = int(row_to_req[m].item())
            w = int(row_within[m].item())
            expected = (
                int(full_to_swa[compact_cache_loc[m]].item())
                if r >= 0 and w < int(commit_lens[r].item())
                else -1
            )
            assert int(swa_compact[m].item()) == expected

    # Compare compact ring SWA locations.
    ring_size = 64
    req_pool = torch.tensor([5, 2, 9, 1, 7, 0, 0, 0], dtype=torch.int64, device=device)
    ring_compact = committed_ring_swa_locations_compact(
        req_pool, compact_pos, commit_lens, row_to_req, row_within, ring_size
    )
    for m in range(num_rows):
        r = int(row_to_req[m].item())
        w = int(row_within[m].item())
        if r >= 0 and w < int(commit_lens[r].item()):
            expected = int(req_pool[r].item()) * ring_size + int(compact_pos[m].item()) % ring_size
        else:
            expected = -1
        assert int(ring_compact[m].item()) == expected


@pytest.mark.parametrize("dev_str", ["cpu", "cuda"])
@pytest.mark.parametrize("use_subset", [False, True])
@pytest.mark.parametrize("use_topk", [False, True])
@pytest.mark.parametrize("use_draft_lse", [False, True])
def test_compact_blockwise_rejection_bit_exact(
    monkeypatch, dev_str, use_subset, use_topk, use_draft_lse
):
    if dev_str == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from decoupled_engine.kernels.ops.speculative.dspark.blockwise_rejection import (
        BlockwiseRejection,
        make_rejection_noise,
        top_k_thresholds,
    )
    from decoupled_engine.kernels.ops.speculative.dspark.commit_swa import (
        build_compact_row_map,
    )

    monkeypatch.setenv("SGLANG_OPT_DSV41_FAST_TOPK_THRESHOLDS", "1")
    device = torch.device(dev_str)
    g = torch.Generator(device=device).manual_seed(20261206)

    bs_real = 12
    # Triton uses counter-based per-request RNG (independent of bs), so we test
    # padded graph_bs > bs_real directly; CPU torch reference uses a sequential
    # Generator whose draws depend on bs, so compare equal bs first then check padding.
    graph_bs = 16 if dev_str == "cuda" else bs_real
    stride = 6
    gamma = stride - 1
    target_vocab = 2048
    draft_vocab = 1024 if use_subset else target_vocab

    verify_lens_real = torch.tensor(
        [1, 2, 3, 4, 5, 6, 1, 6, 2, 5, 3, 4], dtype=torch.int32, device=device
    )
    verify_lens_graph = torch.cat(
        [verify_lens_real, torch.zeros((graph_bs - bs_real,), dtype=torch.int32, device=device)]
    )
    real_total = int(verify_lens_real.sum().item())
    num_compact_rows = real_total + 11  # trailing compact padding rows

    extend_start, row_to_req, row_within = build_compact_row_map(
        verify_lens_graph, num_compact_rows
    )

    dtype = torch.bfloat16 if dev_str == "cuda" else torch.float32
    strided_logits = torch.zeros((bs_real * stride, target_vocab), dtype=dtype, device=device)
    compact_logits = torch.randn((num_compact_rows, target_vocab), dtype=dtype, device=device, generator=g)
    # Copy real compact rows into strided layout; make rows >= vlens zero (matching existing scatter).
    for m in range(real_total):
        r = int(row_to_req[m].item())
        w = int(row_within[m].item())
        strided_logits[r * stride + w] = compact_logits[m]

    orig_to_sub = None
    if use_subset:
        perm = torch.randperm(target_vocab, generator=g, device=device)
        sub_to_orig = perm[:draft_vocab]
        orig_to_sub = torch.full((target_vocab,), -1, dtype=torch.int32, device=device)
        orig_to_sub[sub_to_orig] = torch.arange(draft_vocab, dtype=torch.int32, device=device)
        draft_ids = sub_to_orig[
            torch.randint(0, draft_vocab, (bs_real, gamma), generator=g, device=device)
        ]
    else:
        draft_ids = torch.randint(0, target_vocab, (bs_real, gamma), generator=g, device=device)

    anchors = torch.randint(0, target_vocab, (bs_real, 1), generator=g, device=device)
    cands_real = torch.cat([anchors, draft_ids], dim=1)
    cands_graph = torch.cat(
        [cands_real, torch.zeros((graph_bs - bs_real, stride), dtype=torch.int64, device=device)],
        dim=0,
    )

    # Bias draft logits slightly towards chosen draft_ids so we exercise mix of accepts/rejects/caps.
    draft_logits_real = torch.randn(
        (bs_real, gamma, draft_vocab), dtype=dtype, device=device, generator=g
    )
    draft_logits_graph = torch.cat(
        [
            draft_logits_real,
            torch.zeros((graph_bs - bs_real, gamma, draft_vocab), dtype=dtype, device=device),
        ],
        dim=0,
    )
    t_temps_real = torch.full((bs_real,), 0.8, dtype=torch.float32, device=device)
    d_temps_real = torch.full((bs_real,), 0.8, dtype=torch.float32, device=device)
    t_temps_graph = torch.full((graph_bs,), 0.8, dtype=torch.float32, device=device)
    d_temps_graph = torch.full((graph_bs,), 0.8, dtype=torch.float32, device=device)

    draft_lse_real = draft_lse_graph = None
    if use_draft_lse:
        draft_lse_real = torch.logsumexp(draft_logits_real.float() / 0.8, dim=-1)
        draft_lse_graph = torch.cat(
            [
                draft_lse_real,
                torch.zeros((graph_bs - bs_real, gamma), dtype=torch.float32, device=device),
            ],
            dim=0,
        )

    th_strided = th_compact = None
    if use_topk:
        top_ks_real = torch.tensor(
            [64, 128, target_vocab, 32, 256, 64, 16, 512, 64, 128, 32, 64],
            dtype=torch.int32,
            device=device,
        )
        top_ks_graph = torch.cat(
            [top_ks_real, torch.full((graph_bs - bs_real,), 64, dtype=torch.int32, device=device)]
        )
        th_strided = top_k_thresholds(
            strided_logits, top_ks_real, stride=stride, width=512
        )
        th_compact = top_k_thresholds(
            compact_logits, top_ks_graph, stride=stride, width=512, row_to_req=row_to_req
        )
        for m in range(real_total):
            r = int(row_to_req[m].item())
            w = int(row_within[m].item())
            assert th_compact[m].item() == th_strided[r * stride + w].item()

    noise_s = make_rejection_noise(12345, device)
    noise_c = make_rejection_noise(12345, device)

    cl_s, bon_s, _trim_s = BlockwiseRejection.execute(
        candidates=cands_real,
        target_logits=strided_logits,
        draft_logits=draft_logits_real,
        target_temperatures=t_temps_real,
        draft_temperatures=d_temps_real,
        noise=noise_s,
        cutoff_verify_lens=verify_lens_real,
        target_thresholds=th_strided,
        draft_lse=draft_lse_real,
        draft_vocab_orig_to_sub=orig_to_sub,
    )
    cl_c, bon_c, trim_c = BlockwiseRejection.execute(
        candidates=cands_graph,
        target_logits=compact_logits,
        draft_logits=draft_logits_graph,
        target_temperatures=t_temps_graph,
        draft_temperatures=d_temps_graph,
        noise=noise_c,
        cutoff_verify_lens=verify_lens_graph,
        target_thresholds=th_compact,
        draft_lse=draft_lse_graph,
        draft_vocab_orig_to_sub=orig_to_sub,
        extend_start_loc=extend_start,
        row_to_req=row_to_req,
        row_within=row_within,
    )

    assert torch.equal(cl_c[:bs_real], cl_s)
    assert torch.equal(bon_c[:bs_real], bon_s)
    if graph_bs > bs_real:
        assert torch.all(cl_c[bs_real:] == 0)
        assert torch.all(bon_c[bs_real:] == 0)
        assert torch.all(trim_c[bs_real:] == 0)
    assert int(noise_c.counter.item()) == int(noise_s.counter.item()) == 1

    if dev_str == "cpu":
        # Verify padded graph_bs > bs_real zero-invariants on CPU torch reference too.
        pad_n = 4
        vl_pad = torch.cat([verify_lens_real, torch.zeros((pad_n,), dtype=torch.int32)])
        es_p, r2r_p, rw_p = build_compact_row_map(vl_pad, num_compact_rows)
        cl_p, bon_p, trim_p = BlockwiseRejection.execute(
            candidates=torch.cat([cands_real, torch.zeros((pad_n, stride), dtype=torch.int64)]),
            target_logits=compact_logits,
            draft_logits=torch.cat([draft_logits_real, torch.zeros((pad_n, gamma, draft_vocab), dtype=dtype)]),
            target_temperatures=torch.cat([t_temps_real, torch.ones((pad_n,))]),
            draft_temperatures=torch.cat([d_temps_real, torch.ones((pad_n,))]),
            noise=make_rejection_noise(12345, device),
            cutoff_verify_lens=vl_pad,
            target_thresholds=None,
            draft_lse=None,
            draft_vocab_orig_to_sub=orig_to_sub,
            extend_start_loc=es_p,
            row_to_req=r2r_p,
            row_within=rw_p,
        )
        assert torch.all(cl_p[bs_real:] == 0)
        assert torch.all(bon_p[bs_real:] == 0)
        assert torch.all(trim_p[bs_real:] == 0)


def test_compute_spec_logprobs_compact_matches_strided():
    from decoupled_engine.srt.layers.logits_processor import LogitsProcessorOutput
    from decoupled_engine.srt.layers.logprob_processor import compute_spec_logprobs

    bs, stride, vocab = 4, 6, 128
    vlens = torch.tensor([6, 2, 4, 1], dtype=torch.int32)
    starts = torch.tensor([0, 6, 8, 12], dtype=torch.int32)
    m = int(vlens.sum().item())
    g = torch.Generator().manual_seed(7)
    compact_logits = torch.randn((m + 3, vocab), generator=g)
    strided_logits = torch.zeros((bs * stride, vocab))
    for r in range(bs):
        v = int(vlens[r])
        s = int(starts[r])
        strided_logits[r * stride : r * stride + v] = compact_logits[s : s + v]

    predict = torch.randint(0, vocab, (bs * stride,), generator=g)
    batch = types.SimpleNamespace(
        seq_lens=torch.ones((bs,), dtype=torch.int64),
        sampling_info=types.SimpleNamespace(
            is_all_greedy=False,
            temperatures=torch.full((bs, 1), 0.7, dtype=torch.float32),
        ),
        top_logprobs_nums=[5] * bs,
        token_ids_logprobs=[None] * bs,
    )
    out_s = LogitsProcessorOutput(next_token_logits=strided_logits)
    out_c = LogitsProcessorOutput(next_token_logits=compact_logits)
    compute_spec_logprobs(batch, out_s, predict, chain_stride=stride)
    compute_spec_logprobs(
        batch,
        out_c,
        predict,
        chain_stride=stride,
        chain_extend_start_loc=starts,
        chain_verify_lens=vlens,
    )
    for r in range(bs):
        v = int(vlens[r])
        assert torch.allclose(
            out_c.next_token_logprobs[r, :v], out_s.next_token_logprobs[r, :v], atol=1e-6
        )
        for j in range(v):
            idx = r * stride + j
            assert torch.equal(
                out_c.next_token_top_logprobs_idx[idx],
                out_s.next_token_top_logprobs_idx[idx],
            )
            assert torch.allclose(
                out_c.next_token_top_logprobs_val[idx],
                out_s.next_token_top_logprobs_val[idx],
                atol=1e-6,
            )


def test_sparse_table_get_request_ids_prefers_query_indices():
    from decoupled_engine.srt.layers.attention.dsv4.v41_indexer.sparse_table import (
        SparseTableBackend,
    )

    st = object.__new__(SparseTableBackend)
    q_idx = torch.tensor([0, 0, 1, 1, 2, 3], dtype=torch.int32)
    req_rows = torch.tensor([0, 0, 5, 5, 0, 0], dtype=torch.int64)
    inputs = types.SimpleNamespace(
        is_verify=True,
        req_rows=req_rows,
        paged_metadata=types.SimpleNamespace(query_indices=q_idx),
    )
    out = st._get_request_ids(inputs, 6, torch.device("cpu"))
    assert torch.equal(out, q_idx)

    inputs_none = types.SimpleNamespace(
        is_verify=True,
        req_rows=req_rows,
        paged_metadata=types.SimpleNamespace(query_indices=None),
    )
    out_fb = st._get_request_ids(inputs_none, 6, torch.device("cpu"))
    assert torch.equal(out_fb, req_rows.to(torch.int32))


def test_mega_moe_decode_tile_override_respects_experts_per_rank(monkeypatch):
    from decoupled_engine.srt.layers.moe.mega_moe import (
        _mega_moe_decode_tile_override,
        _mega_moe_decode_tile_override_for_buf,
    )

    monkeypatch.setenv("SGLANG_OPT_DEEPGEMM_MEGA_MOE_DECODE_TILES", "1")
    monkeypatch.delenv("DG_MEGA_MOE_TILES", raising=False)
    # Legacy high-EP / unspecified call keeps override.
    assert _mega_moe_decode_tile_override("fp8xfp4", 256) == "2,128,32,128,2"
    assert _mega_moe_decode_tile_override("fp8xfp4", 576) == "2,192,32,128,2"
    assert _mega_moe_decode_tile_override("fp8xfp4", 256, experts_per_rank=4) == "2,128,32,128,2"
    # At M<=160, keep block_m=128 across all EP sizes to avoid fused-shared-expert
    # block_m<=64 regression (+0.53..+2.53 ms/step).
    assert _mega_moe_decode_tile_override("fp8xfp4", 128, experts_per_rank=17) == "2,128,32,128,2"
    assert _mega_moe_decode_tile_override("fp8xfp4", 128, experts_per_rank=20) == "2,128,32,128,2"
    assert _mega_moe_decode_tile_override("fp8xfp4", 128, experts_per_rank=96) == "2,128,32,128,2"
    # EP24 (17 experts/rank) and EP20 (20 experts/rank) defer to DeepGEMM above M=160.
    assert _mega_moe_decode_tile_override("fp8xfp4", 256, experts_per_rank=17) is None
    assert _mega_moe_decode_tile_override("fp8xfp4", 576, experts_per_rank=17) is None
    assert _mega_moe_decode_tile_override("fp8xfp4", 640, experts_per_rank=20) is None
    assert _mega_moe_decode_tile_override("fp8xfp4", 704, experts_per_rank=20) is None
    # EP4 (96 experts/rank) keeps block_m=128 for M<=400 (avoids skewed-routing block_m=32)
    # and defers to DeepGEMM (block_m=64) above M=400.
    assert _mega_moe_decode_tile_override("fp8xfp4", 384, experts_per_rank=96) == "2,128,32,128,2"
    assert _mega_moe_decode_tile_override("fp8xfp4", 512, experts_per_rank=96) is None

    # Shared helper used by both mega_moe_input_target and run_mega_routed_experts.
    class _FakeGroup:
        def __init__(self, sz):
            self._sz = sz

        def size(self):
            return self._sz

    for num_experts, ep_sz, M, expected in [
        (384, 4, 128, "2,128,32,128,2"),
        (384, 4, 384, "2,128,32,128,2"),
        (384, 4, 512, None),
        (400, 20, 128, "2,128,32,128,2"),
        (400, 20, 640, None),
        (408, 24, 128, "2,128,32,128,2"),
        (408, 24, 576, None),
        (384, 64, 256, "2,128,32,128,2"),
        (384, 64, 512, "2,192,32,128,2"),
    ]:
        buf = types.SimpleNamespace(
            mma_type="fp8xfp4", num_experts=num_experts, group=_FakeGroup(ep_sz)
        )
        assert _mega_moe_decode_tile_override_for_buf(buf, M) == expected


def test_eplb_fast_plan_bit_exact(monkeypatch):
    import numpy as np

    from decoupled_engine.srt.eplb.active_replicas import (
        ActiveLayout,
        build_active_map_with_redundant_rows,
    )

    num_layers, num_experts, ep_size, gpus, red, base_r, slots = 8, 384, 24, 4, 4, 96, 17
    nnodes = ep_size // gpus
    rows_per_rank = base_r + red
    p2l_4d = np.zeros((num_layers, nnodes, gpus, rows_per_rank), dtype=np.int64)
    for l_idx in range(num_layers):
        for g_idx in range(gpus):
            p2l_4d[l_idx, :, g_idx, :base_r] = np.arange(g_idx * base_r, (g_idx + 1) * base_r)
            p2l_4d[l_idx, :, g_idx, base_r:] = ((g_idx + 1) % gpus) * base_r + np.arange(red)
    p2l = torch.from_numpy(p2l_4d.reshape(num_layers, ep_size * rows_per_rank))
    rng = np.random.default_rng(99)
    tokens = torch.from_numpy(rng.exponential(1000.0, size=(32, num_layers, num_experts)).astype(np.float32))
    layout = ActiveLayout(ep_size=ep_size, rows_per_rank=rows_per_rank, slots_per_rank=slots, store=True)

    monkeypatch.setenv("SGLANG_OPT_EPLB_FAST_PLAN", "0")
    ref_p2l, ref_active, ref_valid = build_active_map_with_redundant_rows(
        p2l, tokens, layout, num_experts, 24, gpus, red, 24
    )
    monkeypatch.setenv("SGLANG_OPT_EPLB_FAST_PLAN", "1")
    fast_p2l, fast_active, fast_valid = build_active_map_with_redundant_rows(
        p2l, tokens, layout, num_experts, 24, gpus, red, 24
    )
    assert torch.equal(fast_p2l, ref_p2l)
    assert torch.equal(fast_active, ref_active)
    assert torch.equal(fast_valid, ref_valid)


def test_observers_needs_strided_target_logits(monkeypatch):
    from decoupled_engine.srt.speculative.dspark_components.dspark_observability import (
        DsparkStepObservers,
    )

    monkeypatch.delenv("SGLANG_DSPARK_DEBUG_CONFIDENCE_METRICS", raising=False)
    obs = object.__new__(DsparkStepObservers)
    obs._sts_collect_path = ""
    obs._block_accept_recorder = None
    assert obs.needs_strided_target_logits is False
    monkeypatch.setenv("SGLANG_DSPARK_DEBUG_CONFIDENCE_METRICS", "1")
    assert obs.needs_strided_target_logits is True
    monkeypatch.delenv("SGLANG_DSPARK_DEBUG_CONFIDENCE_METRICS", raising=False)
    obs._sts_collect_path = "/tmp/sts.jsonl"
    assert obs.needs_strided_target_logits is True
    obs._sts_collect_path = ""
    obs._block_accept_recorder = object()
    assert obs.needs_strided_target_logits is True


def test_ragged_io_multi_variant_lookup():
    from decoupled_engine.srt.speculative.dspark_components.dspark_verify import (
        DsparkVerifyEpilogue,
    )

    ep = object.__new__(DsparkVerifyEpilogue)
    ep.ragged_io = {}
    ep._ragged_io_by_ptr = {}

    # Variant 1 (e.g. candidate_unfiltered for <=16K) and Variant 2 (full sparse >16K)
    # both capture at num_tokens=128 with distinct CUDA-graph output buffers.
    l1, h1 = torch.zeros((128, 32)), torch.zeros((128, 16))
    l2, h2 = torch.zeros((128, 32)), torch.zeros((128, 16))
    ep.ragged_io[128] = (l1, h1)
    ep._ragged_io_by_ptr[(128, l1.data_ptr(), h1.data_ptr())] = (l1, h1)
    ep.ragged_io[128] = (l2, h2)
    ep._ragged_io_by_ptr[(128, l2.data_ptr(), h2.data_ptr())] = (l2, h2)

    assert ep.find_ragged_io(128, l1, h1) == (l1, h1)
    assert ep.find_ragged_io(128, l2, h2) == (l2, h2)
    assert ep.find_ragged_io(128, torch.zeros((128, 32)), h2) is None
    assert ep.find_ragged_io(256, l2, h2) is None


def test_target_verify_executor_resets_compact_state_on_non_compact():
    from decoupled_engine.srt.speculative.dspark_components.dspark_verify import (
        TargetVerifyExecutor,
    )

    ex = object.__new__(TargetVerifyExecutor)
    ex._last_compact_logits_buf = torch.zeros((4, 8))
    ex._last_compact_hidden_buf = torch.zeros((4, 8))
    ex._last_compact_positions = torch.zeros((4,), dtype=torch.int64)
    ex._last_compact_cache_loc = torch.zeros((4,), dtype=torch.int64)
    ex._last_compact_window_index = torch.zeros((4,), dtype=torch.int64)
    ex._last_verify_was_compact = True

    ex._reset_compact_state()
    assert ex._last_verify_was_compact is False
    assert ex._last_compact_logits_buf is None
    assert ex._last_compact_hidden_buf is None
    assert ex._last_compact_positions is None
    assert ex._last_compact_cache_loc is None
    assert ex._last_compact_window_index is None


@pytest.mark.parametrize("fast_prep", ["0", "1"])
def test_dflash_prepare_for_decode_cpu_ring_no_overlap_clobber(monkeypatch, fast_prep):
    from unittest.mock import patch

    from decoupled_engine.srt.speculative.dflash_info_v2 import (
        _PREPARE_CPU_RING_DEPTH,
        DFlashDraftInputV2,
    )

    monkeypatch.setenv("SGLANG_OPT_DECODE_FAST_BATCH_PREP", fast_prep)
    di = DFlashDraftInputV2.create_idle_input(device="cpu")

    # Simulate consecutive overlapped decode steps with request-finish churn and
    # growing batch sizes (32 -> 64 -> 48 -> 96) while retaining step k's CPU
    # H2D source tensors and batch.seq_lens_cpu before step k+1 prepares.
    step_specs = [
        (32, 1024),
        (64, 131072),
        (48, 4096),
        (96, 262144),
    ]
    assert len(step_specs) == _PREPARE_CPU_RING_DEPTH

    retained = []
    for step_idx, (bs, base_len) in enumerate(step_specs):
        reqs = [
            types.SimpleNamespace(
                kv=types.SimpleNamespace(
                    kv_allocated_len=base_len + 256 * (i + 1),
                    kv_committed_len=base_len + 256 * (i + 1) - 4,
                ),
                sampling_params=types.SimpleNamespace(top_k=64),
                decode_batch_idx=step_idx,
            )
            for i in range(bs)
        ]
        batch = types.SimpleNamespace(
            device="cpu",
            reqs=reqs,
            batch_size=lambda r=reqs: len(r),
            maybe_evict_swa=lambda: None,
            token_to_kv_pool_allocator=types.SimpleNamespace(page_size=256),
            tree_cache=types.SimpleNamespace(),
            req_to_token_pool=types.SimpleNamespace(),
            req_pool_indices=torch.arange(bs, dtype=torch.int64),
            seq_lens_cpu=None,
            seq_lens_sum=None,
        )
        captured = {}

        def _fake_alloc(*args, **kwargs):
            # Retain the live views (NOT clones!) to mirror an in-flight async H2D DMA.
            captured["cur_view"] = kwargs["cur_kv_lens_cpu"]
            captured["nxt_view"] = kwargs["nxt_kv_lens_cpu"]
            captured["cur_snap"] = kwargs["cur_kv_lens_cpu"].clone()
            captured["nxt_snap"] = kwargs["nxt_kv_lens_cpu"].clone()

        with (
            patch(
                "decoupled_engine.srt.speculative.dflash_info_v2.get_spec",
                return_value=types.SimpleNamespace(speculative_num_draft_tokens=5),
            ),
            patch(
                "decoupled_engine.srt.speculative.dflash_info_v2.alloc_for_spec_decode",
                side_effect=_fake_alloc,
            ),
        ):
            di.prepare_for_decode(batch)

        retained.append(
            (
                batch.seq_lens_cpu,
                batch.seq_lens_cpu.clone(),
                captured["cur_view"],
                captured["cur_snap"],
                captured["nxt_view"],
                captured["nxt_snap"],
            )
        )

    # All _PREPARE_CPU_RING_DEPTH consecutive steps must occupy distinct host buffers
    # and none of the earlier steps' live views may be mutated by later steps or by
    # per-slot capacity growth.
    assert len({r[0].data_ptr() for r in retained}) == _PREPARE_CPU_RING_DEPTH
    assert len({r[2].data_ptr() for r in retained}) == _PREPARE_CPU_RING_DEPTH
    assert len({r[4].data_ptr() for r in retained}) == _PREPARE_CPU_RING_DEPTH
    for seq_v, seq_s, cur_v, cur_s, nxt_v, nxt_s in retained:
        assert torch.equal(seq_v, seq_s)
        assert torch.equal(cur_v, cur_s)
        assert torch.equal(nxt_v, nxt_s)

    # Step _PREPARE_CPU_RING_DEPTH wraps cleanly back to slot 0 without reallocating
    # once slot 0 has enough capacity.
    reqs_wrap = [
        types.SimpleNamespace(
            kv=types.SimpleNamespace(kv_allocated_len=512, kv_committed_len=500),
            sampling_params=types.SimpleNamespace(top_k=64),
            decode_batch_idx=4,
        )
        for _ in range(16)
    ]
    batch_wrap = types.SimpleNamespace(
        device="cpu",
        reqs=reqs_wrap,
        batch_size=lambda: len(reqs_wrap),
        maybe_evict_swa=lambda: None,
        token_to_kv_pool_allocator=types.SimpleNamespace(page_size=256),
        tree_cache=types.SimpleNamespace(),
        req_to_token_pool=types.SimpleNamespace(),
        req_pool_indices=torch.arange(16, dtype=torch.int64),
        seq_lens_cpu=None,
        seq_lens_sum=None,
    )
    wrap_ptrs = {}

    def _fake_alloc_wrap(*args, **kwargs):
        wrap_ptrs["cur"] = kwargs["cur_kv_lens_cpu"].data_ptr()
        wrap_ptrs["nxt"] = kwargs["nxt_kv_lens_cpu"].data_ptr()

    with (
        patch(
            "decoupled_engine.srt.speculative.dflash_info_v2.get_spec",
            return_value=types.SimpleNamespace(speculative_num_draft_tokens=5),
        ),
        patch(
            "decoupled_engine.srt.speculative.dflash_info_v2.alloc_for_spec_decode",
            side_effect=_fake_alloc_wrap,
        ),
    ):
        di.prepare_for_decode(batch_wrap)

    assert batch_wrap.seq_lens_cpu.data_ptr() == retained[0][0].data_ptr()
    assert wrap_ptrs["cur"] == retained[0][2].data_ptr()
    assert wrap_ptrs["nxt"] == retained[0][4].data_ptr()
    # Slots 1..3 remain untouched during slot-0 reuse.
    for seq_v, seq_s, cur_v, cur_s, nxt_v, nxt_s in retained[1:]:
        assert torch.equal(seq_v, seq_s)
        assert torch.equal(cur_v, cur_s)
        assert torch.equal(nxt_v, nxt_s)

