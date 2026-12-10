# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Unit tests for online confidence-adaptive MTP_VARLEN verification."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

from decoupled_engine.kernels.ops.speculative.dspark.dspark_schedule import (  # noqa: E402
    ScheduleVerifyLensTopk,
)
from decoupled_engine.srt.environ import envs  # noqa: E402
from decoupled_engine.srt.speculative.dspark_components.dspark_planner import (  # noqa: E402
    DSparkScheduleConfig,
)
from decoupled_engine.srt.speculative.dspark_components.online_mtp_varlen import (  # noqa: E402
    ForwardRuntimeEstimator,
    OnlineMtpVarlenPlanner,
    OnlineRuntimeProbe,
    SamplerRuntimeEstimator,
    build_online_mtp_varlen_token_buckets,
    interpolate_decode_perf_curve,
)
from decoupled_engine.srt.speculative.ragged_verify import (  # noqa: E402
    online_mtp_varlen_enabled,
)


def test_online_mtp_varlen_flags_default_off():
    assert envs.SGLANG_OPT_DSV41_MTP_VARLEN_ONLINE.default is False
    assert envs.SGLANG_OPT_DSV41_MTP_VARLEN_BUCKET_INTERVAL.default == 0
    assert envs.SGLANG_OPT_DSV41_MTP_VARLEN_MIN_VERIFY_RATIO.default == 0.0
    assert online_mtp_varlen_enabled() is False


def test_online_mtp_varlen_mode_gating(monkeypatch):
    # Static mode keeps online MTP_VARLEN off even when env bool is set.
    monkeypatch.setenv("SGLANG_RAGGED_VERIFY_MODE", "static")
    monkeypatch.setenv("SGLANG_OPT_DSV41_MTP_VARLEN_ONLINE", "1")
    monkeypatch.setenv("SGLANG_OPT_DSV41_RP_TOPT_SPEC", "")
    assert online_mtp_varlen_enabled() is False

    # Compact mode without rp_topt enables online MTP_VARLEN.
    monkeypatch.setenv("SGLANG_RAGGED_VERIFY_MODE", "compact")
    assert online_mtp_varlen_enabled() is True

    # Explicit static rp_topt takes precedence over online MTP_VARLEN.
    monkeypatch.setenv("SGLANG_OPT_DSV41_RP_TOPT_SPEC", "32:192,128:512")
    assert online_mtp_varlen_enabled() is False


def test_sampler_runtime_estimator_window_and_median():
    est = SamplerRuntimeEstimator()
    for v in (1.0, 2.0, 3.0, 4.0):
        est.update(v)
        assert est.get() is None  # < _MIN_SAMPLES (5)
    est.update(5.0)
    assert est.get() == pytest.approx(3.0)
    # NaN / negative inputs are ignored.
    est.update(float("nan"))
    est.update(-2.0)
    assert est.get() == pytest.approx(3.0)
    # Fill past window size (9) with larger values; old entries roll off.
    for v in (10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0):
        est.update(v)
    assert est.get() == pytest.approx(14.0)


def test_forward_runtime_estimator_two_level_median():
    est = ForwardRuntimeEstimator()
    assert est.get() == 0.0
    # Fewer than 10 samples in a bucket does not qualify.
    for _ in range(9):
        est.update(256, 0.010)
    assert est.get() == 0.0
    # 10th sample activates bucket 256 (median 0.010).
    est.update(256, 0.010)
    assert est.get() == pytest.approx(0.010)
    # Add two more qualified buckets with medians 0.020 and 0.030 -> outer median 0.020.
    for _ in range(10):
        est.update(384, 0.020)
        est.update(512, 0.030)
    assert est.get() == pytest.approx(0.020)
    # NaN ignored.
    est.update(512, float("nan"))
    assert est.get() == pytest.approx(0.020)


def test_build_online_mtp_varlen_token_buckets():
    capture_bs = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128]
    buckets = build_online_mtp_varlen_token_buckets(
        capture_bs=capture_bs, max_bs=128, req_width=6, interval=16
    )
    # Exact small batches preserved (bs <= 16).
    for b in (1, 2, 4, 8, 12, 16):
        assert b * 6 in buckets
    # Fine 16-token spacing across mid/high decode region up to 768.
    for t in range(96, 769, 16):
        assert t in buckets
    assert buckets[-1] == 128 * 6
    assert buckets == sorted(set(buckets))

    # Extended max_bs=256 steps by 32 above 768.
    buckets_256 = build_online_mtp_varlen_token_buckets(
        capture_bs=capture_bs + [160, 192, 224, 256],
        max_bs=256,
        req_width=6,
        interval=16,
    )
    assert 800 in buckets_256
    assert 816 not in buckets_256
    assert buckets_256[-1] == 256 * 6


def test_interpolate_decode_perf_curve_preserves_fast_aligned_buckets():
    anchors = [(6, 7.0), (192, 9.5), (384, 9.4), (768, 13.0)]  # faster aligned bucket at 384
    all_buckets = [6, 96, 192, 288, 384, 576, 768]
    curve = interpolate_decode_perf_curve(anchors=anchors, all_buckets=all_buckets)
    sizes = [g for g, _ in curve]
    assert sizes == all_buckets
    # Fast tile-aligned bucket at 384 is preserved rather than artificially clamped upward.
    assert dict(curve)[384] == pytest.approx(9.4)
    assert dict(curve)[576] == pytest.approx(11.2)


def test_online_mtp_varlen_high_conf_vs_low_conf_and_slope_adaptation():
    buckets = build_online_mtp_varlen_token_buckets(
        capture_bs=[1, 2, 4, 8, 16, 32, 64, 96, 128, 192],
        max_bs=192,
        req_width=6,
        interval=16,
    )
    # Realistic GB300 zero-ctx baseline curve (approx 8.2 ms floor + 0.0065 ms/tok).
    anchors = [(g, 8.2 + 0.0065 * g) for g in (6, 96, 192, 384, 576, 768, 1152)]
    curve = interpolate_decode_perf_curve(anchors=anchors, all_buckets=buckets)

    planner = OnlineMtpVarlenPlanner(gamma=5, min_verify_ratio=0.0)
    planner.set_decode_perf_curve(curve)

    # Seed realistic draft+accept overhead (~3.2 ms) and moderate long-ctx slope (+0.006 ms/tok).
    for _ in range(12):
        planner.update_runtime(
            num_seqs=64,
            graph_size=384,
            forward_ms=(8.2 + 0.0065 * 384) + 0.006 * 384,
            sampler_ms=3.2,
        )

    # Case 1: High-confidence CC workload at bs=64 -> should NOT over-clip!
    # Survival probs ~ [0.94, 0.88, 0.82, 0.76, 0.70] (avg accept ~ 4.1+1 = 5.1)
    high_conf = torch.tensor([[0.94, 0.88, 0.82, 0.76, 0.70]], dtype=torch.float32).repeat(
        64, 1
    )
    dec_high = planner.select_budget(lagged_survival=high_conf)
    assert dec_high is not None
    # Keeps nearly full verify width (>= 5.0 rows/seq) on high-confidence CC.
    assert dec_high.graph_num_tokens >= 64 * 5

    # Case 2: Low-confidence workload at bs=128 -> prunes aggressively!
    low_conf = torch.tensor([[0.55, 0.25, 0.10, 0.04, 0.01]], dtype=torch.float32).repeat(
        128, 1
    )
    dec_low = planner.select_budget(lagged_survival=low_conf)
    assert dec_low is not None
    assert dec_low.graph_num_tokens < 128 * 4  # pruned well below full 768

    # Case 3: Heavy long-ctx slope growth causes planner to prune more tightly at bs=128.
    mid_conf = torch.tensor([[0.80, 0.62, 0.45, 0.30, 0.18]], dtype=torch.float32).repeat(
        128, 1
    )
    dec_before = planner.select_budget(lagged_survival=mid_conf)
    assert dec_before is not None

    planner_heavy = OnlineMtpVarlenPlanner(gamma=5, min_verify_ratio=0.0)
    planner_heavy.set_decode_perf_curve(curve)
    for _ in range(12):
        planner_heavy.update_runtime(
            num_seqs=128,
            graph_size=512,
            forward_ms=(8.2 + 0.0065 * 512) + 0.025 * 512,  # steep 170K ctx slope
            sampler_ms=3.2,
        )
    dec_heavy = planner_heavy.select_budget(lagged_survival=mid_conf)
    assert dec_heavy is not None
    assert dec_heavy.graph_num_tokens < dec_before.graph_num_tokens

    # Case 4: min_verify_ratio floor enforces minimum token count.
    planner_floor = OnlineMtpVarlenPlanner(gamma=5, min_verify_ratio=0.75)
    planner_floor.set_decode_perf_curve(curve)
    dec_floor = planner_floor.select_budget(lagged_survival=low_conf)
    assert dec_floor is not None
    assert dec_floor.graph_num_tokens >= int(round(128 * 6 * 0.75))


def test_proc4_causal_independence_of_schedule_verify_lens():
    """Proc 4 lossless invariant: for any request r and draft position j,
    whether token (r, j) is verified (I[verify_len[r] >= j + 2]) MUST be
    completely invariant to confidence[r, j + 1:] (future draft positions).
    Combined with N-2 lagged budget selection (independent of step-N drafts),
    this guarantees exact distribution preservation."""
    gen = torch.Generator().manual_seed(20261203)
    cfg = DSparkScheduleConfig(gamma=5)
    bs = 16
    for _ in range(40):
        conf = torch.rand((bs, 5), generator=gen, dtype=torch.float32) * 0.9 + 0.05
        budget = int(torch.randint(1, bs * 5, (1,), generator=gen).item())
        base_lens = ScheduleVerifyLensTopk.execute(
            confidence=conf, budget=budget, cfg=cfg
        )
        # Pick random request r and draft position j in 0..3; perturb j+1..4 to extremes.
        r = int(torch.randint(0, bs, (1,), generator=gen).item())
        j = int(torch.randint(0, 4, (1,), generator=gen).item())
        for extreme in (0.0, 1.0):
            perturbed = conf.clone()
            perturbed[r, j + 1 :] = extreme
            pert_lens = ScheduleVerifyLensTopk.execute(
                confidence=perturbed, budget=budget, cfg=cfg
            )
            # verify_len >= j + 2 means anchor (pos 0) + draft positions 0..j are verified.
            assert bool(base_lens[r] >= j + 2) == bool(pert_lens[r] >= j + 2)


def test_online_runtime_probe_deduplicates_aliased_events():
    class FakeEvent:
        def __init__(self, t_ms: float) -> None:
            self.t_ms = t_ms

        def query(self) -> bool:
            return True

        def elapsed_time(self, other: "FakeEvent") -> float:
            return other.t_ms - self.t_ms

    planner = OnlineMtpVarlenPlanner(gamma=5)
    planner.set_decode_perf_curve([(64, 8.0), (128, 9.0)])
    probe = OnlineRuntimeProbe(planner)
    e_ds, e_de = FakeEvent(0.0), FakeEvent(1.0)
    e_vs, e_ve = FakeEvent(1.5), FakeEvent(10.5)
    e_ae = FakeEvent(11.2)
    # accept_start intentionally aliases verify_end to include post-verify scatter in sampler_ms.
    probe.record_step(
        num_seqs=16,
        graph_size=64,
        draft_start=e_ds,
        draft_end=e_de,
        verify_start=e_vs,
        verify_end=e_ve,
        accept_start=e_ve,
        accept_end=e_ae,
    )
    assert probe.drain_completed() == 1
    assert planner.runtime_updates == 1
    # Pool must contain exactly 5 unique events (not 6 with duplicated verify_end).
    assert len(probe._pool) == 5
    assert len({id(e) for e in probe._pool}) == 5


def test_mtp_varlen_glue_all_tiers_flag_default_off():
    from decoupled_engine.srt.environ import envs

    assert envs.SGLANG_OPT_DSV41_MTP_VARLEN_GLUE_ALL_TIERS.default is False


def test_online_mtp_update_runtime_guards_small_buckets_and_outliers():
    planner = OnlineMtpVarlenPlanner(gamma=5)
    planner.set_decode_perf_curve([(6, 6.5), (64, 9.0), (384, 14.0)])
    # Tiny warmup buckets (graph_size < 64) must not poison forward slope.
    for _ in range(15):
        planner.update_runtime(num_seqs=1, graph_size=6, forward_ms=7.1, sampler_ms=0.8)
    assert planner.current_slope_ms() == 0.0
    # Extreme EPLB / GC pause outliers must be filtered out.
    for _ in range(15):
        planner.update_runtime(num_seqs=64, graph_size=384, forward_ms=850.0, sampler_ms=120.0)
    assert planner.current_slope_ms() == 0.0
    assert planner.current_sampler_ms(64) == pytest.approx(0.8, abs=1e-6)
    # Normal large-bucket observations update slope cleanly.
    for _ in range(12):
        planner.update_runtime(num_seqs=64, graph_size=384, forward_ms=15.92, sampler_ms=1.9)
    assert planner.current_slope_ms() == pytest.approx((15.92 - 14.0) / 384.0, abs=1e-5)
    assert planner.current_sampler_ms(64) == pytest.approx(1.9, abs=1e-6)


def test_stage_ragged_layout_into_matches_reference():
    from decoupled_engine.kernels.ops.speculative.ragged_verify_kernels import (
        build_qo_indptr,
        pad_verify_lens_to_bucket,
        stage_ragged_layout_into,
    )

    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        for bs, padded_bs, graph_num_tokens, vls in [
            (4, 16, 48, [6, 3, 5, 2]),
            (4, 4, 24, [6, 6, 6, 6]),
            (5, 8, 28, [6, 5, 4, 3, 2]),
            (1, 6, 12, [4]),
        ]:
            vl = torch.tensor(vls, dtype=torch.int32, device=dev)
            ref_vl = pad_verify_lens_to_bucket(
                verify_lens=vl,
                graph_num_tokens=graph_num_tokens,
                bs=bs,
                padded_bs=padded_bs,
            )
            ref_ind = build_qo_indptr(verify_lens=ref_vl)
            out_vl = torch.empty(padded_bs, dtype=torch.int32, device=dev)
            out_qo = torch.empty(padded_bs + 1, dtype=torch.int32, device=dev)
            out_start = torch.empty(padded_bs, dtype=torch.int32, device=dev)
            stage_ragged_layout_into(
                verify_lens=vl,
                bs=bs,
                padded_bs=padded_bs,
                graph_num_tokens=graph_num_tokens,
                out_verify_lens=out_vl,
                out_qo_indptr=out_qo,
                out_extend_start_loc=out_start,
            )
            assert torch.equal(out_vl, ref_vl)
            assert torch.equal(out_qo, ref_ind.qo_indptr)
            assert torch.equal(out_start, ref_ind.extend_start_loc)


def test_build_ragged_verify_window_fused_cache_2d_matches_legacy():
    from types import SimpleNamespace

    from decoupled_engine.kernels.ops.speculative.dspark.dspark_verify_window import (
        BuildRaggedVerifyWindow,
    )
    from decoupled_engine.srt.speculative.ragged_verify import RaggedVerifyLayout

    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        bs, stride, graph_num_tokens = 6, 6, 32
        gamma = stride - 1
        req_to_token = torch.arange(10 * 64, dtype=torch.int32, device=dev).view(10, 64)
        req_pool_indices = torch.tensor([7, 2, 9, 0, 4, 5], dtype=torch.int32, device=dev)
        seq_lens = torch.tensor([10, 20, 5, 31, 12, 8], dtype=torch.int32, device=dev)
        vls_list = [6, 4, 2, 5, 1, 6]
        vls = torch.tensor(vls_list, dtype=torch.int32, device=dev)
        layout = RaggedVerifyLayout.from_verify_lens_device(
            verify_lens=vls, graph_num_tokens=graph_num_tokens
        )
        draft_block_ids = (
            torch.arange(bs * gamma, dtype=torch.int64, device=dev).view(bs, gamma) + 100
        )
        draft_tokens = (
            torch.arange(bs * gamma, dtype=torch.int64, device=dev).view(bs, gamma) + 500
        )
        cache_loc_2d = torch.empty((bs, stride), dtype=torch.int32, device=dev)
        for r in range(bs):
            for c in range(stride):
                cache_loc_2d[r, c] = req_to_token[
                    int(req_pool_indices[r]), int(seq_lens[r]) + c
                ]
        batch = SimpleNamespace(seq_lens=seq_lens, req_pool_indices=req_pool_indices)
        runner = SimpleNamespace(
            req_to_token_pool=SimpleNamespace(req_to_token=req_to_token)
        )
        fused = BuildRaggedVerifyWindow.execute(
            batch=batch,
            layout=layout,
            draft_block_ids=draft_block_ids,
            draft_tokens=draft_tokens,
            bs=bs,
            device=dev,
            verify_num_draft_tokens=stride,
            model_runner=runner,
            verify_cache_loc_2d=cache_loc_2d,
        )

        # Analytical ground truth (works on both CPU and CUDA).
        exp_pos, exp_cl, exp_ids, exp_widx = [], [], [], []
        for r, vl in enumerate(vls_list):
            p0 = int(seq_lens[r])
            for w in range(vl):
                exp_pos.append(p0 + w)
                exp_cl.append(int(cache_loc_2d[r, w]))
                exp_ids.append(
                    int(draft_block_ids[r, 0]) if w == 0 else int(draft_tokens[r, w - 1])
                )
                exp_widx.append(r * stride + w)
        while len(exp_pos) < graph_num_tokens:
            exp_pos.append(0)
            exp_cl.append(0)
            exp_ids.append(0)
            exp_widx.append(-1)
        assert fused.positions.tolist() == exp_pos
        assert fused.verify_cache_loc.tolist() == exp_cl
        assert fused.verify_ids.tolist() == exp_ids
        assert fused.window_index.tolist() == exp_widx

        # On CUDA, also verify bit-exact match against the legacy Triton path.
        if dev == "cuda":
            ref = BuildRaggedVerifyWindow.execute(
                batch=batch,
                layout=layout,
                draft_block_ids=draft_block_ids,
                draft_tokens=draft_tokens,
                bs=bs,
                device=dev,
                verify_num_draft_tokens=stride,
                model_runner=runner,
                verify_cache_loc_2d=None,
            )
            assert torch.equal(fused.positions, ref.positions)
            assert torch.equal(fused.verify_cache_loc, ref.verify_cache_loc)
            assert torch.equal(fused.verify_ids, ref.verify_ids)
            assert torch.equal(fused.window_index, ref.window_index)


def test_w3_flags_default_off():
    from decoupled_engine.srt.environ import envs

    assert envs.SGLANG_OPT_DSV41_MTP_VARLEN_TIGHT_SLOTS.default is False
    assert envs.SGLANG_OPT_DSV41_MTP_VARLEN_DP_GLOBAL_FILL.default is False
    assert envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_DECODE_TILES.default is False


def test_tight_ragged_capture_slots_monotone_and_bounded():
    from decoupled_engine.srt.speculative.dspark_components.online_mtp_varlen import (
        build_online_mtp_varlen_token_buckets,
        tight_ragged_capture_slots,
    )

    max_bs = 192
    req_width = 6
    buckets = build_online_mtp_varlen_token_buckets(
        capture_bs=[1, 2, 4, 8, 16, 32, 64, 96, 128, 192],
        max_bs=max_bs,
        req_width=req_width,
        interval=16,
    )
    slots = [
        tight_ragged_capture_slots(t, max_bs=max_bs, req_width=req_width)
        for t in buckets
    ]
    # Strictly monotone non-decreasing, bounded by [1, min(t, max_bs)],
    # and dramatically smaller than max_bs on mid decode tiers (e.g. 336 -> 112).
    assert slots == sorted(slots)
    assert all(1 <= s <= min(t, max_bs) for t, s in zip(buckets, slots))
    assert slots[-1] == max_bs
    assert tight_ragged_capture_slots(336, max_bs=256, req_width=6) == 112
    assert tight_ragged_capture_slots(384, max_bs=256, req_width=6) == 128


def test_online_mtp_select_budget_respects_tight_bucket_slots():
    from decoupled_engine.srt.speculative.dspark_components.online_mtp_varlen import (
        tight_ragged_capture_slots,
    )

    buckets = [64, 128, 192, 224, 256, 320, 384, 448, 512]
    # Steep cost curve that would prefer 128 tokens if slots weren't enforced.
    curve = [(b, 5.0 + 0.05 * b) for b in buckets]
    bucket_slots = {b: tight_ragged_capture_slots(b, max_bs=256, req_width=6) for b in buckets}
    planner = OnlineMtpVarlenPlanner(gamma=5)
    planner.set_decode_perf_curve(curve)

    # bs=72 with very low survival -> unconstrained wants 128 (43 slots < 72),
    # tight-slot constraint must pick >= 224 (75 slots >= 72).
    low_surv = torch.full((72, 5), 0.05, dtype=torch.float32)
    dec = planner.select_budget(lagged_survival=low_surv, bucket_slots=bucket_slots)
    assert dec is not None
    assert dec.graph_num_tokens >= 224
    assert bucket_slots[dec.graph_num_tokens] >= 72


def test_online_mtp_update_runtime_skips_dp_straggler_wait():
    planner = OnlineMtpVarlenPlanner(gamma=5)
    planner.set_decode_perf_curve([(64, 9.0), (336, 13.0), (432, 15.5)])
    # Non-busiest rank (graph=336) waited for peer max=432 (forward_ms=17.5);
    # must NOT pollute forward slope!
    for _ in range(15):
        planner.update_runtime(
            num_seqs=72,
            graph_size=336,
            forward_ms=17.5,
            sampler_ms=1.8,
            dp_max_graph_tokens=432,
        )
    assert planner.current_slope_ms() == 0.0
    assert planner.current_sampler_ms(72) == pytest.approx(1.8, abs=1e-6)
    # Busiest rank (graph=432 == dp_max=432) updates slope cleanly.
    for _ in range(12):
        planner.update_runtime(
            num_seqs=84,
            graph_size=432,
            forward_ms=16.58,
            sampler_ms=2.0,
            dp_max_graph_tokens=432,
        )
    assert planner.current_slope_ms() == pytest.approx((16.58 - 15.5) / 432.0, abs=1e-5)


def test_mega_moe_decode_tile_override_and_context(monkeypatch):
    import os

    from decoupled_engine.srt.layers.moe.mega_moe import (
        _DECODE_FP8FP4_TILES_MID,
        _DECODE_FP8FP4_TILES_SMALL,
        _MEGA_MOE_TILES_ENV,
        _mega_moe_decode_tile_override,
        _megamoe_tiles,
    )

    monkeypatch.delenv(_MEGA_MOE_TILES_ENV, raising=False)
    monkeypatch.setenv("SGLANG_OPT_DEEPGEMM_MEGA_MOE_DECODE_TILES", "0")
    assert _mega_moe_decode_tile_override("fp8xfp4", 384) is None

    monkeypatch.setenv("SGLANG_OPT_DEEPGEMM_MEGA_MOE_DECODE_TILES", "1")
    assert _mega_moe_decode_tile_override("fp8xfp4", 128) == _DECODE_FP8FP4_TILES_SMALL
    assert _mega_moe_decode_tile_override("fp8xfp4", 400) == _DECODE_FP8FP4_TILES_SMALL
    assert _mega_moe_decode_tile_override("fp8xfp4", 401) == _DECODE_FP8FP4_TILES_MID
    assert _mega_moe_decode_tile_override("fp8xfp4", 768) == _DECODE_FP8FP4_TILES_MID
    assert _mega_moe_decode_tile_override("fp8xfp4", 769) is None
    assert _mega_moe_decode_tile_override("bf16xbf16", 384) is None

    # User-supplied DG_MEGA_MOE_TILES always wins.
    monkeypatch.setenv(_MEGA_MOE_TILES_ENV, "2,240,24,128,2")
    assert _mega_moe_decode_tile_override("fp8xfp4", 384) is None
    monkeypatch.delenv(_MEGA_MOE_TILES_ENV, raising=False)

    # Context manager sets and cleanly restores env var.
    assert _MEGA_MOE_TILES_ENV not in os.environ
    with _megamoe_tiles(_DECODE_FP8FP4_TILES_SMALL):
        assert os.environ[_MEGA_MOE_TILES_ENV] == _DECODE_FP8FP4_TILES_SMALL
    assert _MEGA_MOE_TILES_ENV not in os.environ


def test_mlp_sync_batch_info_spec_verify_graph_tokens_col():
    from decoupled_engine.srt.managers.scheduler_components.dp_attn import (
        MLPSyncBatchInfo,
    )

    info = MLPSyncBatchInfo(
        num_dp_ranks=2,
        tp_size=1,
        cp_size=1,
        num_tokens=72,
        num_tokens_for_logprob=72,
        can_run_decode_cuda_graph=True,
        can_run_draft_cuda_graph=True,
        can_run_prefill_cuda_graph=False,
        is_extend_in_batch=False,
        local_can_run_tbo=False,
        local_forward_mode=2,
        spec_verify_graph_tokens=384,
    )
    local_t = info._get_local_tensor(device="cpu")
    fallback_t = info._get_fallback_tensor(device="cpu")
    assert local_t.numel() == fallback_t.numel() == 13
    assert int(local_t[12]) == 384
    assert int(fallback_t[12]) == 0
    info.finalize_local()
    assert info.global_spec_verify_graph_tokens == [384]


def test_wave4_flags_default_off():
    from decoupled_engine.srt.environ import envs

    assert envs.SGLANG_OPT_DSV41_INDEXER_RAGGED_2D_PAD.default is False
    assert envs.SGLANG_OPT_DSV41_MTP_VARLEN_CONST_RESIDUAL.default is False
    assert envs.SGLANG_OPT_DSV41_MTP_VARLEN_TIGHT_SLOTS_MIN_AVG_LEN.default == pytest.approx(
        3.0
    )


def test_build_ragged_2d_maps_and_scatter_exact():
    from decoupled_engine.kernels.ops.attention.dsv4.ragged_2d_indexer import (
        build_ragged_2d_maps,
        scatter_index_q_to_2d,
    )

    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        slots, stride, heads, hdim = 6, 6, 32, 64
        # 4 live requests (mixed lengths 6, 3, 5, 1 -> sum 15) + 2 empty pad slots.
        vlens = torch.tensor([6, 3, 5, 1, 0, 0], dtype=torch.int32, device=dev)
        starts = torch.tensor([0, 6, 9, 14, 15, 15], dtype=torch.int32, device=dev)
        num_tokens = 15
        compact_lens = torch.arange(101, 101 + num_tokens, dtype=torch.int32, device=dev)

        req_to_compact, compact_to_2d, lens_2d_mqa, lens_2d_mask = (
            build_ragged_2d_maps(
                extend_seq_lens=vlens,
                extend_start_loc=starts,
                compact_seq_lens=compact_lens,
                stride=stride,
            )
        )
        assert req_to_compact.shape == (slots * stride,)
        assert compact_to_2d.shape == (num_tokens,)
        assert lens_2d_mqa.shape == (slots, stride)
        assert lens_2d_mask.shape == (slots, stride)

        # Every live compact row maps bijectively into its (b, j) slot;
        # lens_2d_mask is 0 on all pad columns; lens_2d_mqa pads trailing cols of
        # active partial requests with their last valid length (monotone for
        # DeepGEMM get_paged_mqa_logits_metadata) while empty pad slots stay 0.
        for b in range(slots):
            v = int(vlens[b])
            st = int(starts[b])
            expected_last = int(compact_lens[st + min(v, stride) - 1]) if v > 0 else 0
            for j in range(stride):
                idx2d = b * stride + j
                if j < v:
                    t = st + j
                    assert int(req_to_compact[idx2d]) == t
                    assert int(compact_to_2d[t]) == idx2d
                    assert int(lens_2d_mask[b, j]) == int(compact_lens[t])
                    assert int(lens_2d_mqa[b, j]) == int(compact_lens[t])
                else:
                    assert int(req_to_compact[idx2d]) == -1
                    assert int(lens_2d_mask[b, j]) == 0
                    assert int(lens_2d_mqa[b, j]) == expected_last
            # Every active row must be monotone non-decreasing across stride.
            row_mqa = lens_2d_mqa[b].tolist()
            assert row_mqa == sorted(row_mqa)
            assert row_mqa[-1] == expected_last

        # Scatter queries/scales/weights and verify exact round-trip gather.
        q_fp4 = torch.randint(-120, 120, (num_tokens, 1, heads, hdim), dtype=torch.int8, device=dev)
        q_sf = torch.randint(100, 150, (num_tokens, 1, heads), dtype=torch.int32, device=dev)
        weights = torch.randn((num_tokens, heads), dtype=torch.bfloat16, device=dev)
        q_fp4_2d, q_sf_2d, weights_2d = scatter_index_q_to_2d(
            q_fp4=q_fp4,
            q_sf=q_sf,
            weights=weights,
            req_to_compact=req_to_compact,
            slots=slots,
            stride=stride,
        )
        assert q_fp4_2d.shape == (slots, stride, heads, hdim)
        assert q_sf_2d.shape == (slots, stride, heads)
        assert weights_2d.shape == (slots * stride, heads)
        assert torch.equal(
            q_fp4_2d.reshape(slots * stride, heads, hdim).index_select(0, compact_to_2d),
            q_fp4.squeeze(1),
        )
        assert torch.equal(
            q_sf_2d.reshape(slots * stride, heads).index_select(0, compact_to_2d),
            q_sf.squeeze(1),
        )
        assert torch.equal(weights_2d.index_select(0, compact_to_2d), weights)
        # Empty pad slots must be strictly zeroed.
        assert torch.all(q_fp4_2d[4:] == 0)
        assert torch.all(q_sf_2d[4:] == 0)
        assert torch.all(weights_2d[4 * stride :] == 0)


def test_ragged_2d_indexer_plan_copy_inplace():
    from decoupled_engine.srt.layers.attention.dsv4.metadata import Ragged2DIndexerPlan

    def _make(val: int) -> Ragged2DIndexerPlan:
        return Ragged2DIndexerPlan(
            slots=4,
            stride=6,
            req_to_compact=torch.full((24,), val, dtype=torch.int32),
            compact_to_2d=torch.full((12,), val, dtype=torch.int64),
            lens_2d_mqa=torch.full((4, 6), val, dtype=torch.int32),
            lens_2d_mask=torch.full((4, 6), val, dtype=torch.int32),
            page_table_req=torch.full((4, 8), val, dtype=torch.int32),
            page_table_flat=torch.full((24, 8), val, dtype=torch.int32),
        )

    dst = _make(1)
    src = _make(7)
    dst_ptrs = (
        dst.req_to_compact.data_ptr(),
        dst.compact_to_2d.data_ptr(),
        dst.lens_2d_mqa.data_ptr(),
        dst.lens_2d_mask.data_ptr(),
        dst.page_table_req.data_ptr(),
        dst.page_table_flat.data_ptr(),
    )
    dst.copy_(src)
    assert (
        dst.req_to_compact.data_ptr(),
        dst.compact_to_2d.data_ptr(),
        dst.lens_2d_mqa.data_ptr(),
        dst.lens_2d_mask.data_ptr(),
        dst.page_table_req.data_ptr(),
        dst.page_table_flat.data_ptr(),
    ) == dst_ptrs
    assert torch.all(dst.lens_2d_mqa == 7)
    assert torch.all(dst.lens_2d_mask == 7)
    assert torch.all(dst.page_table_flat == 7)


def test_online_mtp_const_residual_avoids_128k_overclipping():
    # At 128K context, constant per-request KV cost (+3.5ms) should NOT add a
    # linear per-token slope penalty that over-clips high-confidence drafts.
    curve = [(432, 15.0), (496, 16.5), (576, 18.5)]
    linear = OnlineMtpVarlenPlanner(gamma=5, use_const_residual=False)
    const = OnlineMtpVarlenPlanner(gamma=5, use_const_residual=True)
    linear.set_decode_perf_curve(curve)
    const.set_decode_perf_curve(curve)
    for _ in range(15):
        linear.update_runtime(num_seqs=100, graph_size=432, forward_ms=18.5, sampler_ms=2.0)
        const.update_runtime(num_seqs=100, graph_size=432, forward_ms=18.5, sampler_ms=2.0)

    assert const.current_context_offset_ms(100) == pytest.approx(3.5, abs=1e-5)
    # High-confidence survival: 100 reqs with ~0.86 survival at pos 1..5.
    surv = torch.tensor([[0.95, 0.90, 0.85, 0.78, 0.65]], dtype=torch.float32).repeat(100, 1)
    d_lin = linear.select_budget(lagged_survival=surv)
    d_const = const.select_budget(lagged_survival=surv)
    assert d_lin is not None and d_const is not None
    assert d_const.graph_num_tokens >= d_lin.graph_num_tokens
    assert d_const.graph_num_tokens >= 496


def test_tight_ragged_capture_slots_min_avg_len_3_5():
    from decoupled_engine.srt.speculative.dspark_components.online_mtp_varlen import (
        tight_ragged_capture_slots,
    )

    assert tight_ragged_capture_slots(480, max_bs=160, req_width=6, min_avg_len=3.0) == 160
    assert tight_ragged_capture_slots(480, max_bs=160, req_width=6, min_avg_len=3.5) == 138
    assert tight_ragged_capture_slots(560, max_bs=160, req_width=6, min_avg_len=3.5) == 160


def test_scatter_compact_to_strided_extend_start_loc_parity():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for Triton scatter_compact_to_strided_into")
    from decoupled_engine.kernels.ops.speculative.dspark.dspark_verify_window import (
        scatter_compact_to_strided_into,
    )

    device = "cuda"
    vlens = torch.tensor([6, 2, 5, 1, 4], dtype=torch.int32, device=device)
    starts = torch.cumsum(vlens, dim=0, dtype=torch.int32) - vlens
    total_q = int(vlens.sum().item())
    stride, dim = 6, 128
    compact = torch.randn((total_q, dim), dtype=torch.bfloat16, device=device)
    out_ref = torch.empty((vlens.numel() * stride, dim), dtype=torch.bfloat16, device=device)
    out_fast = torch.empty_like(out_ref)
    scatter_compact_to_strided_into(
        compact=compact, verify_lens=vlens, out=out_ref, stride=stride, fill_value=0.0
    )
    scatter_compact_to_strided_into(
        compact=compact,
        verify_lens=vlens,
        out=out_fast,
        stride=stride,
        fill_value=0.0,
        extend_start_loc=starts,
    )
    assert torch.equal(out_ref, out_fast)


def test_wave5_flags_default_off():
    from decoupled_engine.srt.environ import envs

    assert envs.SGLANG_OPT_DSV41_MTP_VARLEN_MIN_ESTIMATOR.default is False
    assert envs.SGLANG_OPT_DSV41_FAST_RAGGED_VERIFY_PREP.default is False
    assert envs.SGLANG_OPT_FAST_PULL_READ_PLAN.default is False
    assert envs.SGLANG_OPT_FAST_OUTPUT_STREAMER.default is False


def test_fast_pull_read_plan_exact_parity(monkeypatch):
    from decoupled_engine.srt.disaggregation.pull import protocol as wire
    from decoupled_engine.srt.disaggregation.pull.read_engine import MooncakeReadEngine

    local = wire.PoolRegion(
        ptrs=[0x1000_0000, 0x2000_0000, 0x3000_0000, 0x4000_0000],
        page_nbytes=[65536, 0, 4096, 16384],
    )
    remote = wire.PoolRegion(
        ptrs=[0x9000_0000, 0xA000_0000, 0xB000_0000, 0xC000_0000],
        page_nbytes=[65536, 0, 4096, 16384],
    )
    # Mix of contiguous runs and non-contiguous gaps.
    r_pages = [0, 1, 2, 7, 8, 12, 13, 14, 15, 30]
    l_pages = [10, 11, 12, 20, 21, 5, 6, 7, 8, 99]

    monkeypatch.setenv("SGLANG_OPT_FAST_PULL_READ_PLAN", "0")
    lp_ref, rp_ref, ln_ref = wire.build_page_read_plan(
        local=local, remote=remote, local_pages=l_pages, remote_pages=r_pages
    )
    # Filter zero-length descriptors from reference (what MooncakeReadEngine.batch_read drops).
    keep = [i for i, n in enumerate(ln_ref) if n != 0]
    ref_filtered = (
        [lp_ref[i] for i in keep],
        [rp_ref[i] for i in keep],
        [ln_ref[i] for i in keep],
    )

    monkeypatch.setenv("SGLANG_OPT_FAST_PULL_READ_PLAN", "1")
    lp_fast, rp_fast, ln_fast = wire.build_page_read_plan(
        local=local, remote=remote, local_pages=l_pages, remote_pages=r_pages
    )
    assert (lp_fast, rp_fast, ln_fast) == ref_filtered
    assert 0 not in ln_fast

    # Verify single-page and empty cases.
    assert wire.build_page_read_plan(
        local=local, remote=remote, local_pages=[5], remote_pages=[3]
    ) == (
        [0x1000_0000 + 5 * 65536, 0x3000_0000 + 5 * 4096, 0x4000_0000 + 5 * 16384],
        [0x9000_0000 + 3 * 65536, 0xB000_0000 + 3 * 4096, 0xC000_0000 + 3 * 16384],
        [65536, 4096, 16384],
    )
    assert wire.build_page_read_plan(
        local=local, remote=remote, local_pages=[], remote_pages=[]
    ) == ([], [], [])

    # Verify mismatch error still raised.
    bad_remote = wire.PoolRegion(ptrs=remote.ptrs, page_nbytes=[65536, 0, 8192, 16384])
    with pytest.raises(wire.ProtocolError):
        wire.build_page_read_plan(
            local=local, remote=bad_remote, local_pages=l_pages, remote_pages=r_pages
        )

    # Verify MooncakeReadEngine.batch_read fast path passes identical descriptors.
    seen = []

    class _FakeTE:
        def batch_transfer_sync_read(self, sess, lp, rp, ln):
            seen.append((sess, lp, rp, ln))
            return 0

    eng = MooncakeReadEngine(te=_FakeTE())
    assert eng.batch_read("s0", lp_ref, rp_ref, ln_ref) == 0
    assert eng.batch_read("s0", lp_fast, rp_fast, ln_fast) == 0
    assert seen[0] == seen[1]


def test_online_mtp_min_estimator_rejects_barrier_spin():
    # Pure GPU draft+accept is 1.5ms, but EP24 MegaMoE L0 barrier spin adds
    # +4..+7ms on ~60% of steps. Low-quantile mode should recover ~1.5ms while
    # legacy median gets inflated to ~6ms.
    curve = [(384, 14.0), (448, 15.5), (512, 17.0), (576, 18.8)]
    med = OnlineMtpVarlenPlanner(gamma=5, use_const_residual=True, use_min_estimator=False)
    low = OnlineMtpVarlenPlanner(gamma=5, use_const_residual=True, use_min_estimator=True)
    med.set_decode_perf_curve(curve)
    low.set_decode_perf_curve(curve)
    noisy_samplers = [1.5, 6.2, 5.8, 1.6, 7.1, 6.5, 1.5, 5.9, 6.8, 1.4, 6.1, 7.0] * 3
    for s_ms in noisy_samplers:
        med.update_runtime(num_seqs=100, graph_size=448, forward_ms=16.0, sampler_ms=s_ms)
        low.update_runtime(num_seqs=100, graph_size=448, forward_ms=16.0, sampler_ms=s_ms)
    assert med.current_sampler_ms(100) > 5.0
    assert low.current_sampler_ms(100) <= 1.7


def test_schedule_verify_lens_and_qo_triton_bit_exact():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for fused schedule_verify_lens_and_qo_triton")
    from decoupled_engine.kernels.ops.speculative.dspark.dspark_schedule import (
        schedule_verify_lens_and_qo_triton,
        schedule_verify_lens_topk,
    )
    from decoupled_engine.srt.speculative.dspark_components.dspark_planner import (
        DSparkScheduleConfig,
    )

    device = "cuda"
    cfg = DSparkScheduleConfig(
        gamma=5, min_verify_len=1, max_verify_len=6, survival_eps=1e-4
    )
    torch.manual_seed(42)
    for bs in (1, 16, 65, 101, 160, 256):
        conf = torch.rand((bs, 5), dtype=torch.float32, device=device)
        # Inject exact ties, zeros, -0.0, and NaNs to stress tie-break & edge cases.
        if bs >= 16:
            conf[0, :] = 0.5
            conf[1, :] = 0.5
            conf[2, 2] = -0.0
            conf[3, 1] = 0.0
            conf[4, 3] = float("nan")
        for budget in (0, 1, bs, bs * 2, bs * 5 - 3, bs * 5, bs * 6):
            ref_vl = schedule_verify_lens_topk(
                confidence=conf, budget=budget, cfg=cfg
            ).to(torch.int32)
            ref_qo = torch.zeros(bs + 1, dtype=torch.int32, device=device)
            ref_qo[1:] = torch.cumsum(ref_vl, dim=0, dtype=torch.int32)
            out = schedule_verify_lens_and_qo_triton(
                confidence=conf, budget=budget, cfg=cfg
            )
            assert out is not None
            vl, qo = out
            assert torch.equal(vl, ref_vl), f"vl mismatch bs={bs} budget={budget}"
            assert torch.equal(qo, ref_qo), f"qo mismatch bs={bs} budget={budget}"
