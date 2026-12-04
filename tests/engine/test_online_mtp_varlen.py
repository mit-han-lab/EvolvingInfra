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
