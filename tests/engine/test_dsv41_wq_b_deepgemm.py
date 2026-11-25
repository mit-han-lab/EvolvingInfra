# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""DeepSeek-V4.1's wq_b on DeepGEMM (SGLANG_OPT_DSV41_WQ_B_DEEPGEMM): at the row counts of its measured
table, the q-norm hands wq_b an MXFP8 pair with DeepGEMM-packed UE8M0 scales and Fp8LinearMethod runs
DeepGEMM; every other row count keeps FlashInfer's 128x4 input.

CPU: the table, and which input the q-norm makes. GPU (Blackwell): the DeepGEMM-layout epilogue writes the
same values and scale bytes as FlashInfer's, and wq_b gives the same output from either input. Needs the
engine and torch."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")
v4 = pytest.importorskip("decoupled_engine.srt.models.deepseek_v4")
from decoupled_engine.srt.layers.quantization.fp8_utils import Mxfp8DenseGemmBackend  # noqa: E402
from decoupled_engine.srt.layers.quantization.mxfp8_input import Mxfp8SwizzledInput  # noqa: E402

Q_ROWS, INDEX_ROWS = 64 * 512, 32 * 128  # V4.1-Flash: wq_b, and wq_b with the indexer's query rows
K = 1280  # q_lora


def test_deepgemm_runs_only_the_shapes_measured_faster():
    for width in (Q_ROWS, Q_ROWS + INDEX_ROWS):
        assert v4.wq_b_deepgemm_rows(6 * 44, width), "tier 44: DeepGEMM is ~3.7-4 us faster in the engine"
        assert v4.wq_b_deepgemm_rows(6 * 72, width), "tier 72: DeepGEMM is ~0.9-1.5 us faster"
        assert not v4.wq_b_deepgemm_rows(6 * 40, width), "tier 40: within 0.3 us, FlashInfer kept"
        assert not v4.wq_b_deepgemm_rows(2048, width), "prefill rows: FlashInfer"
        assert not v4.wq_b_deepgemm_rows(6 * 44 + 1, width), "not a graph tier's row count"
    # Per width: at tier 30 only the wider GEMM gains (1.4 us); at tier 80 only the narrower one.
    assert v4.wq_b_deepgemm_rows(6 * 30, Q_ROWS + INDEX_ROWS) and not v4.wq_b_deepgemm_rows(6 * 30, Q_ROWS)
    assert v4.wq_b_deepgemm_rows(6 * 80, Q_ROWS) and not v4.wq_b_deepgemm_rows(6 * 80, Q_ROWS + INDEX_ROWS)
    assert not v4.wq_b_deepgemm_rows(6 * 44, 16384), "an unmeasured width keeps FlashInfer"


def test_the_tiers_every_two_sequences_follow_the_bucket():
    # The decode graph tiers every 2 sequences up to 64: past FlashInfer's 256-row bucket (tiers 46-62)
    # DeepGEMM, as at the profiled tiers around them; tier 42 (252 rows) stays in the bucket.
    for width in (Q_ROWS, Q_ROWS + INDEX_ROWS):
        for tier in (46, 50, 54, 58, 62):
            assert v4.wq_b_deepgemm_rows(6 * tier, width), f"tier {tier}"
        assert not v4.wq_b_deepgemm_rows(6 * 42, width), "tier 42: 252 rows, FlashInfer's fast bucket"


@pytest.fixture
def q_norm_env(monkeypatch):
    """A Blackwell CUDA deployment, with the fused norm stubbed: records which scale layout it was asked for."""
    rms = pytest.importorskip("decoupled_engine.kernels.ops.layernorm.rmsnorm_mxfp8")
    runtime_context = pytest.importorskip("decoupled_engine.srt.runtime_context")
    calls = []

    def fake_rmsnorm_mxfp8(x, weight, eps, deepgemm_scales=False):
        calls.append(deepgemm_scales)
        m, k = x.shape
        if deepgemm_scales:
            scale = torch.zeros(m, k // 128, dtype=torch.int32)
        else:
            scale = torch.zeros(m * k // 32, dtype=torch.uint8)
        return x.clone(), x.to(torch.float8_e4m3fn), scale

    monkeypatch.setattr(rms, "rmsnorm_mxfp8", fake_rmsnorm_mxfp8)
    monkeypatch.setattr(v4, "_is_cuda", True)
    monkeypatch.setattr(v4, "_is_hip", False)
    monkeypatch.setattr(v4, "get_platform", lambda: SimpleNamespace(is_blackwell=True))
    monkeypatch.setattr(
        runtime_context,
        "get_exec",
        lambda: SimpleNamespace(deterministic=SimpleNamespace(enable_deterministic_inference=False)),
    )
    return calls


def _attention(deepgemm_input, width=Q_ROWS):
    # A block-FP8 checkpoint served as MXFP8 on FlashInfer CuTe-DSL, as the V4.1 checkpoint is.
    method = SimpleNamespace(mxfp8_dense_backend=Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL, use_mxfp8=False)
    wq_b = SimpleNamespace(
        quant_method=method,
        deepgemm_mxfp8_input=deepgemm_input,
        block_fp8_mxfp8_ready=True,
        weight=torch.empty(width, 1, dtype=torch.float8_e4m3fn),
    )
    q_norm = SimpleNamespace(weight=torch.ones(K, dtype=torch.bfloat16), variance_epsilon=1e-6)
    return SimpleNamespace(wq_b=wq_b, is_dsv41=True, q_norm=q_norm)


@pytest.mark.parametrize("width", [Q_ROWS, Q_ROWS + INDEX_ROWS])
def test_the_q_norm_hands_wq_b_a_deepgemm_pair_at_its_rows(q_norm_env, width):
    q = torch.randn(6 * 44, K, dtype=torch.bfloat16)
    normed, q_for_wqb = v4.MQALayer._normalize_q_lora(_attention(True, width), q)
    assert isinstance(q_for_wqb, tuple) and not isinstance(q_for_wqb, Mxfp8SwizzledInput)
    # Fp8LinearMethod.apply routes an (fp8, int32 scale) pair to DeepGEMM.
    assert q_for_wqb[0].dtype == torch.float8_e4m3fn and q_for_wqb[1].dtype == torch.int32
    assert normed.dtype == torch.bfloat16 and q_norm_env == [True]


def test_flashinfer_rows_and_unprepared_layers_keep_the_swizzled_input(q_norm_env):
    for attention, rows in ((_attention(True), 6 * 40), (_attention(True), 2048), (_attention(False), 6 * 44)):
        _, q_for_wqb = v4.MQALayer._normalize_q_lora(attention, torch.randn(rows, K, dtype=torch.bfloat16))
        assert isinstance(q_for_wqb, Mxfp8SwizzledInput), rows
    assert q_norm_env == [False, False, False]


def _blackwell():
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10


@pytest.mark.skipif(not _blackwell(), reason="the fused MXFP8 norm and both GEMMs need a Blackwell GPU")
@pytest.mark.parametrize("rows", [6, 192, 240, 291, 1000])
def test_the_deepgemm_epilogue_writes_the_swizzled_bytes(rows):
    from decoupled_engine.kernels.ops.layernorm.rmsnorm_mxfp8 import rmsnorm_mxfp8
    from decoupled_engine.srt.layers.quantization.fp8_utils import (
        _get_mn_major_tma_aligned_packed_ue8m0_tensor_torch_impl as pack_ue8m0,
    )

    torch.manual_seed(rows)
    x = torch.randn(rows, K, device="cuda", dtype=torch.bfloat16) * 3
    weight = torch.randn(K, device="cuda", dtype=torch.bfloat16)
    y, q, s = rmsnorm_mxfp8(x, weight, 1e-6)
    y_dg, q_dg, s_dg = rmsnorm_mxfp8(x, weight, 1e-6, deepgemm_scales=True)
    assert torch.equal(y, y_dg) and torch.equal(q.view(torch.uint8), q_dg.view(torch.uint8))
    # FlashInfer's 128x4 swizzle back to UE8M0 bytes [rows, groups], then DeepGEMM's packing of them.
    groups = K // 32
    r = torch.arange(rows, device="cuda").view(-1, 1)
    g = torch.arange(groups, device="cuda").view(1, -1)
    off = (r // 128) * ((groups + 3) // 4 * 512) + (g // 4) * 512 + ((r % 32) * 4 + (r // 32) % 4) * 4 + g % 4
    want = pack_ue8m0((s[off].to(torch.int32) << 23).view(torch.float32))
    assert s_dg.dtype == torch.int32 and s_dg.shape == want.shape and s_dg.stride() == want.stride()
    assert torch.equal(s_dg, want)


@pytest.mark.skipif(not _blackwell(), reason="the fused MXFP8 norm and both GEMMs need a Blackwell GPU")
@pytest.mark.parametrize("width", [Q_ROWS, Q_ROWS + INDEX_ROWS])
def test_wq_b_gives_the_same_output_from_either_input(monkeypatch, width):
    from decoupled_engine.kernels.ops.layernorm.rmsnorm_mxfp8 import rmsnorm_mxfp8
    from decoupled_engine.srt.layers.linear import ReplicatedLinear
    from decoupled_engine.srt.layers.quantization import fp8_utils
    from decoupled_engine.srt.layers.quantization.fp8 import Fp8Config

    # What the V4.1 model override resolves --fp8-gemm-backend=auto to on SM100.
    monkeypatch.setattr(
        fp8_utils, "FP8_GEMM_RUNNER_BACKEND", fp8_utils.Fp8GemmRunnerBackend("flashinfer_cutedsl")
    )
    torch.manual_seed(0)
    # The V4.1 checkpoint: FP8 weights with power-of-two scales per 32 x 32 block.
    config = Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[32, 32], scale_fmt="ue8m0")
    layer = ReplicatedLinear(K, width, bias=False, quant_config=config, params_dtype=torch.bfloat16).cuda()
    layer.weight.data.copy_((torch.randn(width, K, device="cuda") * 4).to(torch.float8_e4m3fn))
    layer.weight_scale_inv.data.copy_(
        torch.exp2(torch.randint(-12, -6, (width // 32, K // 32), device="cuda").float())
    )
    layer.deepgemm_mxfp8_input = True  # as MQALayer asks with the switch on
    layer.quant_method.process_weights_after_loading(layer)
    assert layer.deepgemm_mxfp8_input, "wq_b kept its DeepGEMM-packed weight scales"

    norm_weight = torch.randn(K, device="cuda", dtype=torch.bfloat16)
    for rows in (6, 180, 192, 240, 264, 288, 432, 528):
        q_lora = torch.randn(rows, K, device="cuda", dtype=torch.bfloat16)
        _, q, s = rmsnorm_mxfp8(q_lora, norm_weight, 1e-6)
        _, q_dg, s_dg = rmsnorm_mxfp8(q_lora, norm_weight, 1e-6, deepgemm_scales=True)
        out, _ = layer(Mxfp8SwizzledInput(q, s))
        out_dg, _ = layer((q_dg, s_dg))
        assert torch.equal(out, out_dg), (
            f"{rows} rows: FlashInfer and DeepGEMM differ by up to {(out.float() - out_dg.float()).abs().max().item()}"
        )
