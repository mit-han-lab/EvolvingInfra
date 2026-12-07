# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Unit tests for Wave 1 large-batch decode DeepInfer ports."""

import contextlib
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

from decoupled_engine.kernels.ops.attention.dsv4.attn_metadata_kernels import (  # noqa: E402
    ExpandPrefillCausally,
)
from decoupled_engine.srt.environ import envs  # noqa: E402
from decoupled_engine.srt.layers.deep_gemm_wrapper import (  # noqa: E402
    entrypoint as dg_entrypoint,
)
from decoupled_engine.srt.managers.scheduler_components.finish_release_queue import (  # noqa: E402
    BACKLOG_PASSES,
    FinishReleaseQueue,
)


def test_wave1_decode_flags_default_off():
    assert envs.SGLANG_OPT_DEEPGEMM_COMPILED_DIMS_NK.default is False
    assert envs.SGLANG_OPT_DSV41_DECODE_ALL_M_DEEPGEMM.default is False
    assert envs.SGLANG_OPT_DSV41_MHC_SINGLE_PASS_TF32.default is False
    assert envs.SGLANG_OPT_DSV41_INDEXER_RAGGED_1D.default is False
    assert envs.SGLANG_OPT_FINISH_RELEASE_MAX_PER_PASS.default == 0
    assert envs.SGLANG_OPT_DSV41_FINE_DECODE_BS_STEP.default == 0


def test_fine_decode_bs_step_buckets(monkeypatch):
    from decoupled_engine.srt.arg_groups.cuda_graph_hook import (
        generate_decode_cuda_graph_batch_sizes,
    )

    fake_args = SimpleNamespace(
        disable_cuda_graph_padding=False,
        speculative_algorithm="DSPARK",
    )
    monkeypatch.setenv("SGLANG_OPT_DSV41_FINE_DECODE_BS_STEP", "0")
    default_bs = generate_decode_cuda_graph_batch_sizes(fake_args, max_bs=256)
    assert 64 in default_bs and 72 in default_bs
    assert 66 not in default_bs and 68 not in default_bs

    monkeypatch.setenv("SGLANG_OPT_DSV41_FINE_DECODE_BS_STEP", "4")
    step4_bs = generate_decode_cuda_graph_batch_sizes(fake_args, max_bs=256)
    assert 68 in step4_bs and 72 in step4_bs and 100 in step4_bs and 160 in step4_bs
    assert 66 not in step4_bs and 168 in step4_bs and step4_bs[-1] == 256
    assert step4_bs == sorted(set(step4_bs))

    monkeypatch.setenv("SGLANG_OPT_DSV41_FINE_DECODE_BS_STEP", "2")
    step2_bs = generate_decode_cuda_graph_batch_sizes(fake_args, max_bs=256)
    assert 66 in step2_bs and 68 in step2_bs and 94 in step2_bs and 160 in step2_bs
    assert 168 in step2_bs and step2_bs[-1] == 256
    assert step2_bs == sorted(set(step2_bs))


def test_deepgemm_compiled_dims_nk_forwarding(monkeypatch):
    seen = []

    def fake_fp8_fp4_gemm_nt(a, b, out, **kwargs):
        seen.append(dict(kwargs))

    monkeypatch.setattr(
        dg_entrypoint,
        "deep_gemm",
        SimpleNamespace(fp8_fp4_gemm_nt=fake_fp8_fp4_gemm_nt),
        raising=False,
    )
    monkeypatch.setattr(
        dg_entrypoint.compile_utils,
        "deep_gemm_execution_hook",
        lambda *args, **kwargs: contextlib.nullcontext(),
    )
    a = (torch.empty((64, 128), dtype=torch.uint8), torch.empty((64, 1), dtype=torch.int32))
    b = (torch.empty((128, 128), dtype=torch.uint8), torch.empty((128, 1), dtype=torch.int32))
    out = torch.empty((64, 128), dtype=torch.bfloat16)

    monkeypatch.setenv("SGLANG_OPT_DEEPGEMM_COMPILED_DIMS_NK", "0")
    dg_entrypoint.gemm_nt_mxfp8_f8f8bf16(a, b, out)
    assert "compiled_dims" not in seen[-1]

    monkeypatch.setenv("SGLANG_OPT_DEEPGEMM_COMPILED_DIMS_NK", "1")
    dg_entrypoint.gemm_nt_mxfp8_f8f8bf16(a, b, out)
    assert seen[-1].get("compiled_dims") == "nk"


def test_wq_b_decode_all_m_deepgemm(monkeypatch):
    from decoupled_engine.srt.models.deepseek_v4 import wq_b_deepgemm_rows

    monkeypatch.setenv("SGLANG_OPT_DSV41_DECODE_ALL_M_DEEPGEMM", "0")
    monkeypatch.setenv("SGLANG_OPT_DSV41_HIGH_M_DEEPGEMM", "0")
    assert wq_b_deepgemm_rows(64, 32768) is False
    assert wq_b_deepgemm_rows(480, 36864) is False
    assert wq_b_deepgemm_rows(192, 16384) is False

    monkeypatch.setenv("SGLANG_OPT_DSV41_DECODE_ALL_M_DEEPGEMM", "1")
    for width in (16384, 32768, 36864):
        assert wq_b_deepgemm_rows(32, width) is False  # M=32 stays on FlashInfer
        assert wq_b_deepgemm_rows(64, width) is True
        assert wq_b_deepgemm_rows(192, width) is True
        assert wq_b_deepgemm_rows(480, width) is True
        assert wq_b_deepgemm_rows(1024, width) is True
        assert wq_b_deepgemm_rows(3072, width) is True
        assert wq_b_deepgemm_rows(3073, width) is False  # prefill stays on FlashInfer
    assert wq_b_deepgemm_rows(256, 5120) is False


def test_finish_release_queue_bounded_backlog_and_preserves_l2_callbacks():
    released_reqs = []

    class FakeAllocator:
        def free_group_begin(self):
            pass

        def free_group_end(self):
            pass

    def fake_req(req_id, tokens):
        return SimpleNamespace(
            rid=req_id,
            decode_radix_cache_frozen_prompt_len=tokens,
            kv=SimpleNamespace(cache_protected_len=0),
            session=None,
        )

    def fake_release(req, tree_cache, checkpoint=True):
        released_reqs.append((req.rid, checkpoint))

    # Build heavy backlog exceeding BACKLOG_PASSES * tokens_per_pass (16 * 131072).
    q = FinishReleaseQueue(
        tree_cache=object(),
        allocator=FakeAllocator(),
        tokens_per_pass=131072,
        release=fake_release,
        max_per_pass=1,
    )
    q.enabled = True
    q.max_hold = 2
    n_reqs = BACKLOG_PASSES + 4  # 20 finished 131K requests
    for i in range(n_reqs):
        assert q.defer(fake_req(f"r{i}", 131072), checkpoint=True) is True

    # Under max_per_pass=1, over-backlog drains smoothly (at most 2 reqs/pass),
    # NOT all 20 synchronously!
    r1 = q.release()
    assert r1 == 2
    assert len(q) == n_reqs - 2

    # When not over backlog and overdue_only=True, releases at most 1 req/pass.
    q2 = FinishReleaseQueue(
        tree_cache=object(),
        allocator=FakeAllocator(),
        tokens_per_pass=131072,
        release=fake_release,
        max_per_pass=2,
    )
    q2.enabled = True
    q2.max_hold = 0
    for i in range(5):
        q2.defer(fake_req(f"o{i}", 32768), checkpoint=True)
    # First overdue pass releases at most 1 req.
    assert q2.release(overdue_only=True) == 1
    # Budget probe (may_continue=False) caps normal pass to 1 req as well.
    assert q2.release(overdue_only=False, may_continue=lambda: False) == 1
    # Drain remaining requests across subsequent passes: every request runs checkpoint=True.
    while len(q2) > 0:
        q2.release()
    overdue_released = [item for item in released_reqs if item[0].startswith("o")]
    assert overdue_released == [(f"o{i}", True) for i in range(5)]


def test_expand_prefill_causally_slot_indices_distinct_padding():
    req_pool = torch.tensor([10, 20, 30], dtype=torch.int32)
    seq_lens = torch.tensor([100, 200, 300], dtype=torch.int32)
    extend_lens = torch.tensor([2, 3, 1], dtype=torch.int32)
    start_locs = torch.tensor([0, 2, 5], dtype=torch.int32)

    # Path 1: extend_start_loc tensor path with trailing padding.
    res = ExpandPrefillCausally.torch(
        req_pool_indices=req_pool,
        seq_lens=seq_lens,
        extend_seq_lens=extend_lens,
        extend_start_loc=start_locs,
        seq_lens_cpu=None,
        extend_seq_lens_cpu=None,
        num_tokens=6,
        padded_num_tokens=9,
    )
    assert res.req_slot_indices_repeated is not None
    assert res.req_slot_indices_repeated.tolist() == [0, 0, 1, 1, 1, 2, 3, 3, 3]
    assert res.seq_lens_casual.tolist() == [99, 100, 198, 199, 200, 300, 1, 1, 1]

    # Path 2: CPU list path with trailing padding.
    res_cpu = ExpandPrefillCausally.torch(
        req_pool_indices=req_pool,
        seq_lens=seq_lens,
        extend_seq_lens=extend_lens,
        extend_start_loc=None,
        seq_lens_cpu=[100, 200, 300],
        extend_seq_lens_cpu=[2, 3, 1],
        num_tokens=6,
        padded_num_tokens=9,
    )
    assert res_cpu.req_slot_indices_repeated is not None
    assert res_cpu.req_slot_indices_repeated.tolist() == [0, 0, 1, 1, 1, 2, 3, 3, 3]


def test_deepgemm_mxfp8_precompile_hook_and_executor(monkeypatch):
    from decoupled_engine.srt.layers.deep_gemm_wrapper import (
        compile_utils as dg_compile,
    )

    # 1. Verify gemm_nt_mxfp8_f8f8bf16 passes GEMM_NT_MXFP8_F8F8BF16 to the hook.
    hook_calls = []

    def fake_hook(m, n, k, num_groups, kernel_type):
        hook_calls.append((m, n, k, num_groups, kernel_type))
        return contextlib.nullcontext()

    monkeypatch.setattr(dg_entrypoint.compile_utils, "deep_gemm_execution_hook", fake_hook)
    monkeypatch.setattr(
        dg_entrypoint,
        "deep_gemm",
        SimpleNamespace(fp8_fp4_gemm_nt=lambda *a, **kw: None),
        raising=False,
    )
    a = (torch.empty((64, 512), dtype=torch.uint8), torch.empty((64, 4), dtype=torch.int32))
    b = (torch.empty((256, 512), dtype=torch.uint8), torch.empty((256, 4), dtype=torch.int32))
    out = torch.empty((64, 256), dtype=torch.bfloat16)
    dg_entrypoint.gemm_nt_mxfp8_f8f8bf16(a, b, out)
    assert hook_calls == [
        (64, 256, 512, 1, dg_compile.DeepGemmKernelType.GEMM_NT_MXFP8_F8F8BF16)
    ]

    # 2. Verify _MXFP8WarmupExecutor uses 1D-1D block-32 scales and forwards compiled_dims="nk".
    exec_calls = []

    def fake_fp8_fp4_gemm_nt(lhs, rhs, out_buf, **kwargs):
        exec_calls.append(
            (tuple(lhs[0].shape), tuple(lhs[1].shape), lhs[1].dtype,
             tuple(rhs[0].shape), tuple(rhs[1].shape), rhs[1].dtype,
             tuple(out_buf.shape), dict(kwargs))
        )

    real_empty = torch.empty

    def cpu_empty_token_fp8(size, block_size=128):
        *dims, k = size
        return (
            real_empty(size, dtype=torch.float8_e4m3fn),
            torch.ones((*dims, (k + block_size - 1) // block_size), dtype=torch.float32),
        )

    def cpu_empty(*args, **kwargs):
        kwargs.pop("device", None)
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(dg_compile, "_empty_token_fp8", cpu_empty_token_fp8)
    monkeypatch.setattr(dg_compile.torch, "empty", cpu_empty)
    monkeypatch.setattr(
        dg_compile,
        "deep_gemm",
        SimpleNamespace(fp8_fp4_gemm_nt=fake_fp8_fp4_gemm_nt),
        raising=False,
    )

    monkeypatch.setenv("SGLANG_OPT_DEEPGEMM_COMPILED_DIMS_NK", "1")
    ex_nk = dg_compile._BaseWarmupExecutor.create(
        dg_compile.DeepGemmKernelType.GEMM_NT_MXFP8_F8F8BF16,
        max_m=128,
        n=256,
        k=512,
        num_groups=1,
    )
    ex_nk.execute(96)
    assert exec_calls[-1] == (
        (96, 512),
        (96, 16),
        torch.float32,
        (256, 512),
        (256, 16),
        torch.float32,
        (96, 256),
        {
            "recipe_a": (1, 32),
            "recipe_b": (1, 32),
            "disable_ue8m0_cast": False,
            "compiled_dims": "nk",
        },
    )

    monkeypatch.setenv("SGLANG_OPT_DEEPGEMM_COMPILED_DIMS_NK", "0")
    ex_plain = dg_compile._BaseWarmupExecutor.create(
        dg_compile.DeepGemmKernelType.GEMM_NT_MXFP8_F8F8BF16,
        max_m=128,
        n=256,
        k=512,
        num_groups=1,
    )
    ex_plain.execute(64)
    assert "compiled_dims" not in exec_calls[-1][-1]
    assert exec_calls[-1][-1]["recipe_a"] == (1, 32)
    assert exec_calls[-1][-1]["recipe_b"] == (1, 32)
    assert exec_calls[-1][-1]["disable_ue8m0_cast"] is False

    # 3. Verify get_memory_requirement accounts for 1D-1D per-row RHS scales.
    mem_mxfp8 = dg_compile._BaseWarmupExecutor.get_memory_requirement(
        dg_compile.DeepGemmKernelType.GEMM_NT_MXFP8_F8F8BF16,
        max_m=16384,
        n=5120,
        k=15360,
        num_groups=1,
    )
    mem_b32 = dg_compile._BaseWarmupExecutor.get_memory_requirement(
        dg_compile.DeepGemmKernelType.GEMM_NT_F8F8BF16_BLOCK32,
        max_m=16384,
        n=5120,
        k=15360,
        num_groups=1,
    )
    assert mem_mxfp8 > mem_b32 > 0.0


def test_dspark_prewarm_commit_kv_proj(monkeypatch):
    from decoupled_engine.srt.speculative.dspark_components import (
        dspark_worker_v2 as dw_mod,
    )

    called = []
    fake_pool = object()

    class FakeDraftModel:
        def __init__(self):
            self.stages = [SimpleNamespace(main_proj=SimpleNamespace(input_size=15360))]

        def project_commit_kv(self, *, main_hidden, pool):
            called.append((tuple(main_hidden.shape), main_hidden.dtype, pool is fake_pool))
            return []

    worker = dw_mod.DSparkWorkerV2.__new__(dw_mod.DSparkWorkerV2)
    worker.draft_model = FakeDraftModel()
    worker.draft_model_runner = SimpleNamespace(
        token_to_kv_pool=fake_pool, dtype=torch.bfloat16
    )
    worker.device = torch.device("cpu")

    monkeypatch.setattr(dw_mod.torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(dw_mod, "get_parallel", lambda: SimpleNamespace(tp_rank=0))

    worker._prewarm_commit_kv_proj()
    assert called == [((16, 15360), torch.bfloat16, True)]

    # Safe no-op when draft_model lacks project_commit_kv.
    worker.draft_model = SimpleNamespace()
    worker._prewarm_commit_kv_proj()
    assert len(called) == 1
