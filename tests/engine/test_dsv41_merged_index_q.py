# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""DeepSeek-V4.1's merged query projection (SGLANG_OPT_DSV41_MERGE_INDEX_Q): a layer with a local
indexer appends the indexer's wq_b rows to its own wq_b, so one GEMM over q_lora makes both
queries and the indexer reads its columns of the output in place.

CPU: which layers merge, how the checkpoint tensors load into the merged parameter, and that
MegaAttention's row permutation leaves the indexer's rows alone. GPU (Blackwell): the merged GEMM
equals the two GEMMs it replaces, and the index-query kernel reads a strided slice as it reads a
contiguous copy. Needs the engine and torch."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")
v4 = pytest.importorskip("decoupled_engine.srt.models.deepseek_v4")

Q_ROWS, INDEX_ROWS = 64 * 512, 32 * 128  # V4.1-Flash: 64 heads x 512, 32 index heads x 128

CONFIG = SimpleNamespace(
    model_type="deepseek_v41",
    index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36],
    index_n_heads=32,
    index_head_dim=128,
)


@pytest.fixture
def merge_env(monkeypatch):
    """A CUDA MegaAttention deployment without attention TP, CP decode attention TP or LoRA."""
    monkeypatch.setenv("SGLANG_OPT_DSV41_MERGE_INDEX_Q", "1")
    monkeypatch.setattr(v4, "_is_cuda", True)
    state = SimpleNamespace(
        exec=SimpleNamespace(kernel=SimpleNamespace(dsv4_attn_backend="flashmla_mega")),
        parallel=SimpleNamespace(enable_cp_decode_attn_tp=False, attn_cp_size=1),
        lora=SimpleNamespace(enable_lora=False, lora_paths=None),
    )
    monkeypatch.setattr(v4, "get_exec", lambda: state.exec)
    monkeypatch.setattr(v4, "get_parallel", lambda: state.parallel)
    monkeypatch.setattr(v4, "get_lora", lambda: state.lora)
    return state


def rows(layer_id, compress_ratio=2, attn_tp_size=1, quant=SimpleNamespace(get_name=lambda: "fp8")):
    return v4.merged_index_q_rows(CONFIG, layer_id, compress_ratio, attn_tp_size, quant)


def test_only_layers_with_a_local_indexer_merge(merge_env):
    assert rows(2) == rows(36, compress_ratio=1) == INDEX_ROWS
    assert rows(2, quant=None) == INDEX_ROWS
    assert rows(3) == 0, "no local indexer"
    assert rows(0, compress_ratio=0) == 0
    assert rows(42, compress_ratio=0) == 0, "a DSpark draft layer"


def test_layouts_that_split_or_retarget_wq_b_keep_two_gemms(merge_env, monkeypatch):
    assert rows(2, attn_tp_size=2) == 0
    assert rows(2, quant=SimpleNamespace(get_name=lambda: "expert_pack")) == 0
    merge_env.parallel.enable_cp_decode_attn_tp, merge_env.parallel.attn_cp_size = True, 2
    assert rows(2) == 0
    merge_env.parallel.attn_cp_size = 1
    assert rows(2) == INDEX_ROWS
    merge_env.lora.lora_paths = ["adapter"]
    assert rows(2) == 0
    merge_env.lora.lora_paths = None
    merge_env.exec.kernel.dsv4_attn_backend = "flashmla"
    assert rows(2) == 0, "only MegaAttention reads the queries in place"
    merge_env.exec.kernel.dsv4_attn_backend = "flashmla_mega"
    monkeypatch.setattr(v4, "_is_cuda", False)
    assert rows(2) == 0
    monkeypatch.setattr(v4, "_is_cuda", True)
    monkeypatch.setenv("SGLANG_OPT_DSV41_MERGE_INDEX_Q", "0")
    assert rows(2) == 0


def test_checkpoint_tensors_load_into_the_merged_wq_b():
    merged = v4.MergedIndexQWeights(["model.layers.2.self_attn"])
    attn = "model.layers.2.self_attn"
    w_q, w_i = torch.full((4, 3), 1.0), torch.full((2, 3), 2.0)
    s_q, s_i = torch.full((2, 1), 3.0), torch.full((1, 1), 4.0)

    # Either half may come first; the attention's rows always lead.
    assert merged.target(f"{attn}.wq_b.weight") == (f"{attn}.wq_b.weight", "q")
    assert merged.add(f"{attn}.wq_b.weight", "q", w_q) is None
    target = merged.target(f"{attn}.indexer.wq_b.weight")
    assert target == (f"{attn}.wq_b.weight", "index")
    assert torch.equal(merged.add(*target, w_i), torch.cat([w_q, w_i]))
    assert merged.add(*merged.target(f"{attn}.indexer.wq_b.weight_scale_inv"), s_i) is None
    fused = merged.add(*merged.target(f"{attn}.wq_b.weight_scale_inv"), s_q)
    assert torch.equal(fused, torch.cat([s_q, s_i]))
    assert not merged.pending

    # A layer without a local indexer, and the merged layer's other tensors, load as before.
    for name in (
        "model.layers.3.self_attn.wq_b.weight",
        f"{attn}.wq_a.weight",
        f"{attn}.indexer.weights_proj.weight",
        f"{attn}.indexer.wk.weight",
    ):
        assert merged.target(name) is None, name

    # A half without its pair stays pending, which load_weights asserts against.
    assert merged.add(f"{attn}.wq_b.weight", "q", w_q) is None
    assert merged.pending
    with pytest.raises(AssertionError):
        merged.add(f"{attn}.wq_b.weight", "q", w_q)


def _mega_stub(weight, scale, *, use_mxfp8, index_rows):
    method = SimpleNamespace(
        use_mxfp8=use_mxfp8,
        weight_block_size=[32, 32],
        _process_mxfp8_linear_weight_scale=lambda layer: None,
    )
    wq_b = SimpleNamespace(
        weight=torch.nn.Parameter(weight.clone(), requires_grad=False),
        weight_scale_inv=torch.nn.Parameter(scale.clone(), requires_grad=False),
        quant_method=method,
    )
    return SimpleNamespace(
        use_mega_attention=True,
        n_local_heads=64,
        head_dim=512,
        n_local_groups=8,
        o_lora_rank=4,
        merged_index_q_rows=index_rows,
        wq_b=wq_b,
        wo_a=SimpleNamespace(weight=torch.zeros(8 * 4, 4096)),  # groups x o_lora_rank, 4096
        _wq_b_uses_flashinfer_mxfp8=lambda: True,
    )


@pytest.mark.parametrize("use_mxfp8", [False, True])
def test_mega_permutes_only_the_attention_rows(monkeypatch, use_mxfp8):
    mega = pytest.importorskip("decoupled_engine.srt.layers.attention.deepseek_v4_mega_backend")
    monkeypatch.setattr(mega, "quantize_wo_a", lambda w: w)  # its FP8 cast needs a GPU
    k = 64
    weight = torch.randn(Q_ROWS + INDEX_ROWS, k)
    # Block-fp8 scales: one per 32 rows; MXFP8 scales: one per row.
    scale = torch.randn((Q_ROWS + INDEX_ROWS) // (1 if use_mxfp8 else 32), k // 32)
    q_scale_rows = Q_ROWS // (1 if use_mxfp8 else 32)

    alone = _mega_stub(weight[:Q_ROWS], scale[:q_scale_rows], use_mxfp8=use_mxfp8, index_rows=0)
    merged = _mega_stub(weight, scale, use_mxfp8=use_mxfp8, index_rows=INDEX_ROWS)
    for stub in (alone, merged):
        v4.MQALayer.setup_mega_attention(stub)
        assert stub.mega_wq_b_permuted

    assert torch.equal(merged.wq_b.weight[:Q_ROWS], alone.wq_b.weight)
    assert torch.equal(merged.wq_b.weight[Q_ROWS:], weight[Q_ROWS:])
    sf, sf_alone = merged.wq_b.weight_scale_inv, alone.wq_b.weight_scale_inv
    n = sf_alone.shape[0]
    assert torch.equal(sf[:n], sf_alone)
    index_sf = scale[q_scale_rows:] if use_mxfp8 else scale[q_scale_rows:].repeat_interleave(2, dim=0)
    assert torch.equal(sf[n:], index_sf)
    assert merged.wq_b.quant_method.weight_block_size == alone.wq_b.quant_method.weight_block_size


def _blackwell():
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10


@pytest.mark.skipif(not _blackwell(), reason="the MXFP8 dense GEMM needs a Blackwell GPU")
def test_the_merged_gemm_equals_the_two_gemms(monkeypatch):
    from decoupled_engine.kernels.ops.layernorm.rmsnorm_mxfp8 import rmsnorm_mxfp8
    from decoupled_engine.srt.layers.linear import ReplicatedLinear
    from decoupled_engine.srt.layers.quantization import fp8_utils
    from decoupled_engine.srt.layers.quantization.fp8 import Fp8Config
    from decoupled_engine.srt.layers.quantization.mxfp8_input import Mxfp8SwizzledInput

    # What the V4.1 model override resolves --fp8-gemm-backend=auto to on SM100.
    monkeypatch.setattr(
        fp8_utils, "FP8_GEMM_RUNNER_BACKEND", fp8_utils.Fp8GemmRunnerBackend("flashinfer_cutedsl")
    )
    torch.manual_seed(0)
    k = 1280
    # The V4.1 checkpoint: FP8 weights with power-of-two scales per 32 x 32 block.
    config = Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[32, 32], scale_fmt="ue8m0")

    def linear(weight, scale):
        layer = ReplicatedLinear(k, weight.shape[0], bias=False, quant_config=config, params_dtype=torch.bfloat16)
        layer = layer.cuda()
        layer.weight.data.copy_(weight)
        layer.weight_scale_inv.data.copy_(scale)
        layer.quant_method.process_weights_after_loading(layer)
        return layer

    def fp8_weight(n):
        return (torch.randn(n, k, device="cuda") * 4).to(torch.float8_e4m3fn)

    def block_scales(n):
        return torch.exp2(torch.randint(-12, -6, (n // 32, k // 32), device="cuda").float())

    w_q, w_i = fp8_weight(Q_ROWS), fp8_weight(INDEX_ROWS)
    s_q, s_i = block_scales(Q_ROWS), block_scales(INDEX_ROWS)
    attn, indexer = linear(w_q, s_q), linear(w_i, s_i)
    merged = linear(torch.cat([w_q, w_i]), torch.cat([s_q, s_i]))
    norm_weight = torch.randn(k, device="cuda", dtype=torch.bfloat16)

    for tokens in (1, 8, 96, 300):
        q_lora = torch.randn(tokens, k, device="cuda", dtype=torch.bfloat16)
        # As in a decode step: the attention's wq_b takes the fused norm's MXFP8 rows, the
        # indexer's took the BF16 rows and quantized them itself.
        normed, q8, sf = rmsnorm_mxfp8(q_lora, norm_weight, 1e-6)
        q_input = Mxfp8SwizzledInput(q8, sf)
        out, _ = merged(q_input)
        q, _ = attn(q_input)
        index_q, _ = indexer(normed)
        assert torch.equal(out[:, :Q_ROWS], q), f"{tokens} tokens: attention queries differ"
        assert torch.equal(out[:, Q_ROWS:], index_q), (
            f"{tokens} tokens: index queries differ by up to "
            f"{(out[:, Q_ROWS:].float() - index_q.float()).abs().max().item()}"
        )


@pytest.mark.skipif(not _blackwell(), reason="the JIT index-query kernel is built for Blackwell here")
def test_index_queries_read_a_strided_slice_in_place():
    from decoupled_engine.kernels.ops.attention.dsv4.fp4_indexer_rope import index_q_rope_pack_weights

    torch.manual_seed(0)
    heads, head_dim, rope_dim = 32, 128, 64
    freqs = torch.randn(4096, rope_dim, device="cuda")
    for tokens in (1, 7, 96):
        out = torch.randn(tokens, Q_ROWS + INDEX_ROWS, device="cuda", dtype=torch.bfloat16)
        strided = out[:, Q_ROWS:].view(tokens, heads, head_dim)
        assert tokens == 1 or not strided.is_contiguous()  # one token is contiguous at any stride
        positions = torch.randint(0, 4096, (tokens,), device="cuda")
        head_weights = torch.randn(tokens, heads, device="cuda", dtype=torch.bfloat16)
        got = index_q_rope_pack_weights(strided, freqs, positions, head_weights, 0.0625)
        want = index_q_rope_pack_weights(strided.contiguous(), freqs, positions, head_weights, 0.0625)
        for g, w in zip(got, want):
            assert torch.equal(g, w), tokens
