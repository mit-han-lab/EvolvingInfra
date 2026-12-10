# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for SGLANG_OPT_DP_LOCAL_DECODE_GRAPH_BUCKETING."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.environ import envs
from decoupled_engine.srt.model_executor.forward_batch_info import ForwardMode
from decoupled_engine.srt.model_executor.runner import decode_cuda_graph_runner as dgr


def _make_runner(
    *,
    has_dense_layer: bool = False,
    engram_reads_in_place: bool = True,
    vl_wrapped: bool = False,
    draft_stages: bool = False,
    is_draft_worker: bool = False,
):
    engram = SimpleNamespace(embed=SimpleNamespace(reads_in_place=engram_reads_in_place))
    moe_mlp = SimpleNamespace(experts=object())
    dense_mlp = SimpleNamespace()
    layer0 = SimpleNamespace(mlp=dense_mlp if has_dense_layer else moe_mlp, engram=None)
    layer1 = SimpleNamespace(mlp=moe_mlp, engram=engram)
    if draft_stages:
        model = SimpleNamespace(stages=[layer0, layer1])
    else:
        inner = SimpleNamespace(layers=[layer0, layer1])
        model = (
            SimpleNamespace(language_model=SimpleNamespace(model=inner))
            if vl_wrapped
            else SimpleNamespace(model=inner)
        )
    runner = object.__new__(dgr.DecodeCudaGraphRunner)
    runner.require_mlp_tp_gather = True
    runner.require_attn_tp_gather = False
    runner.enable_two_batch_overlap = False
    runner.ragged_verify_mode = False
    runner.model_runner = SimpleNamespace(
        is_draft_worker=is_draft_worker,
        spec_algorithm=SimpleNamespace(is_dflash_family=lambda: False),
        server_args=SimpleNamespace(),
        # Mirrors DeepSeek-V4.1 where HF config carries first_k_dense_replace=3
        # even though every DeepseekV4DecoderLayer is MoE.
        model_config=SimpleNamespace(first_k_dense_replace=3),
        model=model,
        hisparse_coordinator=None,
    )
    return runner


def test_dp_local_bucketing_default_off(monkeypatch):
    monkeypatch.delenv("SGLANG_OPT_DP_LOCAL_DECODE_GRAPH_BUCKETING", raising=False)
    assert envs.SGLANG_OPT_DP_LOCAL_DECODE_GRAPH_BUCKETING.get() is False
    runner = _make_runner()
    assert runner._resolve_dp_local_graph_bucketing() is False


def test_dp_local_bucketing_guards(monkeypatch):
    monkeypatch.setenv("SGLANG_OPT_DP_LOCAL_DECODE_GRAPH_BUCKETING", "1")
    monkeypatch.setattr(
        "decoupled_engine.srt.layers.moe.get_moe_a2a_backend",
        lambda: SimpleNamespace(is_megamoe=lambda: True),
    )
    monkeypatch.setattr(
        dgr,
        "get_parallel",
        lambda: SimpleNamespace(
            attn_dp_size=24, attn_tp_size=1, pp_size=1, enable_dp_lm_head=True
        ),
    )

    assert _make_runner()._resolve_dp_local_graph_bucketing() is True
    assert _make_runner(vl_wrapped=True)._resolve_dp_local_graph_bucketing() is True
    assert _make_runner(draft_stages=True, is_draft_worker=True)._resolve_dp_local_graph_bucketing() is True
    assert _make_runner(has_dense_layer=True)._resolve_dp_local_graph_bucketing() is False
    assert _make_runner(engram_reads_in_place=False)._resolve_dp_local_graph_bucketing() is False
    assert (
        _make_runner(vl_wrapped=True, engram_reads_in_place=False)._resolve_dp_local_graph_bucketing()
        is False
    )

    monkeypatch.setattr(
        dgr,
        "get_parallel",
        lambda: SimpleNamespace(
            attn_dp_size=24, attn_tp_size=1, pp_size=1, enable_dp_lm_head=False
        ),
    )
    assert _make_runner()._resolve_dp_local_graph_bucketing() is False

    monkeypatch.setattr(
        dgr,
        "get_parallel",
        lambda: SimpleNamespace(
            attn_dp_size=24, attn_tp_size=1, pp_size=1, enable_dp_lm_head=True
        ),
    )
    monkeypatch.setattr(
        "decoupled_engine.srt.layers.moe.get_moe_a2a_backend",
        lambda: SimpleNamespace(is_megamoe=lambda: False),
    )
    assert _make_runner()._resolve_dp_local_graph_bucketing() is False


def test_load_batch_buckets_by_local_raw_bs_when_enabled():
    runner = _make_runner()
    runner.capture_bs = [1, 2, 4, 8, 16, 24, 32, 36, 40, 42, 44, 48]
    runner.captured_req_width = 6
    runner.dllm_uses_input_embeds = False
    runner.dllm_input_preparation = None
    runner.buffers = SimpleNamespace(custom_mask=None)
    runner.deepep_adapter = SimpleNamespace(replay=lambda: None)
    runner.attention_graph_variants = None
    runner.record_nolora_graph = False
    runner.enable_pdmux = False
    runner._early_verify_metadata = None
    runner._draft_metadata_glue = False
    runner._target_metadata_glue = False
    runner._skips_prefilled_inputs = False
    runner.capture_forward_mode = ForwardMode.TARGET_VERIFY
    runner._validate_capture_hidden_mode = lambda fb: None
    runner._set_dp_real_num_tokens = lambda n: None
    runner._init_replay_attn_metadata = lambda *a, **kw: None
    runner._make_graph_key = lambda size, *a, **kw: size

    filled = []
    runner.buffer_registry = SimpleNamespace(
        fill_from=lambda fb, **kw: filled.append(kw)
    )

    fb = SimpleNamespace(
        batch_size=35,
        forward_mode=ForwardMode.TARGET_VERIFY,
        original_global_num_tokens_cpu=[35, 42, 31, 38],
        needs_forward_metadata_init=lambda: True,
        input_ids=None,
        positions=None,
        input_embeds=None,
        spec_info=None,
        lora_ids=None,
    )

    runner._dp_local_graph_bucketing = False
    runner.load_batch(fb)
    assert runner.bs == 42
    assert filled[-1]["padded_bs"] == 42
    assert filled[-1]["padded_num_tokens"] == 42 * 6

    runner._dp_local_graph_bucketing = True
    runner.load_batch(fb)
    assert runner.bs == 36
    assert filled[-1]["padded_bs"] == 36
    assert filled[-1]["padded_num_tokens"] == 36 * 6
