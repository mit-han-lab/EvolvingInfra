# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Verification tests for the decoupled agent-native repository layout.

Checks:
1. Canonical module aliasing between top-level ``evolving_infra.memory`` and
   ``decoupled_engine.srt.mem_cache`` (single source of truth, identical module objects).
2. Standalone Mooncake L2 segment daemon compatibility between
   ``evolving_infra.memory.segment`` and ``evolving_infra.launch.mooncake_segment``.
3. Target model family import & registry coverage (DSv4.1, DSv4, GLM-5.2, GLM-5.3).
4. Launcher YAML config dry-run for all kept GB300 and H200 configs.
"""
from __future__ import annotations

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_memory_segment_shim_identity():
    import evolving_infra.launch.mooncake_segment as launch_seg
    import evolving_infra.memory.segment as mem_seg

    assert launch_seg.main is mem_seg.main
    assert launch_seg.parse_args is mem_seg.parse_args


def test_launch_configs_load_cleanly():
    pytest.importorskip("yaml")
    from evolving_infra.launch.__main__ import load

    configs = [
        "examples/gb300/v41-flash.yaml",
        "examples/gb300/v41-flash-6p6d-ep4.yaml",
        "examples/gb300/v41-flash-6p1d-ep24.yaml",
        "examples/gb300/v41-flash-7p1d-ep20.yaml",
        "examples/gb300/v41-flash-5p1d-ep28.yaml",
        "examples/gb300/v41-flash-memv2.yaml",
        "examples/gb300/glm52.yaml",
        "examples/gb300/glm52-1node.yaml",
        "examples/h200/dsv4-flash.yaml",
    ]
    for rel in configs:
        cfg = load(REPO_ROOT / rel)
        assert cfg.get("model"), f"{rel} missing model"
        assert cfg.get("served_model_name"), f"{rel} missing served_model_name"
        assert cfg.get("page_size") in (64, 256), f"{rel} unexpected page_size"


def test_memory_package_canonical_alias_identity():
    pytest.importorskip("decoupled_engine")
    import decoupled_engine.srt.mem_cache.peer_kv_namespace as eng_ns
    import decoupled_engine.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker as eng_mc
    import decoupled_engine.srt.mem_cache.unified_cache.retention_order as eng_ret
    import evolving_infra.memory.peer_kv_namespace as mem_ns
    import evolving_infra.memory.storage.mooncake_store.mooncake_direct_linker as mem_mc
    import evolving_infra.memory.unified_cache.retention_order as mem_ret

    assert mem_ns is eng_ns
    assert mem_mc is eng_mc
    assert mem_ret is eng_ret
    assert Path(eng_mc.__file__).resolve().is_relative_to(REPO_ROOT / "evolving_infra" / "memory")


def test_target_model_families_import_and_register():
    pytest.importorskip("torch")
    pytest.importorskip("decoupled_engine")
    from decoupled_engine.srt.models.registry import ModelRegistry

    supported = set(ModelRegistry.get_supported_archs())
    required_archs = {
        "DeepseekV4ForCausalLM",
        "DeepseekV4ForCausalLMDSpark",
        "DeepseekV4ForCausalLMNextN",
        "DeepseekV3ForCausalLM",
        "DeepseekV3ForCausalLMNextN",
        "GlmMoeDsaForCausalLM",
        "GlmMoeDsaForCausalLMNextN",
        "Glm5vForConditionalGeneration",
        "Glm5NextForConditionalGeneration",
        "Glm5NextForConditionalGenerationNextN",
    }
    missing = required_archs - supported
    assert not missing, f"Missing required target model architectures: {sorted(missing)}"
    # Verify non-target model families were pruned
    for pruned in ("LlamaForCausalLM", "Qwen2ForCausalLM", "MistralForCausalLM", "GemmaForCausalLM"):
        assert pruned not in supported, f"Unexpected pruned model still registered: {pruned}"


def test_http_server_transcription_adapter_fallback():
    pytest.importorskip("decoupled_engine")
    from decoupled_engine.srt.entrypoints.openai.transcription_adapters import (
        TranscriptionAdapter,
        resolve_adapter,
    )

    adapter = resolve_adapter(["DeepseekV4ForCausalLM"])
    assert isinstance(adapter, TranscriptionAdapter)
