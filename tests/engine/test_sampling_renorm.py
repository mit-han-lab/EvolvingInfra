# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Top-p / top-k renorm runs deterministically whenever the TP group has several ranks.

Backport of sgl-project/sglang#38565: the fast FlashInfer renorm kernels can differ in
the last bits across TP ranks, which then commit different tokens and hang in a
collective. Needs the engine (``decoupled-engine``).
"""
import types

import pytest

pytest.importorskip("torch", reason="needs the engine (decoupled-engine)")
pytest.importorskip("decoupled_engine", reason="needs the engine (decoupled-engine)")

from decoupled_engine.srt.layers import sampling_renorm  # noqa: E402


def _policy(monkeypatch, *, tp_size, deterministic_inference=False):
    monkeypatch.setattr(
        sampling_renorm, "get_parallel", lambda: types.SimpleNamespace(tp_size=tp_size)
    )
    exec_cfg = types.SimpleNamespace(
        deterministic=types.SimpleNamespace(
            enable_deterministic_inference=deterministic_inference
        )
    )
    monkeypatch.setattr(sampling_renorm, "get_exec", lambda: exec_cfg)
    return sampling_renorm.renorm_deterministic()


def test_single_rank_keeps_the_fast_kernels(monkeypatch):
    assert _policy(monkeypatch, tp_size=1) is False


def test_several_tp_ranks_turn_deterministic_on(monkeypatch):
    assert _policy(monkeypatch, tp_size=4) is True


def test_deterministic_inference_turns_it_on_for_one_rank(monkeypatch):
    assert _policy(monkeypatch, tp_size=1, deterministic_inference=True) is True


def test_pinned_flashinfer_has_both_deterministic_kernels():
    pytest.importorskip("flashinfer.sampling", reason="needs FlashInfer")
    assert sampling_renorm._FI_TOP_P_DETERMINISTIC
    assert sampling_renorm._FI_TOP_K_DETERMINISTIC
