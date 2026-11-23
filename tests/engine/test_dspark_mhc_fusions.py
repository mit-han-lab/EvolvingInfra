# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""SGLANG_OPT_DSV41_DSPARK_MHC_FUSIONS: the DSpark draft stages fuse the hyper-connection
seams between their sub-layers into one mega mHC launch each, as the target's layers do,
within a stage (boundary_mhc_fusions) and across stages (allow_cross_layer_fusion).

Needs torch and the engine (``decoupled_engine``); skips without them.
"""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")
dspark = pytest.importorskip("decoupled_engine.srt.models.deepseek_v4_dspark")

from torch import nn  # noqa: E402

CONFIG = SimpleNamespace(hidden_size=8, hc_pre_from_prev_sublayer=True, rms_norm_eps=1e-6)


@pytest.fixture
def stub_layer(monkeypatch):
    """The target decoder layer under the stage, recording what the stage hands it."""
    calls = {}

    def init(self, **kwargs):
        nn.Module.__init__(self)
        calls["init"] = kwargs
        self.boundary_mhc_fusions = kwargs["boundary_mhc_fusions"]
        self.hc_pre_from_prev_sublayer = kwargs["config"].hc_pre_from_prev_sublayer

    def forward(self, *args, **kwargs):
        calls["forward"] = kwargs
        return args[1]

    monkeypatch.setattr(dspark.DeepseekV4CudaDecoderLayer, "__init__", init)
    monkeypatch.setattr(dspark.DeepseekV4CudaDecoderLayer, "forward", forward)
    return calls


def _middle_stage():
    # A middle stage builds no target-hidden projection and no head.
    return dspark.DSparkV4CudaStage(
        config=CONFIG, layer_id=41, stage_id=1, num_stages=3, num_target_layers=3
    )


@pytest.mark.parametrize("enabled", [False, True])
def test_stages_fuse_their_seams_when_enabled(stub_layer, monkeypatch, enabled):
    monkeypatch.setenv("SGLANG_OPT_DSV41_DSPARK_MHC_FUSIONS", "1" if enabled else "0")
    stage = _middle_stage()
    assert stub_layer["init"]["boundary_mhc_fusions"] is enabled
    hidden = torch.zeros(2, CONFIG.hidden_size)
    assert stage.forward(torch.zeros(2), hidden, None) is hidden
    # The seam after a stage's last sub-layer also folds in the next stage's pre.
    assert stub_layer["forward"]["allow_cross_layer_fusion"] is enabled


def test_the_draft_attention_answers_the_fused_seams_input_formats():
    # A fused seam asks the next attention which pre-quantized input it takes; the
    # draft's takes bf16 and quantizes it in its own projections.
    assert dspark.DSparkAttention.accepts_mxfp8_swizzled_input() is False
    assert dspark.DSparkAttention.accepts_deepgemm_mxfp8_input() is False


def test_unfused_seams_stay_the_default(stub_layer, monkeypatch):
    monkeypatch.delenv("SGLANG_OPT_DSV41_DSPARK_MHC_FUSIONS", raising=False)
    _middle_stage()
    assert stub_layer["init"]["boundary_mhc_fusions"] is False
