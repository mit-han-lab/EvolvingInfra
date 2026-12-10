# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""DeepSeek-V4's prefill graph steps pad every DP rank to one bucket (prefill_graph_tolerates_sum_len).

With MegaMoE, a prefill graph that recorded no DP gather/scatter tolerated per-rank (SUM_LEN) buckets: ranks could
replay different buckets, or replay while an idle rank ran eagerly. DeepSeek-V4's graphs used to replay one shared
MAX_LEN bucket only because their Engram layers' DP gather was captured. With the per-node Engram tables, which
read without a collective, no gather is captured. In the per-rank mode a V4.1 prefill worker then hangs in the
MegaMoE grid sync within minutes. Loading a DeepSeek-V4 model must make its graph steps share one bucket, and other
models keep the per-rank mode.
"""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.layers import dp_attention  # noqa: E402
from decoupled_engine.srt.layers.attention.dsa import utils as dsa_utils  # noqa: E402
from decoupled_engine.srt.layers.cp import utils as cp_utils  # noqa: E402
from decoupled_engine.srt.layers.moe import utils as moe_utils  # noqa: E402
from decoupled_engine.srt.model_executor import forward_batch_info as fbi  # noqa: E402
from decoupled_engine.srt.runtime_context import get_flags  # noqa: E402


@pytest.fixture
def load_model(monkeypatch):
    """init_dp_gathered_buffer for a model of the given architecture, on MegaMoE without a captured DP gather and
    without context parallelism; the DP flags it sets are restored afterwards."""
    monkeypatch.setattr(moe_utils, "get_moe_a2a_backend", lambda: SimpleNamespace(is_megamoe=lambda: True))
    monkeypatch.setattr(dsa_utils, "is_dsa_enable_prefill_cp", lambda: False)
    monkeypatch.setattr(cp_utils, "is_mla_cp_enabled", lambda: False)
    monkeypatch.setattr(dp_attention, "get_device", lambda: SimpleNamespace(device="cpu"))
    monkeypatch.setattr(dp_attention._DpGatheredBufferWrapper, "set_metadata", classmethod(lambda cls, **kw: None))
    dp = get_flags().dp
    for name in ("max_len_with_idle", "prefill_graph_has_dp_gather", "prefill_graph_shared_bucket"):
        if name in type(dp).__struct_fields__:  # restore every flag the load may set
            monkeypatch.setattr(dp, name, getattr(dp, name))
    dp.prefill_graph_has_dp_gather = False

    def load(architecture):
        hf_config = SimpleNamespace(architectures=[architecture])
        dp_attention.init_dp_gathered_buffer(
            SimpleNamespace(hf_config=hf_config, hidden_size=64, dtype=torch.bfloat16)
        )

    return load


@pytest.mark.parametrize("architecture", ["DeepseekV4ForCausalLM", "DeepseekV4ForCausalLMDSpark"])
def test_deepseek_v4_graph_steps_share_one_bucket(load_model, architecture):
    load_model(architecture)
    assert fbi.prefill_graph_tolerates_sum_len() is False


def test_other_models_keep_per_rank_buckets(load_model):
    load_model("Glm4MoeForCausalLM")
    assert fbi.prefill_graph_tolerates_sum_len() is True
