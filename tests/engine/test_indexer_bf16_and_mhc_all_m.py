# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Tests for opt-in SM100 BF16 indexer cleanups and multi-tile
hc_combine_norm_mxfp8 (SGLANG_OPT_DSV41_INDEXER_BF16_CLEANUP,
SGLANG_OPT_DSV41_MHC_COMBINE_NORM_ALL_M)."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

from decoupled_engine.kernels.ops.layernorm.hc_combine_norm import (  # noqa: E402
    _parts_for,
)
from decoupled_engine.srt.environ import envs  # noqa: E402
from decoupled_engine.srt.layers.attention.dsv4.metadata import (  # noqa: E402
    expand_index_page_table,
)


def test_indexer_bf16_and_mhc_all_m_flags_default_off():
    assert envs.SGLANG_OPT_DSV41_INDEXER_BF16_CLEANUP.default is False
    assert envs.SGLANG_OPT_DSV41_MHC_COMBINE_NORM_ALL_M.default is False


def test_expand_index_page_table_int32_matches_int64(monkeypatch):
    table = torch.tensor([[0, 5, 12], [3, 9, 100]], dtype=torch.int32)
    monkeypatch.setenv("SGLANG_OPT_DSV41_INDEXER_BF16_CLEANUP", "0")
    ref = expand_index_page_table(
        table, full_page_size=256, compress_ratio=1, index_page_size=64
    )
    monkeypatch.setenv("SGLANG_OPT_DSV41_INDEXER_BF16_CLEANUP", "1")
    opt = expand_index_page_table(
        table, full_page_size=256, compress_ratio=1, index_page_size=64
    )
    assert opt.dtype == torch.int32
    assert torch.equal(opt, ref)


def test_hc_combine_norm_mxfp8_parts_scales_with_m():
    assert _parts_for(5120, None) == 4
    assert _parts_for(5120, 8) == 4
    assert _parts_for(5120, 32) == 2
    assert _parts_for(5120, 216) == 1
