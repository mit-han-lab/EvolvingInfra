# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""A symmetric decode import's local state rows.

An import pre-allocates the prompt's KV slots, writes them into its req_to_token row, and
records on its ImportMark the reader-local slots FINAL's state is read into: for DeepSeek-V4
the request-scoped C128 state rows, which follow from the request slot and the prompt length.
Copying the prompt's whole req_to_token row to the host to find them waits for the forward in
flight on the scheduler thread; on a DP-attention decode worker every other rank then waits
for this one at the next DP sync.

Needs the engine (``decoupled_engine``); no GPU.
"""
from types import SimpleNamespace

from decoupled_engine.srt.disaggregation.symmetric.export_table import POOL_STATE
from decoupled_engine.srt.disaggregation.symmetric.import_queue import ImportQueue


class DeepSeekV4StandInPool:
    """Named like the DSv4 pools (export_table._is_dsv4_pool); state rows only."""

    _unified_kv = False

    def request_state_transfer_indices(self, req_pool_idx, seq_len):
        # One ring row per 128-token block still open, as the C128 state pool lays them out.
        return [req_pool_idx * 4 + i for i in range(seq_len % 128 and 2)]


class _RowsUnreadable:
    @property
    def req_to_token(self):
        raise AssertionError("the import read the prompt's req_to_token row to find its state rows")


def _queue():
    allocator = SimpleNamespace(get_kvcache=DeepSeekV4StandInPool)
    return SimpleNamespace(
        token_to_kv_pool_allocator=allocator,
        req_to_token_pool=_RowsUnreadable(),
        page_size=256,
    )


def test_an_import_finds_its_state_rows_without_reading_its_kv_rows():
    req = SimpleNamespace(req_pool_idx=7, import_swa_skip_before=0)
    rows = ImportQueue._local_state_indices(_queue(), req, 150_001)
    assert rows == {POOL_STATE: [28, 29]}


def test_a_prompt_that_closes_its_last_block_has_no_state_rows():
    req = SimpleNamespace(req_pool_idx=7, import_swa_skip_before=0)
    assert ImportQueue._local_state_indices(_queue(), req, 1536) == {}
