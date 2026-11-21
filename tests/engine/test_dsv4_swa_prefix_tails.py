# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""DeepSeek-V4 cap-mode SWA sizing: room for one prefix tail per prefill chunk of the full KV
pool (model_executor/pool_configurator.py swa_prefix_tails_from_pools). Needs the engine."""
import pytest

pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.model_executor.pool_configurator import (  # noqa: E402
    swa_prefix_tails_from_pools,
)

# One DP rank of a 6P6D DeepSeek-V4.1-Flash prefill worker (n12-514396 logs): 56.77 GiB for the KV
# pools, 912.25 bytes per full token, 21,624 bytes per SWA slot, a request cap of 74,496 SWA slots,
# sliding window 128 and page 256 (a tail is 384 slots), 32,768-token prefill chunks.
GIB = 1 << 30
RANK = dict(available_bytes=56.77 * GIB, request_cap_tokens=74_496, bytes_per_full_token=912.25,
            bytes_per_swa_token=21_624.0, tail_tokens=384, chunk_tokens=32_768)


def full_pool_tokens(tails):
    room = RANK["available_bytes"] - (RANK["request_cap_tokens"] + tails * RANK["tail_tokens"]) * RANK[
        "bytes_per_swa_token"]
    return room / RANK["bytes_per_full_token"]


def test_a_prefill_rank_keeps_a_tail_for_every_chunk_its_full_pool_holds():
    # The request-cap default (4 x 64 requests) left 256 tails beside a 62.7M-token full pool: tails for
    # under 3% of the chunks the pool holds.
    assert full_pool_tokens(256) // RANK["chunk_tokens"] > 1_900
    tails = swa_prefix_tails_from_pools(**RANK, floor=256)
    assert 1_500 < tails < 1_600
    # The full pool that remains next to those tails holds as many chunks as there are tails.
    assert abs(full_pool_tokens(tails) // RANK["chunk_tokens"] - tails) <= 1


def test_the_request_cap_default_is_the_floor():
    small = dict(RANK, available_bytes=4 * GIB)
    assert swa_prefix_tails_from_pools(**small, floor=256) == 256
    assert swa_prefix_tails_from_pools(**dict(RANK, chunk_tokens=0), floor=256) == 256
    no_room = dict(RANK, available_bytes=RANK["request_cap_tokens"] * RANK["bytes_per_swa_token"])
    assert swa_prefix_tails_from_pools(**no_room, floor=256) == 256
