# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Peer KV servicer addressing per (worker, DP rank): the port each rank binds, the
port that names a DP rank in hints and publications, and the port a reader dials.
Needs the engine (decoupled_engine), torch and zmq."""
import pytest

pytest.importorskip("torch")
pytest.importorskip("zmq")
pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.mem_cache.peer_kv_servicer import (  # noqa: E402
    servicer_bind_port,
    servicer_group_port,
)
from decoupled_engine.srt.mem_cache.storage.peer_kv.peer_kv_backend import PeerKVBackend  # noqa: E402

BASE = 18100


def reader(attn_tp_rank):
    # The reader's rank is its HiCache storage rank: the attention-TP rank under DP attention.
    backend = object.__new__(PeerKVBackend)
    backend._rank = attn_tp_rank
    backend._warned_bad_hint_ts = 0.0
    return backend


def test_each_dp_rank_of_a_worker_binds_its_own_servicer_port():
    # DP attention over 4 GPUs: every rank is attention-TP rank 0. Before, each bound
    # BASE + attn_tp_rank = BASE, and three of four failed to start.
    ports = [servicer_bind_port(BASE, tp_rank) for tp_rank in range(4)]
    assert ports == [18100, 18101, 18102, 18103]
    # A rank's hint port is its own port, and a reader rank (attention-TP rank 0 under DP
    # attention) dials exactly it.
    for dp_rank in range(4):
        group = servicer_group_port(BASE, tp_rank=dp_rank, attn_tp_rank=0)
        assert group == ports[dp_rank]
        assert reader(0)._target_addr({"source_servicer_addr": f"h:{group}"}) == f"h:{group}"
    # A decode worker over 6 hosts: global TP rank 13 is on its fourth host, port BASE + 13,
    # the port the launcher reserves on that host.
    assert servicer_bind_port(BASE, 13) == 18113


def test_attention_tp_inside_a_dp_rank_reads_shard_to_shard():
    # TP 4 as 2 DP ranks of attention TP 2: DP rank 1 is TP ranks 2 and 3.
    assert [servicer_bind_port(BASE, r) for r in (2, 3)] == [18102, 18103]
    group = servicer_group_port(BASE, tp_rank=3, attn_tp_rank=1)
    assert group == 18102
    # Shard i of the reader reads shard i of the owner rank.
    assert reader(0)._target_addr({"source_servicer_addr": f"h:{group}"}) == "h:18102"
    assert reader(1)._target_addr({"source_servicer_addr": f"h:{group}"}) == "h:18103"
    # Plain TP: the group is the worker's base port, as before.
    assert servicer_group_port(BASE, tp_rank=3, attn_tp_rank=3) == BASE
    assert reader(1)._target_addr({"source_servicer_addr": "h:bad"}) is None
