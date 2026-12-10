# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""DeepSeek-V4.1 Engram tables a rank reads in place: peer shards in GPU memory or in host NUMA memory
(the 'numa' host layout), and the shared host table.

Every host stores the whole table, whatever hosts its TP group spans, so a node holds the same rows as
a one-node EP4 worker and as a slice of an EP24 decode worker. Lookups equal a torch dequantization of
the checkpoint rows bit for bit: at the layer, issued ahead on a side stream (EngramPrefetch), and
replayed from a CUDA graph that captured the side stream.

A TP group over two hosts is simulated on one node by giving each pair of ranks its own host name.
Needs the engine and at least 4 CUDA GPUs; skips without them.
"""
import os
import socket
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

WORLD, DIM, BLOCK, COLS = 4, 256, 32, 24  # V4.1: 3 n-gram sizes x 8 heads, 256-wide fp8 rows


def _bounds():
    bounds = [0]
    for c in range(COLS):
        bounds.append(bounds[-1] + 97 + 4 * c)  # 24 per-head subtables of distinct sizes
    return tuple(bounds)


def _table(n):
    g = torch.Generator().manual_seed(0)
    weight = (torch.randn(n, DIM, generator=g) * 4).to(torch.float8_e4m3fn)
    exps = torch.randint(110, 135, (n, DIM // BLOCK), generator=g, dtype=torch.uint8)
    return weight, exps.view(torch.float8_e8m0fnu)


def _reference(weight, scale, ids):
    # fp8 and e8m0 have no CPU index_select: gather the bytes.
    vals = weight.view(torch.uint8)[ids].view(torch.float8_e4m3fn).float()
    exps = scale.view(torch.uint8)[ids].to(torch.int32) - 127
    vals = torch.ldexp(vals.unflatten(-1, (-1, BLOCK)), exps.unsqueeze(-1))
    return vals.flatten(-2).to(torch.bfloat16)


def _exact(got, want):
    assert got.shape == want.shape, (got.shape, want.shape)
    assert torch.equal(got.float().cpu(), want.float()), "lookup differs from the checkpoint rows"


class _TpGroup:
    """The GroupCoordinator calls the Engram tables make on the TP group, over the world group."""

    def __init__(self, rank):
        import torch.distributed as dist

        self.dist = dist
        self.ranks, self.rank_in_group, self.world_size = list(range(WORLD)), rank, WORLD
        self.cpu_group = dist.group.WORLD

    def barrier(self):
        self.dist.barrier()

    def broadcast_object(self, obj=None, src=0):
        objs = [obj]
        self.dist.broadcast_object_list(objs, src=src)
        return objs[0]


def _worker(rank, port, layout, per_host):
    import torch.distributed as dist

    torch.cuda.set_device(rank)
    torch.zeros(1, device="cuda")  # the context the VMM and host-register calls need
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD
    )
    os.environ["SGLANG_OPT_DSV41_ENGRAM_PEER_SHARDS"] = "1" if layout == "peer" else "0"
    os.environ["SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE"] = "0" if layout == "peer" else "1"
    os.environ["SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT"] = "numa" if layout == "numa" else "shared"
    from decoupled_engine.srt.layers import engram as E
    from decoupled_engine.srt.runtime_context import get_parallel

    host = f"host{rank // per_host}"
    socket.gethostname = lambda: host  # the TP group spans WORLD // per_host hosts
    if layout == "numa":
        E._SORTED_HOST_ROWS = 0  # the address-ordered read of large host lookups, at test size
    get_parallel().override_permanently(tp_size=WORLD, tp_rank=rank, tp_group=_TpGroup(rank))

    bounds = _bounds()
    n = bounds[-1]
    weight, scale = _table(n)
    embed = E.EngramEmbedding(n, DIM, layer_id=1, column_bounds=bounds)
    embed.weight.weight_loader(embed.weight, weight)
    embed.scale.weight_loader(embed.scale, scale)
    embed.finish_load("test")

    # Every host's ranks own disjoint ranges that together cover the whole table.
    owned = [None] * WORLD
    dist.all_gather_object(owned, (host, embed.row_start, embed.rows))
    ranges = sorted((s, s + r) for h, s, r in owned if h == host)
    assert ranges[0][0] == 0 and ranges[-1][1] == n, f"{host} stores rows {ranges} of {n}"
    assert all(a[1] == b[0] for a, b in zip(ranges, ranges[1:])), ranges
    assert embed.reads_in_place

    g = torch.Generator().manual_seed(1 + rank)
    ids = torch.randint(0, n, (96, 2, COLS), generator=g)  # [tokens, Engram layers, columns]
    want = _reference(weight, scale, ids[:, 1])
    _exact(embed.lookup_in_place(ids[:, 1].cuda()), want)

    layer = SimpleNamespace(embed=embed, layer_hash_index=1)
    prefetch = E.EngramPrefetch(torch.cuda.Stream(), [layer], in_graph=False)
    prefetch.issue(ids.cuda())
    _exact(prefetch.wait(1), want)

    static_ids = ids.cuda()
    out = torch.empty(96, COLS, DIM, dtype=torch.bfloat16, device="cuda")
    side, graph = torch.cuda.Stream(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = E.EngramPrefetch(side, [layer], in_graph=False)
        captured.issue(static_ids)
        out.copy_(captured.wait(1))
    ids = torch.randint(0, n, (96, 2, COLS), generator=g)
    static_ids.copy_(ids.cuda())
    graph.replay()
    torch.cuda.synchronize()
    _exact(out, _reference(weight, scale, ids[:, 1]))
    dist.barrier()
    dist.destroy_process_group()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < WORLD,
    reason=f"needs {WORLD} CUDA GPUs",
)
@pytest.mark.parametrize("per_host", [WORLD, 2], ids=["one-host", "two-hosts"])
@pytest.mark.parametrize("layout", ["peer", "host", "numa"])
def test_in_place_tables_per_host(layout, per_host):
    import torch.multiprocessing as mp

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(_worker, args=(port, layout, per_host), nprocs=WORLD, join=True)
