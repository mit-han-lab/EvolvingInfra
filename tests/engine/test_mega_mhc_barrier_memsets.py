# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""SGLANG_OPT_DROP_MEGA_MHC_BARRIER_MEMSETS: a full CUDA graph loses the memset nodes that zero
DeepGEMM mega mHC's split barriers (2 rows at a 2 MiB pitch) in front of the mHC kernels, and
those kernels keep the memset's dependencies.

CPU: the graph edit on a fake driver. GPU: a captured graph with such a memset between two
kernels replays without it, in the same order. Needs torch and the engine."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")
from decoupled_engine.srt.model_executor.runner_backend import (  # noqa: E402
    full_cuda_graph_backend as fb,
)

BARRIERS = (2, 16384 * 128, 0)  # height, pitch, value
MHC = "_ZN9deep_gemm19sm100_mega_mhc_implILj5120ELj27ELj152ELb1ELb1ELb1ELj32EEEv"


class FakeDriver:
    """Nodes are ints: id -> ("kernel", name) or ("memset", (height, pitch, value))."""

    CUgraphNodeType = SimpleNamespace(CU_GRAPH_NODE_TYPE_KERNEL="kernel", CU_GRAPH_NODE_TYPE_MEMSET="memset")

    def __init__(self, nodes, edges):
        self.nodes, self.edges = dict(nodes), set(edges)

    def cuGraphGetNodes(self, graph, count):
        return 0, sorted(self.nodes) if count else None, len(self.nodes)

    def cuGraphGetEdges(self, graph, count):
        edges = sorted(self.edges)
        return 0, [s for s, _ in edges], [d for _, d in edges], None, len(edges)

    def cuGraphNodeGetType(self, node):
        return 0, self.nodes[node][0]

    def cuGraphMemsetNodeGetParams(self, node):
        height, pitch, value = self.nodes[node][1]
        return 0, SimpleNamespace(height=height, pitch=pitch, value=value)

    def cuGraphKernelNodeGetParams(self, node):
        return 0, SimpleNamespace(func=node, kern=0)

    def cuFuncGetName(self, func):
        return 0, self.nodes[func][1].encode()

    def cuGraphDestroyNode(self, node):
        del self.nodes[node]
        self.edges = {e for e in self.edges if node not in e}
        return (0,)

    def cuGraphAddDependencies(self, graph, src, dst, edge_data, count):
        assert count == 1 and edge_data is None and (src[0], dst[0]) not in self.edges
        self.edges.add((src[0], dst[0]))
        return (0,)


def test_only_barrier_memsets_in_front_of_mhc_kernels_are_dropped():
    nodes = {
        1: ("kernel", "gemm"),
        2: ("memset", BARRIERS),
        3: ("kernel", MHC),
        4: ("memset", BARRIERS),  # between two mHC kernels
        5: ("kernel", MHC),
        6: ("memset", (1, 4096, 0)),  # another memset: kept
        7: ("kernel", "gemm"),
        8: ("memset", BARRIERS),  # its dependent is no mHC kernel: kept
        9: ("kernel", "gemm"),
    }
    drv = FakeDriver(nodes, [(i, i + 1) for i in range(1, 9)])
    assert fb.drop_mega_mhc_barrier_memsets("graph", drv) == 2
    assert sorted(drv.nodes) == [1, 3, 5, 6, 7, 8, 9]
    assert drv.edges == {(1, 3), (3, 5), (5, 6), (6, 7), (7, 8), (8, 9)}


def test_a_memset_without_dependencies_leaves_its_kernel_a_root():
    drv = FakeDriver({1: ("memset", BARRIERS), 2: ("kernel", MHC), 3: ("kernel", "gemm")}, [(1, 2), (3, 2)])
    assert fb.drop_mega_mhc_barrier_memsets("graph", drv) == 1
    assert drv.edges == {(3, 2)}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_captured_graph_replays_in_order_without_the_memset(monkeypatch):
    rt = pytest.importorskip("cuda.bindings.runtime")
    # torch's elementwise kernels stand in for the mHC kernel.
    monkeypatch.setattr(fb, "_MEGA_MHC_KERNEL", "elementwise")
    barriers = torch.full((2, 16384, 128), 7, dtype=torch.uint8, device="cuda")
    x = torch.zeros(4096, device="cuda")
    x.add_(1).mul_(2).zero_()  # load the kernels before the capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph, stream=torch.cuda.Stream()):
        x.add_(1)
        stream = torch.cuda.current_stream().cuda_stream
        (err,) = rt.cudaMemset2DAsync(barriers.data_ptr(), 16384 * 128, 0, 3 * 128, 2, stream)
        assert int(err) == 0
        x.mul_(2)
    raw = graph.raw_cuda_graph()
    assert fb.drop_mega_mhc_barrier_memsets(raw) == 1
    graph.instantiate()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.all(x == 2), "the multiply ran after the add"
    assert torch.all(barriers == 7), "no memset ran"
