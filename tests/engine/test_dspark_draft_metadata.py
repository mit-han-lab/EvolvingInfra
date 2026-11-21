# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""The DSpark draft block's attention metadata prep reads no device lengths on the host.

DSpark publishes no host sequence lengths, so the draft runner's prep gets CUDA
lengths only. The prep runs through the metadata glue graph (one CUDA graph per
batch size); a host read of the lengths aborts that capture and blocks the host on
the previous step's GPU work every decode step.

Needs torch and the engine (``decoupled_engine``); the capture test skips without a GPU.
"""

import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.layers.attention.deepseek_v4_backend import (  # noqa: E402
    DeepseekV4AttnBackend,
)

BLOCK = 4


def _draft_backend(device):
    """The draft block prep's own state; the prefill metadata builder records its inputs."""
    backend = types.SimpleNamespace(
        device=device,
        page_size=256,
        draft_metadata_glued=True,
        _draft_extend_lens={},
        prefill_calls=[],
    )
    for name in ("_move_to_device", "_draft_block_extend_lens"):
        setattr(backend, name, types.MethodType(getattr(DeepseekV4AttnBackend, name), backend))

    def init_forward_metadata_prefill(**kwargs):
        backend.prefill_calls.append(kwargs)
        return kwargs

    backend.init_forward_metadata_prefill = init_forward_metadata_prefill
    return backend


def _prep(backend, seq_lens):
    bs = seq_lens.shape[0]
    return DeepseekV4AttnBackend.init_forward_metadata_dspark_draft_block(
        backend,
        max_seq_len=1 << 20,
        req_pool_indices=torch.arange(bs, dtype=torch.int32, device=seq_lens.device),
        seq_lens=seq_lens,
        seq_lens_cpu=None,
        out_cache_loc=torch.zeros(bs * BLOCK, dtype=torch.int64, device=seq_lens.device),
        block_size=BLOCK,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_draft_block_prep_captures_in_a_cuda_graph_without_host_lengths():
    backend = _draft_backend("cuda")
    seq_lens = torch.tensor([300, 517, 1024], dtype=torch.int64, device="cuda")
    _prep(backend, seq_lens)  # the glue graph's warm-up: caches this batch size's extend lengths
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _prep(backend, seq_lens)

    seq_lens.copy_(torch.tensor([40, 41, 42], device="cuda"))
    graph.replay()
    torch.cuda.synchronize()
    assert captured["seq_lens"].tolist() == [44, 45, 46]
    assert captured["extend_seq_lens"].tolist() == [BLOCK] * 3
    assert captured["extend_seq_lens_cpu"] == [BLOCK] * 3
    assert captured["num_tokens"] == 3 * BLOCK


def test_draft_block_prep_keeps_host_lengths_of_cpu_tensors():
    backend = _draft_backend("cpu")
    backend.draft_metadata_glued = False
    backend._move_to_device = lambda lens: torch.tensor(lens, dtype=torch.int32)
    out = _prep(backend, torch.tensor([7, 9], dtype=torch.int64))
    assert out["seq_lens_cpu"] == [7 + BLOCK, 9 + BLOCK]
    assert out["seq_lens"].tolist() == [7 + BLOCK, 9 + BLOCK]
    assert out["extend_seq_lens_cpu"] == [BLOCK, BLOCK]
