# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""An idle DP rank's dummy request in a MAX_LEN prefill-graph step (ForwardBatch.prepare_mlp_sync_batch).

With breakable prefill graphs under DP attention, every rank pads a prefill step to one captured token bucket, and an
empty rank fabricates one request of that many tokens. Its device fields used to be built from host lists
(torch.tensor([n], device=...)). Each such tensor is a pageable host-to-device copy, which holds the scheduler thread
until the forward stream drains. The previous forward waits in MegaMoE for every rank's launches, so the idle ranks
could start launching only after the whole previous step, and every step boundary left the GPUs idle. The fields must
be filled on the device and keep their values and dtypes.
"""
import sys
import types
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.model_executor import forward_batch_info as fbi  # noqa: E402

BUCKETS = [256, 512, 1024]  # captured prefill-graph token counts per rank
TOKENS = [0, 0, 300, 0]  # this rank (DP slot 1) has no request; slot 2 has 300 tokens


@pytest.fixture
def sync_step(monkeypatch):
    """Run prepare_mlp_sync_batch on DP slot 1 of 4 with its collaborators stubbed. The padding mode starts as
    SUM_LEN and becomes MAX_LEN for the prefill graph, as on a V4.1 prefill worker."""
    monkeypatch.setattr(fbi, "get_parallel", lambda: SimpleNamespace(attn_tp_size=1))
    prefill = SimpleNamespace(bs=BUCKETS)
    graph = SimpleNamespace(cuda_graph_config=SimpleNamespace(prefill=prefill))
    monkeypatch.setattr(fbi, "get_exec", lambda: SimpleNamespace(graph=graph))
    monkeypatch.setattr(fbi.DpPaddingMode, "get_dp_padding_mode", classmethod(lambda cls, extend, n: cls.SUM_LEN))
    monkeypatch.setattr(fbi, "prefill_graph_tolerates_sum_len", lambda: False)
    monkeypatch.setattr(fbi, "_mega_moe_materializes_idle_rank", lambda batch: False)
    monkeypatch.setattr(fbi, "dp_slot_in", lambda per_rank: 1)
    monkeypatch.setattr(fbi, "set_dp_buffer_len_from_batch", lambda batch: None)
    monkeypatch.setattr(fbi, "set_is_extend_in_batch", lambda extend: None)
    monkeypatch.setattr(fbi, "mambaish_config", lambda config: None)
    monkeypatch.setattr(fbi, "_is_cpu", True)  # no pinned host memory without a GPU
    padded = []
    monkeypatch.setattr(fbi.ForwardBatch, "_pad_inputs_to_size", lambda self, runner, n, bs: padded.append((n, bs)))
    tbo = types.ModuleType("decoupled_engine.srt.batch_overlap.two_batch_overlap")
    tbo.TboForwardBatchPreparer = SimpleNamespace(prepare=lambda **kwargs: None)
    monkeypatch.setitem(sys.modules, tbo.__name__, tbo)
    runner = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace()),
        is_draft_worker=False,
        attn_tp_sequence_sharded=lambda n: False,
        attn_backend=SimpleNamespace(late_layer_num_tokens=lambda batch: None),
    )

    def run(with_cpu_seq_lens):
        batch = object.__new__(fbi.ForwardBatch)
        batch.forward_mode = fbi.ForwardMode.IDLE
        batch.batch_size = 0
        batch.is_extend_in_batch = True
        batch.can_run_dp_prefill_cuda_graph = True
        batch.global_num_tokens_cpu = list(TOKENS)
        batch.global_num_tokens_for_logprob_cpu = list(TOKENS)
        batch.global_num_tokens_gpu = torch.zeros(len(TOKENS), dtype=torch.int64)
        batch.seq_lens = torch.zeros(0, dtype=torch.int64)
        batch.orig_seq_lens = torch.zeros(0, dtype=torch.int32)
        batch.seq_lens_cpu = torch.zeros(0, dtype=torch.int64) if with_cpu_seq_lens else None
        batch.seq_lens_sum = 0
        built = []
        real_tensor = torch.tensor

        def tensor(data, *args, **kwargs):
            built.append(kwargs.get("device"))
            return real_tensor(data, *args, **kwargs)

        with monkeypatch.context() as m:
            m.setattr(fbi.torch, "tensor", tensor)
            batch.prepare_mlp_sync_batch(runner)
        return batch, built, padded

    return run


def test_idle_rank_dummy_request_is_filled_on_the_device(sync_step):
    batch, built, padded = sync_step(with_cpu_seq_lens=True)
    # Every rank pads to the 512-token bucket, and the idle rank runs one 512-token request.
    assert batch.dp_padding_mode.is_max_len() and batch.global_num_tokens_cpu == [512] * 4
    assert batch.forward_mode == fbi.ForwardMode.EXTEND and batch._original_forward_mode == fbi.ForwardMode.IDLE
    assert batch.batch_size == 1 and padded == [(512, 1)] and batch.global_num_token_non_padded_cpu == 0
    # No host list becomes a tensor on the batch's device. The host-built tensors are the CPU copy of seq_lens and
    # the per-rank token counts (pinned on a GPU host, then copied without blocking).
    assert [d for d in built if d is not None] == []
    assert batch.extend_num_tokens == 512 and batch.seq_lens_sum == 512
    for name, dtype, value in [("extend_seq_lens", torch.int32, 512), ("seq_lens", torch.int64, 512),
                               ("orig_seq_lens", torch.int32, 512), ("extend_prefix_lens", torch.int64, 0),
                               ("extend_start_loc", torch.int32, 0), ("seq_lens_cpu", torch.int64, 512)]:
        t = getattr(batch, name)
        assert t.dtype == dtype and t.tolist() == [value], name
    assert batch.extend_prefix_lens_cpu == [0] and batch.extend_seq_lens_cpu == [512]
    assert batch.extend_logprob_start_lens_cpu == [0]


def test_no_cpu_seq_lens_stays_none(sync_step):
    batch, built, _ = sync_step(with_cpu_seq_lens=False)
    assert batch.seq_lens_cpu is None and batch.seq_lens.tolist() == [512]
    assert [d for d in built if d is not None] == []
