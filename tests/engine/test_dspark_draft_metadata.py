# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""The DSpark draft block's attention metadata prep runs as one graph replay per step.

DSpark publishes no host sequence lengths, so the draft runner's prep gets CUDA
lengths only. The prep runs through the metadata glue graph (one CUDA graph per
batch size); a host read of the lengths aborts that capture and blocks the host on
the previous step's GPU work every decode step. Under DP attention a rank's batch
is padded to the group's bucket; such a padded replay takes the glue graph too.

Needs torch and the engine (``decoupled_engine``); the capture test skips without a GPU.
"""

import contextlib
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.layers.attention.deepseek_v4_backend import (  # noqa: E402
    DeepseekV4AttnBackend,
)
from decoupled_engine.srt.model_executor.forward_batch_info import ForwardMode  # noqa: E402
from decoupled_engine.srt.model_executor.runner.decode_cuda_graph_runner import (  # noqa: E402
    DecodeCudaGraphRunner,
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


class _Glue:
    """The metadata glue graph's interface: records which replays it serves."""

    disabled = False

    def __init__(self):
        self.served = []

    def run(self, attn_backend, fb_view, key):
        self.served.append(fb_view.out_cache_loc.clone())

    def note_not_routed(self):
        pass


def _draft_runner(max_bs=8):
    """A DSpark draft runner whose backend declared its prep host-free."""
    runner = types.SimpleNamespace(
        _metadata_glue=_Glue(),
        _draft_metadata_glue=True,
        _target_metadata_glue=False,
        _skip_glued_replay_view=False,
        enable_two_batch_overlap=False,
        enable_pdmux=False,
        model_runner=types.SimpleNamespace(lora_manager=None),
        captured_req_width=BLOCK,
        seq_len_fill_value=1,
        capture_forward_mode=ForwardMode.TARGET_VERIFY,
        is_encoder_decoder=False,
        eager_preps=[],
        buffers=types.SimpleNamespace(
            input_ids=torch.zeros(max_bs * BLOCK, dtype=torch.int64),
            positions=torch.zeros(max_bs * BLOCK, dtype=torch.int64),
            req_pool_indices=torch.zeros(max_bs, dtype=torch.int64),
            seq_lens=torch.ones(max_bs, dtype=torch.int64),
            seq_lens_cpu=torch.ones(max_bs, dtype=torch.int64),
            out_cache_loc=torch.zeros(max_bs * BLOCK, dtype=torch.int64),
            encoder_lens=None,
            mamba_track_indices=None,
        ),
    )
    backend = types.SimpleNamespace(
        init_forward_metadata_out_graph=lambda fb_view: runner.eager_preps.append(fb_view)
    )
    runner._replay_attn_backend = lambda: backend
    runner._global_num_tokens_for_graph = lambda num_tokens: None
    runner._prep_attention_variant = lambda variant: contextlib.nullcontext()
    for name in (
        "_init_replay_attn_metadata_from_view",
        "_glues_padded_replay",
        "_glue_draft_inputs",
    ):
        fn = getattr(DecodeCudaGraphRunner, name, None)
        if fn is not None:
            setattr(runner, name, types.MethodType(fn, runner))
    return runner


def test_padded_draft_replay_runs_its_prep_through_the_glue_graph():
    runner = _draft_runner()
    raw_bs, bs = 3, 4
    step_slots = torch.arange(1, raw_bs * BLOCK + 1)
    # fill_from: the step's slots, then the padded rows reset to slot 0
    runner.buffers.out_cache_loc[: raw_bs * BLOCK] = step_slots
    forward_batch = types.SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY,
        out_cache_loc=step_slots.clone(),
        seq_lens_sum=None,
        seq_lens_cpu=None,
        max_seq_len_host=None,
        out_cache_loc_virtual=None,
        kv_loc_plan=None,
        kv_loc_cols=None,
        max_seq_len_override=None,
        spec_info=None,
        lora_ids=None,
        can_run_decode_cuda_graph=True,
    )
    DecodeCudaGraphRunner._init_replay_attn_metadata(
        runner,
        forward_batch,
        raw_bs=raw_bs,
        bs=bs,
        num_tokens=bs * BLOCK,
        glue_key=(bs, "draft"),
        early_staged=False,
        attention_variant=None,
    )
    assert runner.eager_preps == [], "the padded replay ran its prep eagerly"
    (out_cache_loc,) = runner._metadata_glue.served
    # the padded rows read slot 0, as the eager prep pads them
    assert out_cache_loc.tolist() == step_slots.tolist() + [0] * BLOCK
