"""Unit tests for lossless decode host-path optimizations:
- SGLANG_OPT_DECODE_ASYNC_DST_PAGES (side-stream, zero-generation, fused D2H dst_pages)
- SGLANG_OPT_DECODE_FAST_BATCH_PREP (NumPy pinned buffer writes, filter ring, SWA gating)
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import yaml

pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.disaggregation.pull.api import ChunkReady
from decoupled_engine.srt.disaggregation.symmetric import export_table
from decoupled_engine.srt.disaggregation.symmetric.import_queue import ImportQueue
from decoupled_engine.srt.environ import envs
from decoupled_engine.srt.managers.schedule_batch import ScheduleBatch
from decoupled_engine.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from decoupled_engine.srt.mem_cache.base_prefix_cache import ComponentType
from decoupled_engine.srt.speculative.dflash_info_v2 import DFlashDraftInputV2


class _FakeSubAlloc(PagedTokenToKVPoolAllocator):
    def __init__(self) -> None:
        self.gen_calls = 0

    def generation_of(self, page_indices):
        self.gen_calls += 1
        return [7 for _ in page_indices]


class DeepSeekV4FakeKVCache:
    def __init__(self, *, swa_page_size: int) -> None:
        self.swa_page_size = swa_page_size
        self._unified_kv = False
        self.compression_ratios = [1, 2, 4, 128]
        self._stage_start = 0
        self._stage_end = 4


class _FakeAllocator:
    def __init__(
        self,
        *,
        full_to_swa: torch.Tensor,
        page_size: int,
        swa_page_size: int,
    ) -> None:
        self.full_attn_allocator = _FakeSubAlloc()
        self.swa_attn_allocator = _FakeSubAlloc()
        self._full_to_swa = full_to_swa
        self.page_size = page_size
        self._kvcache = DeepSeekV4FakeKVCache(swa_page_size=swa_page_size)
        self.translate_swa_lens: list[int] = []

    def get_kvcache(self):
        return self._kvcache

    def translate_kv_indices_for_transfer(self, kv_indices: torch.Tensor) -> torch.Tensor:
        return kv_indices

    def translate_loc_from_full_to_swa(self, kv_indices: torch.Tensor) -> torch.Tensor:
        self.translate_swa_lens.append(int(kv_indices.numel()))
        return self._full_to_swa[kv_indices.to(torch.int64)]


def test_env_flags_default_off_and_enabled_in_v41_yaml(monkeypatch):
    monkeypatch.delenv("SGLANG_OPT_DECODE_ASYNC_DST_PAGES", raising=False)
    monkeypatch.delenv("SGLANG_OPT_DECODE_FAST_BATCH_PREP", raising=False)
    assert envs.SGLANG_OPT_DECODE_ASYNC_DST_PAGES.get() is False
    assert envs.SGLANG_OPT_DECODE_FAST_BATCH_PREP.get() is False

    repo_root = Path(__file__).resolve().parents[2]
    cfg = yaml.safe_load((repo_root / "examples/gb300/v41-flash.yaml").read_text())
    dec_env = cfg["roles"]["decode"]["engine_env"]
    assert dec_env["SGLANG_OPT_DECODE_ASYNC_DST_PAGES"] == 1
    assert dec_env["SGLANG_OPT_DECODE_FAST_BATCH_PREP"] == 1


@pytest.mark.parametrize("swa_page_size", [256, 128])
@pytest.mark.parametrize("swa_skip_before", [0, 512, 1024, 2048])
@pytest.mark.parametrize("swa_dtype", [torch.int32, torch.int64])
def test_dst_pages_fast_reader_d2h_equivalence_and_zero_generations(
    swa_page_size: int, swa_skip_before: int, swa_dtype: torch.dtype
):
    page_size = 256
    total_tokens = 2048
    # Build page-aligned FULL token row (int32, like ReqToTokenPool) and
    # page-aligned full->swa mapping (int32 or int64).
    full_page_ids = [11, 3, 27, 5, 19, 41, 7, 13]
    row = torch.empty((1, total_tokens), dtype=torch.int32)
    full_to_swa = torch.zeros((64 * page_size,), dtype=swa_dtype)
    swa_cursor = 100
    for p_idx, full_pid in enumerate(full_page_ids):
        base = full_pid * page_size
        row[0, p_idx * page_size : (p_idx + 1) * page_size] = torch.arange(
            base, base + page_size, dtype=torch.int32
        )
        for sub in range(page_size // swa_page_size):
            swa_base = swa_cursor * swa_page_size
            swa_cursor += 1
            s0 = base + sub * swa_page_size
            full_to_swa[s0 : s0 + swa_page_size] = torch.arange(
                swa_base, swa_base + swa_page_size, dtype=swa_dtype
            )

    req_pool = SimpleNamespace(req_to_token=row)
    req = SimpleNamespace(req_pool_idx=0, origin_input_ids=[1] * total_tokens)

    alloc_legacy = _FakeAllocator(
        full_to_swa=full_to_swa, page_size=page_size, swa_page_size=swa_page_size
    )
    alloc_fast = _FakeAllocator(
        full_to_swa=full_to_swa, page_size=page_size, swa_page_size=swa_page_size
    )

    legacy = export_table.dst_pages_for_range(
        req_to_token_pool=req_pool,
        token_to_kv_pool_allocator=alloc_legacy,
        req=req,
        token_start=256,
        token_end=1536,
        page_size=page_size,
        swa_skip_before=swa_skip_before,
        fast_reader_d2h=False,
    )
    fast = export_table.dst_pages_for_range(
        req_to_token_pool=req_pool,
        token_to_kv_pool_allocator=alloc_fast,
        req=req,
        token_start=256,
        token_end=1536,
        page_size=page_size,
        swa_skip_before=swa_skip_before,
        fast_reader_d2h=True,
    )

    assert fast == legacy
    assert set(fast.keys()) == {"full", "swa", "c4", "c128", "c1", "c2"}
    # Legacy called generation_of on FULL and (when live SWA exists) on SWA.
    assert alloc_legacy.full_attn_allocator.gen_calls == 1
    assert alloc_legacy.swa_attn_allocator.gen_calls == (1 if swa_skip_before < 1536 else 0)
    # Fast path never calls generation_of at all.
    assert alloc_fast.full_attn_allocator.gen_calls == 0
    assert alloc_fast.swa_attn_allocator.gen_calls == 0
    # Fast path translates only 1 rep per SWA page instead of every token.
    if swa_skip_before < 1536:
        assert len(alloc_fast.translate_swa_lens) == 1
        assert alloc_fast.translate_swa_lens[0] * swa_page_size == alloc_legacy.translate_swa_lens[0]
    else:
        assert alloc_fast.translate_swa_lens == []


def test_import_queue_dst_pages_fn_respects_flag(monkeypatch):
    page_size = 256
    row = torch.arange(0, 1024, dtype=torch.int32).unsqueeze(0)
    full_to_swa = torch.arange(0, 2048, dtype=torch.int64)
    alloc = _FakeAllocator(
        full_to_swa=full_to_swa, page_size=page_size, swa_page_size=page_size
    )
    iq = object.__new__(ImportQueue)
    iq.req_to_token_pool = SimpleNamespace(req_to_token=row)
    iq.token_to_kv_pool_allocator = alloc
    iq.page_size = page_size
    iq._dst_pages_stream = None

    req = SimpleNamespace(
        req_pool_idx=0,
        origin_input_ids=[1] * 1024,
        import_prefix_len=0,
        import_swa_skip_before=0,
    )
    chunk = ChunkReady(
        transfer_id=1,
        chunk_seq=0,
        token_start=0,
        token_end=1024,
        pools=[],
        tier="gpu",
        is_last=False,
    )

    monkeypatch.setenv("SGLANG_OPT_DECODE_ASYNC_DST_PAGES", "0")
    fn_off = iq._dst_pages_fn(req)
    out_off = fn_off(chunk)
    assert alloc.full_attn_allocator.gen_calls == 1

    alloc.full_attn_allocator.gen_calls = 0
    alloc.swa_attn_allocator.gen_calls = 0
    monkeypatch.setenv("SGLANG_OPT_DECODE_ASYNC_DST_PAGES", "1")
    fn_on = iq._dst_pages_fn(req)
    out_on = fn_on(chunk)
    assert out_on == out_off
    assert alloc.full_attn_allocator.gen_calls == 0
    assert alloc.swa_attn_allocator.gen_calls == 0


def test_dflash_prepare_for_decode_fast_batch_prep_equivalence(monkeypatch):
    reqs = []
    for i in range(17):
        r = SimpleNamespace(
            kv=SimpleNamespace(
                kv_allocated_len=256 * (i + 1),
                kv_committed_len=256 * (i + 1) - 10 + (i % 5),
            ),
            sampling_params=SimpleNamespace(top_k=1024 if i % 3 else 64),
            decode_batch_idx=0,
        )
        reqs.append(r)

    def _run(flag_val: str):
        monkeypatch.setenv("SGLANG_OPT_DECODE_FAST_BATCH_PREP", flag_val)
        for r in reqs:
            r.decode_batch_idx = 0
            r.kv.kv_allocated_len = 256 * (reqs.index(r) + 1)
        di = DFlashDraftInputV2.create_idle_input(device="cpu")
        batch = SimpleNamespace(
            device="cpu",
            reqs=reqs,
            batch_size=lambda: len(reqs),
            maybe_evict_swa=lambda: None,
            token_to_kv_pool_allocator=SimpleNamespace(page_size=256),
            tree_cache=SimpleNamespace(),
            req_to_token_pool=SimpleNamespace(),
            req_pool_indices=torch.arange(len(reqs), dtype=torch.int64),
            seq_lens_cpu=None,
            seq_lens_sum=None,
        )
        captured = {}

        def _fake_alloc(*args, **kwargs):
            captured["cur"] = kwargs["cur_kv_lens_cpu"].clone()
            captured["nxt"] = kwargs["nxt_kv_lens_cpu"].clone()
            captured["needed"] = kwargs["num_needed_tokens"]

        with (
            patch(
                "decoupled_engine.srt.speculative.dflash_info_v2.get_spec",
                return_value=SimpleNamespace(speculative_num_draft_tokens=5),
            ),
            patch(
                "decoupled_engine.srt.speculative.dflash_info_v2.alloc_for_spec_decode",
                side_effect=_fake_alloc,
            ),
        ):
            di.prepare_for_decode(batch)
        return (
            batch.seq_lens_cpu.clone(),
            batch.seq_lens_sum,
            di.nxt_kv_lens_cpu.clone(),
            di.nxt_kv_lens_sum,
            di.max_top_k,
            di.uniform_top_k_value,
            captured,
        )

    res_off = _run("0")
    res_on = _run("1")
    assert torch.equal(res_off[0], res_on[0])
    assert res_off[1] == res_on[1]
    assert torch.equal(res_off[2], res_on[2])
    assert res_off[3] == res_on[3]
    assert res_off[4] == res_on[4]
    assert res_off[5] == res_on[5]
    assert torch.equal(res_off[6]["cur"], res_on[6]["cur"])
    assert torch.equal(res_off[6]["nxt"], res_on[6]["nxt"])
    assert res_off[6]["needed"] == res_on[6]["needed"]


def test_swa_eviction_trigger_page_aligned_gating(monkeypatch):
    sb = object.__new__(ScheduleBatch)
    sb.forward_iter = 10
    sb.tree_cache = SimpleNamespace(
        page_size=256,
        supports_prefix_sharing=lambda: True,
    )

    def _mk_req(seqlen: int, evicted: int, dead_lo: int):
        return SimpleNamespace(
            seqlen=seqlen,
            kv=SimpleNamespace(
                get_evicted_seqlen=lambda ct: evicted,
                swa_dead_lo=lambda ps: dead_lo,
            ),
        )

    window = 2048
    interval = 128

    monkeypatch.setenv("SGLANG_OPT_DECODE_FAST_BATCH_PREP", "0")
    trig_off = sb._swa_eviction_trigger(window, interval)
    monkeypatch.setenv("SGLANG_OPT_DECODE_FAST_BATCH_PREP", "1")
    trig_on = sb._swa_eviction_trigger(window, interval)

    # 1. Partial page (seqlen-1-window = 180 >= 128, but floor(180/256)*256 == 0 == evicted):
    # legacy enters and no-ops; fast trigger skips.
    r_noop = _mk_req(seqlen=window + 181, evicted=0, dead_lo=0)
    assert trig_off(r_noop) is True
    assert trig_on(r_noop) is False

    # 2. Whole page ready (seqlen-1-window = 256 -> floor = 256 > 0): both trigger.
    r_due = _mk_req(seqlen=window + 257, evicted=0, dead_lo=0)
    assert trig_off(r_due) is True
    assert trig_on(r_due) is True

    # 3. swa_dead_lo > evicted: must STILL trigger so evicted_seqlen advances identically.
    r_dead = _mk_req(seqlen=window + 181, evicted=0, dead_lo=256)
    assert trig_off(r_dead) is True
    assert trig_on(r_dead) is True


def test_filter_keep_indices_ring_growth_and_wraparound(monkeypatch):
    monkeypatch.setenv("SGLANG_OPT_DECODE_FAST_BATCH_PREP", "1")
    sb = object.__new__(ScheduleBatch)
    sb.device = "cpu"
    for step, keep in enumerate(
        [
            [0, 2, 4],
            [1, 3, 5, 7],
            list(range(0, 80, 2)),
            list(range(100)),
            [0],
            [2, 9, 15],
        ]
    ):
        t = sb._make_filter_keep_indices_device(keep)
        assert t.dtype == torch.int64
        assert t.tolist() == keep
