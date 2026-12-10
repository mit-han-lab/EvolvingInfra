"""Unit tests for Memory Engine v2 (Mooncake Shared L2 + Direct Host->GPU RDMA,
Lookahead Async Prefetch, Decode Delta-Only Output Sharing, SWA ΔR != 0
Checkpointing, and Belady-Optimal R-Weighted Eviction).
"""

from __future__ import annotations

import json
from pathlib import Path
import types
from unittest import mock

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.arg_groups import symmetric_defaults as sd
from decoupled_engine.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    PoolTransferResult,
)
from decoupled_engine.srt.mem_cache.hybrid_cache.linker_pool_assembler import (
    DevicePoolEntry,
    DevicePoolGroup,
)
from decoupled_engine.srt.mem_cache.radix_cache import RadixKey
from decoupled_engine.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import (
    MooncakeDirectLinker,
)
from decoupled_engine.srt.mem_cache.storage.mooncake_store.mooncake_store import (
    MooncakeStore,
    register_tensor_row_chunked,
)
from decoupled_engine.srt.mem_cache.unified_cache.components import (
    ComponentType,
    ExternalLinkerLoadPhase,
    LinkerTransferPhase,
)
from decoupled_engine.srt.mem_cache.unified_cache.retention_order import (
    r_weighted_eviction_key,
)
from decoupled_engine.srt.mem_cache.unified_cache.unified_cache_linker import (
    UnifiedCacheLinkerWrapper,
)
from decoupled_engine.srt.mem_cache.utils import get_storage_hash_str


# ---------------------------------------------------------------------------
# 1. Row-aligned <4 GiB Mooncake MR registration
# ---------------------------------------------------------------------------


def test_register_tensor_row_chunked_single_and_multi_region():
    calls = []

    class FakeStore:
        def register_buffer(self, ptr, nbytes):
            calls.append((ptr, nbytes))
            return 0

    store = FakeStore()
    # Small tensor: registered in a single call.
    small = torch.zeros((4, 16), dtype=torch.uint8)
    assert register_tensor_row_chunked(store, small, mr_limit=1024 * 1024 * 2) == 1
    assert len(calls) == 1
    assert calls[0] == (small.data_ptr(), small.nbytes)

    # Multi-chunk tensor: strictly row-aligned chunks below mr_limit - headroom.
    calls.clear()
    # 10 rows x 1 MiB = 10 MiB, mr_limit = 4 MiB -> max_chunk = 3 MiB -> 3 rows/chunk -> 4 chunks (3,3,3,1)
    big = torch.zeros((10, 1024 * 1024), dtype=torch.uint8)
    n_regions = register_tensor_row_chunked(store, big, mr_limit=4 * 1024 * 1024)
    assert n_regions == 4
    assert [sz for _, sz in calls] == [
        3 * 1024 * 1024,
        3 * 1024 * 1024,
        3 * 1024 * 1024,
        1 * 1024 * 1024,
    ]
    # Contiguous pointers covering the full tensor with zero overlap/gap.
    expected_ptr = big.data_ptr()
    for ptr, sz in calls:
        assert ptr == expected_ptr
        expected_ptr += sz
    assert expected_ptr == big.data_ptr() + big.nbytes


def test_register_tensor_row_chunked_raises_on_error():
    class FailStore:
        def register_buffer(self, ptr, nbytes):
            return -1

    t = torch.zeros((4, 8), dtype=torch.uint8)
    with pytest.raises(RuntimeError, match="Failed to register"):
        register_tensor_row_chunked(FailStore(), t)


# ---------------------------------------------------------------------------
# 2. MooncakeStore.batch_exists_v2 full_prefix_pages + SWA branch replay
# ---------------------------------------------------------------------------


def test_batch_exists_v2_reports_full_prefix_pages_independently_of_swa():
    store = object.__new__(MooncakeStore)
    store.config_prefix = None
    store.is_mla_backend = True
    store.mla_suffix = ""
    store.mha_suffix = "0"
    store.should_split_heads = False
    store.dcp_size = 1
    store.enable_pp = False
    store.pp_size = 1
    store.pp_rank = 0
    store.mem_pool_host = types.SimpleNamespace(kv_buffer=None, page_size=256)

    c1_entry = DevicePoolEntry(
        name=PoolName.DEEPSEEK_V4_C1,
        indices_from_pool=PoolName.KV,
        device_pool=None,
        components=[[torch.zeros((8, 64), dtype=torch.uint8)]],
        layer_mapping={0: 0},
        page_size=4,
        rows_are_pages=True,
    )
    swa_entry = DevicePoolEntry(
        name=PoolName.SWA,
        indices_from_pool=PoolName.SWA,
        device_pool=None,
        components=[[torch.zeros((8, 64), dtype=torch.uint8)]],
        layer_mapping={0: 0},
        page_size=4,
        rows_are_pages=True,
    )
    store.registered_pools = {
        PoolName.DEEPSEEK_V4_C1: c1_entry,
        PoolName.SWA: swa_entry,
    }

    # Case A: FULL exists on pages 0..4 (5 pages), SWA missing on all 5 (interior branch).
    present = {f"k{i}__deepseek_v4_c1" for i in range(5)}
    store._batch_exist = lambda keys: [1 if k in present else 0 for k in keys]
    transfers = [
        PoolTransfer(
            name=PoolName.DEEPSEEK_V4_C1,
            keys=[f"k{i}" for i in range(6)],
            hit_policy=PoolHitPolicy.ALL_PAGES,
        ),
        PoolTransfer(
            name=PoolName.SWA,
            keys=["k5"],  # 1 trailing page required
            hit_policy=PoolHitPolicy.TRAILING_PAGES,
        ),
    ]
    res = store.batch_exists_v2([f"k{i}" for i in range(6)], transfers)
    assert res.kv_hit_pages == 0
    assert res.restorable_prefix_pages == []
    assert res.full_prefix_pages == 5

    # Case B: SWA exists at page 2 (a ΔR != 0 checkpoint) and page 4 (leaf).
    present.add("k2__swa")
    present.add("k4__swa")
    res2 = store.batch_exists_v2([f"k{i}" for i in range(6)], transfers)
    assert res2.full_prefix_pages == 5
    assert res2.restorable_prefix_pages == [3, 5]
    assert res2.kv_hit_pages == 5


# ---------------------------------------------------------------------------
# 3. MooncakeDirectLinker whole-batch load, lookahead prefetch, delta offload
# ---------------------------------------------------------------------------


class _DummyEvent:
    def record(self, stream=None):
        pass

    def synchronize(self):
        pass


class _FakeMooncakeStorage:
    def __init__(self, pool_group: DevicePoolGroup):
        self.mem_pool_host = pool_group
        self.registered_pools = dict(pool_group.entry_map)
        self.mla_suffix = ""
        self.mha_suffix = ""
        self.store = types.SimpleNamespace(register_buffer=lambda p, n: 0)
        self.stored: dict[tuple[PoolName, str], torch.Tensor] = {}
        self.get_calls = 0
        self.put_calls = 0
        self.exist_calls = 0

    def batch_exists_v2(self, page_keys, transfers):
        self.exist_calls += 1
        full_pools = [
            t for t in transfers if t.hit_policy == PoolHitPolicy.ALL_PAGES
        ]
        swa_pools = [
            t for t in transfers if t.hit_policy == PoolHitPolicy.TRAILING_PAGES
        ]
        full_prefix = 0
        for i, k in enumerate(page_keys):
            if all((t.name, k) in self.stored for t in full_pools):
                full_prefix = i + 1
            else:
                break
        restorable = []
        for p in range(1, full_prefix + 1):
            if all(
                (t.name, page_keys[p - 1]) in self.stored for t in swa_pools
            ):
                restorable.append(p)
        return PoolTransferResult(
            kv_hit_pages=restorable[-1] if restorable else 0,
            extra_pool_hit_pages={},
            restorable_prefix_pages=restorable,
            full_prefix_pages=full_prefix,
        )

    def batch_set_v2(self, transfers, extra_info=None):
        self.put_calls += 1
        out = {}
        for t in transfers:
            pool = self.registered_pools[t.name]
            buf = pool.kv_buffer[0]
            rows = pool._rows(t.host_indices)
            res = []
            for k, row in zip(t.keys, rows):
                self.stored[(t.name, k)] = buf[row].clone()
                res.append(True)
            out[t.name] = res
        return out

    def close(self):
        pass

    def batch_get_v2(self, transfers, extra_info=None):
        self.get_calls += 1
        out = {}
        for t in transfers:
            pool = self.registered_pools[t.name]
            buf = pool.kv_buffer[0]
            rows = pool._rows(t.host_indices)
            res = []
            for k, row in zip(t.keys, rows):
                data = self.stored.get((t.name, k))
                if data is None:
                    res.append(False)
                else:
                    buf[row].copy_(data)
                    res.append(True)
            out[t.name] = res
        return out

    def close(self):
        pass


def _make_direct_linker(page_size: int = 4, num_pages: int = 32):
    full_buf = torch.zeros((num_pages, 16), dtype=torch.uint8)
    swa_buf = torch.zeros((num_pages, 16), dtype=torch.uint8)
    full_entry = DevicePoolEntry(
        name=PoolName.DEEPSEEK_V4_C1,
        indices_from_pool=PoolName.KV,
        device_pool=None,
        components=[[full_buf]],
        layer_mapping={0: 0},
        page_size=page_size,
        rows_are_pages=True,
    )
    swa_entry = DevicePoolEntry(
        name=PoolName.SWA,
        indices_from_pool=PoolName.SWA,
        device_pool=None,
        components=[[swa_buf]],
        layer_mapping={0: 0},
        page_size=page_size,
        rows_are_pages=True,
    )
    group = DevicePoolGroup(
        [full_entry, swa_entry], num_layers=2, page_size=page_size, rank_replicated=True
    )
    storage = _FakeMooncakeStorage(group)
    params = types.SimpleNamespace(
        page_size=page_size,
        pp_rank=0,
        pp_size=1,
        attn_cp_rank=0,
        attn_cp_size=1,
        attn_tp_cache_group=None,
        tp_cache_group=None,
        token_to_kv_pool_allocator=types.SimpleNamespace(get_kvcache=lambda: None),
    )
    server_args = types.SimpleNamespace(enable_linker_mla_dedup=False)
    with (
        mock.patch(
            "decoupled_engine.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker.resolve_hybrid_device_pool_group",
            return_value=group,
        ),
        mock.patch(
            "decoupled_engine.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker.get_parallel",
            return_value=types.SimpleNamespace(
                tp_rank=0, tp_size=1, attn_tp_rank=0, attn_tp_size=1, dp_rank=0, gpu_id=0
            ),
        ),
        mock.patch(
            "decoupled_engine.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker.get_model",
            return_value=types.SimpleNamespace(model_path="test-v41"),
        ),
        mock.patch(
            "decoupled_engine.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker.device_module",
            types.SimpleNamespace(Event=_DummyEvent, current_stream=lambda: None),
        ),
        mock.patch(
            "decoupled_engine.srt.mem_cache.unified_cache.unified_cache_linker.device_module",
            types.SimpleNamespace(Event=_DummyEvent, current_stream=lambda: None),
        ),
        mock.patch(
            "decoupled_engine.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker.freeze_gc",
            lambda *a, **kw: None,
        ),
    ):
        linker = MooncakeDirectLinker(
            server_args,
            params,
            components={ComponentType.FULL, ComponentType.SWA},
            extra_config={"whole_batch_load": True},
            storage=storage,
        )
        yield linker, storage, full_buf, swa_buf
        linker.close()


def test_mooncake_direct_linker_whole_batch_load_and_lookahead_prefetch():
    gen = _make_direct_linker(page_size=4, num_pages=32)
    linker, storage, full_buf, swa_buf = next(gen)
    try:
        with (
            mock.patch(
                "decoupled_engine.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker.device_module",
                types.SimpleNamespace(Event=_DummyEvent, current_stream=lambda: None),
            ),
            mock.patch(
                "decoupled_engine.srt.mem_cache.unified_cache.unified_cache_linker.device_module",
                types.SimpleNamespace(Event=_DummyEvent, current_stream=lambda: None),
            ),
            mock.patch(
                "decoupled_engine.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker.freeze_gc",
                lambda *a, **kw: None,
            ),
        ):
            # Populate pages 1, 2 in GPU buffers and offload to Shared L2.
            full_buf[1].fill_(11)
            full_buf[2].fill_(22)
            swa_buf[2].fill_(77)
            assert linker.offload(
                [
                    PoolTransfer(
                        name=PoolName.KV,
                        device_indices=torch.arange(4, 12, dtype=torch.int64),
                        keys=["p0", "p1"],
                        hit_policy=PoolHitPolicy.ALL_PAGES,
                    ),
                    PoolTransfer(
                        name=PoolName.SWA,
                        device_indices=torch.arange(8, 12, dtype=torch.int64),
                        keys=["p1"],
                        hit_policy=PoolHitPolicy.TRAILING_PAGES,
                    ),
                ]
            )
            linker.offload_queue.join()
            assert linker.pop_completed_offload() is True
            assert storage.put_calls == 1

            # Whole-batch foreground load into fresh GPU pages 5, 6 (1 batch_get_v2 call!).
            assert linker.load(
                "req-1",
                [
                    PoolTransfer(
                        name=PoolName.KV,
                        device_indices=torch.arange(20, 28, dtype=torch.int64),
                        keys=["p0", "p1"],
                        hit_policy=PoolHitPolicy.ALL_PAGES,
                    ),
                    PoolTransfer(
                        name=PoolName.SWA,
                        device_indices=torch.arange(24, 28, dtype=torch.int64),
                        keys=["p1"],
                        hit_policy=PoolHitPolicy.TRAILING_PAGES,
                    ),
                ],
            )
            idx = linker.start_layer_wise_loading()
            assert linker.finish_layer_wise_loading(idx) is True
            assert storage.get_calls == 1
            assert torch.equal(full_buf[5], torch.full((16,), 11, dtype=torch.uint8))
            assert torch.equal(full_buf[6], torch.full((16,), 22, dtype=torch.uint8))
            assert torch.equal(swa_buf[6], torch.full((16,), 77, dtype=torch.uint8))

            # Lookahead async prefetch channel into pages 7, 8!
            assert linker.stage_prefetch(
                "req-2",
                [
                    PoolTransfer(
                        name=PoolName.KV,
                        device_indices=torch.arange(28, 36, dtype=torch.int64),
                        keys=["p0", "p1"],
                        hit_policy=PoolHitPolicy.ALL_PAGES,
                    ),
                    PoolTransfer(
                        name=PoolName.SWA,
                        device_indices=torch.arange(32, 36, dtype=torch.int64),
                        keys=["p1"],
                        hit_policy=PoolHitPolicy.TRAILING_PAGES,
                    ),
                ],
            )
            fut = linker.start_prefetch_loading(ready_event=_DummyEvent())
            assert fut is not None and fut.result(timeout=5.0) is True
            assert storage.get_calls == 2
            assert torch.equal(full_buf[7], torch.full((16,), 11, dtype=torch.uint8))
            assert torch.equal(full_buf[8], torch.full((16,), 22, dtype=torch.uint8))
            assert torch.equal(swa_buf[8], torch.full((16,), 77, dtype=torch.uint8))
            stats = linker.get_stats()
            assert stats["load"] == 1 and stats["prefetch"] == 1 and stats["offload"] == 1
    finally:
        try:
            next(gen)
        except StopIteration:
            pass


def test_decode_delta_offload_hashes_match_prefill_and_frees_cleanly():
    gen = _make_direct_linker(page_size=4, num_pages=32)
    linker, storage, full_buf, swa_buf = next(gen)
    try:
        with (
            mock.patch(
                "decoupled_engine.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker.device_module",
                types.SimpleNamespace(Event=_DummyEvent, current_stream=lambda: None),
            ),
            mock.patch(
                "decoupled_engine.srt.mem_cache.unified_cache.unified_cache_linker.device_module",
                types.SimpleNamespace(Event=_DummyEvent, current_stream=lambda: None),
            ),
            mock.patch(
                "decoupled_engine.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker.freeze_gc",
                lambda *a, **kw: None,
            ),
        ):
            # Simulate prompt_len = 6 (page 0 full, page 1 straddles prompt+output),
            # output = 11 tokens -> total = 17 -> total_pages = 4 ([0..16)),
            # delta pages = pages 1, 2, 3 -> [4, 16) = 12 tokens!
            prompt_ids = [10, 11, 12, 13, 14, 15]
            output_ids = [20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30]
            full_ids = prompt_ids + output_ids

            # Write distinct patterns into physical pages 2, 3, 4 (slots [8..20)).
            full_buf[2].fill_(41)
            full_buf[3].fill_(42)
            full_buf[4].fill_(43)
            swa_buf[4].fill_(99)

            req_row = torch.zeros(32, dtype=torch.int32)
            req_row[0:4] = torch.arange(4, 8, dtype=torch.int32)  # prompt page 0
            req_row[4:16] = torch.arange(8, 20, dtype=torch.int32)  # delta pages 1,2,3
            req_row[16:17] = torch.tensor([20], dtype=torch.int32)

            freed_full_segs = []
            freed_alive_segs = []

            class FakeAllocator:
                page_size = 4

                def translate_swa_indices_for_transfer(self, idx):
                    return idx

                def free_group_begin(self):
                    pass

                def free_group_end(self):
                    pass

                def free_full_segments(self, segs):
                    freed_full_segs.extend(segs)

                def free_segments(self, segs):
                    freed_alive_segs.extend(segs)

            swa_comp = types.SimpleNamespace(
                component_type=ComponentType.SWA, sliding_window_size=4
            )
            full_comp = types.SimpleNamespace(component_type=ComponentType.FULL)
            fake_cache = types.SimpleNamespace(
                page_size=4,
                tree_components=(ComponentType.FULL, ComponentType.SWA),
                components={ComponentType.FULL: full_comp, ComponentType.SWA: swa_comp},
                _components_tuple=(full_comp, swa_comp),
                tree_core=types.SimpleNamespace(
                    enable_external_cache_linker=False, is_eagle=False
                ),
                req_to_token_pool=types.SimpleNamespace(
                    req_to_token=req_row.unsqueeze(0)
                ),
                token_to_kv_pool_allocator=FakeAllocator(),
            )
            wrapper = UnifiedCacheLinkerWrapper(fake_cache, linker)

            req = types.SimpleNamespace(
                rid="dec-1",
                origin_input_ids=prompt_ids,
                output_ids=output_ids,
                extra_key=None,
                cache_salt=None,
                session_id="sess-1",
                kv=types.SimpleNamespace(
                    req_pool_idx=0,
                    cache_protected_len=0,
                    get_evicted_seqlen=lambda ct: 12,  # pages 0..2 SWA evicted, page 3 live!
                ),
            )
            detached = wrapper.offload_decode_delta(
                req, prompt_len=len(prompt_ids), owned_kv_len=len(full_ids)
            )
            assert detached == (4, 16)

            # Wait for background offload thread to finish and drain.
            linker.offload_queue.join()
            drained = wrapper.drain_completed_delta_offloads()
            assert drained == 1
            assert not wrapper.has_inflight_delta_offloads()

            # Verify hashes stored in Mooncake match Prefill's rolling RadixKey hashes EXACTLY!
            expected_hashes = get_storage_hash_str(
                RadixKey(full_ids[:16]), None, page_size=4
            )
            assert (PoolName.DEEPSEEK_V4_C1, expected_hashes[0]) not in storage.stored
            assert torch.equal(
                storage.stored[(PoolName.DEEPSEEK_V4_C1, expected_hashes[1])],
                torch.full((16,), 41, dtype=torch.uint8),
            )
            assert torch.equal(
                storage.stored[(PoolName.DEEPSEEK_V4_C1, expected_hashes[2])],
                torch.full((16,), 42, dtype=torch.uint8),
            )
            assert torch.equal(
                storage.stored[(PoolName.DEEPSEEK_V4_C1, expected_hashes[3])],
                torch.full((16,), 43, dtype=torch.uint8),
            )
            assert torch.equal(
                storage.stored[(PoolName.SWA, expected_hashes[3])],
                torch.full((16,), 99, dtype=torch.uint8),
            )
            # Verify detached GPU slots [4, 12) freed full-only (SWA evicted) and [12, 16) freed alive!
            assert len(freed_full_segs) == 1 and freed_full_segs[0][1] == 4
            assert len(freed_full_segs[0][0]) == 8
            assert len(freed_alive_segs) == 1 and freed_alive_segs[0][1] == 12
            assert len(freed_alive_segs[0][0]) == 4
    finally:
        try:
            next(gen)
        except StopIteration:
            pass


# ---------------------------------------------------------------------------
# 4. Belady-Optimal R-Weighted Eviction & SWA ΔR != 0 Checkpointing
# ---------------------------------------------------------------------------


def test_r_weighted_eviction_key_ordering():
    # R == 0 ALWAYS evicts before R > 0 regardless of m(tau) or age.
    k_zero_recent = r_weighted_eviction_key(
        0, idle_age_s=1.0, predicted_active=True, m_of_age=5.0,
        last_access_time=100.0, node_id=1, current_tick=101.0,
    )
    k_pos_old = r_weighted_eviction_key(
        1, idle_age_s=120.0, predicted_active=True, m_of_age=60.0,
        last_access_time=10.0, node_id=2, current_tick=101.0,
    )
    assert k_zero_recent < k_pos_old
    assert k_zero_recent[0] == 0 and k_pos_old[0] == 1

    # Predicted-return mode: -(m(tau) / R).
    # Single-session node (R=1, m=30 -> -30) evicts BEFORE shared system prompt (R=10, m=60 -> -6).
    k_single = r_weighted_eviction_key(
        1, idle_age_s=20.0, predicted_active=True, m_of_age=30.0,
        last_access_time=50.0, node_id=3,
    )
    k_shared = r_weighted_eviction_key(
        10, idle_age_s=30.0, predicted_active=True, m_of_age=60.0,
        last_access_time=40.0, node_id=4,
    )
    assert k_single < k_shared

    # Dead session (m = inf -> -inf) evicts before finite m even among R > 0.
    k_dead = r_weighted_eviction_key(
        5, idle_age_s=200.0, predicted_active=True, m_of_age=float("inf"),
        last_access_time=90.0, node_id=5,
    )
    assert k_dead < k_single

    # LRU mode (predicted_active=False): -(tau / R).
    # R=1 idle 20 ticks (-20) evicts BEFORE R=10 idle 50 ticks (-5).
    k_lru_single = r_weighted_eviction_key(
        1, idle_age_s=0.0, predicted_active=False, m_of_age=None,
        last_access_time=80.0, node_id=6, current_tick=100.0,
    )
    k_lru_shared = r_weighted_eviction_key(
        10, idle_age_s=0.0, predicted_active=False, m_of_age=None,
        last_access_time=50.0, node_id=7, current_tick=100.0,
    )
    assert k_lru_single < k_lru_shared


def test_delta_r_checkpoint_detection_and_r_weighted_tree_core():
    from decoupled_engine.srt.mem_cache.unified_cache.unified_tree_core import (
        UnifiedTreeCore,
        UnifiedTreeNode,
    )

    core = object.__new__(UnifiedTreeCore)
    comps = (ComponentType.FULL, ComponentType.SWA)
    root = UnifiedTreeNode(comps)
    core.root_node = root
    core.kv_session_retention = None

    # Chain root -> n1 -> n2 (unbranched interior n1 with same R as n2: ΔR == 0).
    n1 = UnifiedTreeNode(comps)
    n1.parent = root
    n1.hit_count = 1
    n1.host_session_count = 2

    n2 = UnifiedTreeNode(comps)
    n2.parent = n1
    n2.hit_count = 1
    n2.host_session_count = 2
    n1.children = {(1,): n2}

    assert core.is_swa_delta_r_checkpoint(n2) is True   # leaf -> always checkpoint
    assert core.is_swa_delta_r_checkpoint(n1) is False  # single child, ΔR = 2 - 2 = 0

    # Session fork or lower child R -> ΔR != 0 -> checkpoint!
    n2.host_session_count = 1
    assert core.is_swa_delta_r_checkpoint(n1) is True

    # Structural fork (2 children) -> always ΔR != 0 checkpoint!
    n2.host_session_count = 2
    n3 = UnifiedTreeNode(comps)
    n3.parent = n1
    n3.host_session_count = 1
    n1.children[(2,)] = n3
    assert core.is_swa_delta_r_checkpoint(n1) is True


# ---------------------------------------------------------------------------
# 5. Symmetric defaults & launch config integration
# ---------------------------------------------------------------------------


def test_symmetric_defaults_skips_hicache_and_servicer_under_external_linker():
    cfg = types.SimpleNamespace(
        symmetric_preset="paper",
        disaggregation_mode="symmetric",
        enable_hierarchical_cache=False,
        enable_unified_cache_external_linker=True,
        enable_prefill_work_snapshot=False,
        disaggregation_late_d="off",
        _disaggregation_late_d_explicit=False,
        dp_size=4,
        attn_dp_size=1,
        enable_dp_attention=True,
        pp_size=1,
        attn_cp_size=1,
        nnodes=1,
        disable_peer_kv=False,
        enable_peer_kv_servicer=False,
        hicache_storage_backend=None,
        disaggregation_ib_device="mlx5_0,mlx5_1,mlx5_2,mlx5_3",
        peer_kv_servicer_max_leased_gb=16.0,
        enable_kv_session_retention=False,
        disable_radix_cache=False,
        radix_eviction_policy="lru",
    )
    fields = sd.plan_features(
        cfg,
        {"dedup": "enable_dsv4_hicache_host_dedup", "full_only": False},
        free_port=lambda: 21776,
        ratio_unset=True,
    )
    assert "enable_hierarchical_cache" not in fields
    assert "enable_peer_kv_servicer" not in fields
    assert "hicache_storage_backend" not in fields
    assert "enable_dsv4_hicache_host_dedup" not in fields
    assert "hicache_ratio" not in fields
    assert fields["enable_prefill_work_snapshot"] is True


def test_v41_flash_memv2_yaml_and_stack_generation(tmp_path):
    from evolving_infra.launch.__main__ import load as load_config
    from evolving_infra.launch.serve import Stack

    repo = Path(__file__).resolve().parents[2]
    cfg = load_config(repo / "examples/gb300/v41-flash-memv2.yaml")
    assert cfg["mooncake_l2"]["segment_gb_per_node"] == 480
    assert cfg["mooncake_l2"]["head_segment_gb"] == 320
    assert cfg["mooncake_l2"]["allocation_strategy"] == "free_ratio_first"
    assert cfg["mooncake_l2"]["eviction_high_watermark_ratio"] == pytest.approx(0.85)
    assert cfg["mooncake_l2"]["eviction_ratio"] == pytest.approx(0.05)
    assert cfg["mooncake_l2"]["default_kv_soft_pin_ttl"] == 3600000
    assert cfg["mooncake_l2"]["allow_evict_soft_pinned_objects"] is True
    assert cfg["mooncake_l2"]["rpc_enable_tcp_no_delay"] is True
    assert "--ep-placement-scope=node" in cfg["engine_args"]
    assert "--copy-price=auto" in cfg["router_args"]
    assert "--copy-price=0" not in cfg["router_args"]
    assert cfg["roles"]["prefill"]["engine_env"]["SGLANG_HICACHE_PREFETCH_NEXT_BATCH"] == 1
    assert cfg["roles"]["prefill"]["engine_env"]["SGLANG_HICACHE_PREFETCH_MAX_TOKENS"] == 1048576
    assert cfg["roles"]["prefill"]["engine_env"]["SGLANG_PREFILL_DEFER_WRITE_SUBMIT"] == 1
    assert cfg["roles"]["decode"]["engine_env"]["SGLANG_DECODE_DELTA_ONLY_OFFLOAD"] == 1

    hosts = [f"10.0.0.{i + 1}" for i in range(12)]
    with (
        mock.patch("evolving_infra.launch.hardware.gpu_count", return_value=4),
        mock.patch("evolving_infra.launch.hardware.address", side_effect=lambda h: h),
    ):
        stack = Stack(cfg, hosts, rank=0, work_dir=tmp_path)
        assert stack.mooncake_l2 is not None
        assert len(stack.workers) == 7  # 6P + 1 EP24 D
        p_argv = stack.engine_argv(stack.workers[0], {0: "mlx5_0", 1: "mlx5_1"}, 0)
        d_argv = stack.engine_argv(stack.workers[-1], {0: "mlx5_0", 1: "mlx5_1"}, 0)
        assert "--disable-peer-kv" not in p_argv
        # Static Decode workers still pass --disable-peer-kv so
        # SGLANG_SYMMETRIC_ADMIT_AFTER_LAUNCH recognizes never_prefills_p_legs().
        assert "--disable-peer-kv" in d_argv
        for argv in (p_argv, d_argv):
            assert "--enable-unified-cache-external-linker" in argv
            assert "--unified-cache-external-linker-backend" in argv
            assert "mooncake" in argv
            cfg_idx = argv.index("--unified-cache-external-linker-config") + 1
            mc_cfg = json.loads(argv[cfg_idx])
            assert mc_cfg["global_segment_size"] == 0
            expected_port = cfg["mooncake_l2"]["master_port"]
            assert mc_cfg["master_server_address"] == f"10.0.0.1:{expected_port}"
            assert mc_cfg["whole_batch_load"] is True
        # P ranks advertise virtual pull entries in kv_worker_map; D ranks do not.
        wmap = stack.kv_worker_map()
        p_entries = [e for e in wmap if e["url"] == stack.workers[0].url]
        d_entries = [e for e in wmap if e["url"] == stack.workers[-1].url]
        assert len(p_entries) == 4 and all("servicer" in e for e in p_entries)
        assert len(d_entries) == 24 and all("servicer" not in e for e in d_entries)


def test_swa_branch_replay_and_lookahead_prefetch_fast_path_zero_rpc():
    from decoupled_engine.srt.managers.scheduler_components.next_batch_host_prefetch import (
        NextBatchHostPrefetch,
    )
    from decoupled_engine.srt.mem_cache.base_prefix_cache import MatchResult

    gen = _make_direct_linker(page_size=4, num_pages=32)
    linker, storage, full_buf, swa_buf = next(gen)
    try:
        with (
            mock.patch(
                "decoupled_engine.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker.device_module",
                types.SimpleNamespace(Event=_DummyEvent, current_stream=lambda: None),
            ),
            mock.patch(
                "decoupled_engine.srt.mem_cache.unified_cache.unified_cache_linker.device_module",
                types.SimpleNamespace(Event=_DummyEvent, current_stream=lambda: None),
            ),
            mock.patch(
                "decoupled_engine.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker.freeze_gc",
                lambda *a, **kw: None,
            ),
            mock.patch(
                "decoupled_engine.srt.mem_cache.unified_cache.unified_cache_linker.envs.SGLANG_MOONCAKE_LINKER_SWA_BRANCH_REPLAY.get",
                return_value=True,
            ),
        ):
            # Seed Mooncake Shared L2 with FULL pages 0..4 (5 pages = 20 tokens) and NO SWA
            # (simulating a mid-prompt branch at token 20 where SWA was not checkpointed!).
            prompt = list(range(100, 128))  # 28 tokens (7 pages)
            hashes = get_storage_hash_str(RadixKey(prompt[:20]), None, page_size=4)
            for i, h in enumerate(hashes):
                storage.stored[(PoolName.DEEPSEEK_V4_C1, h)] = torch.full(
                    (16,), 50 + i, dtype=torch.uint8
                )

            allocated_full = []
            freed_full = []
            next_slot = [4]

            class FakeFullComp:
                component_type = ComponentType.FULL

                def build_external_linker_transfer(self, phase, node, keys):
                    if phase == LinkerTransferPhase.LOOKUP:
                        return PoolTransfer(
                            name=PoolName.KV, keys=list(keys), hit_policy=PoolHitPolicy.ALL_PAGES
                        )
                    if phase == LinkerTransferPhase.LOAD:
                        n = len(keys) * 4
                        start = next_slot[0]
                        next_slot[0] += n
                        idx = torch.arange(start, start + n, dtype=torch.int64)
                        allocated_full.append(idx)
                        return PoolTransfer(
                            name=PoolName.KV,
                            keys=list(keys),
                            device_indices=idx,
                            hit_policy=PoolHitPolicy.ALL_PAGES,
                        )
                    return None

                def update_external_linker_load(self, phase, req, full, transfer, prefix_len):
                    if phase == ExternalLinkerLoadPhase.ABORT:
                        freed_full.append(transfer.device_indices)
                    return transfer

            class FakeSwaComp:
                component_type = ComponentType.SWA
                sliding_window_size = 4  # 1 page

                def build_external_linker_transfer(self, phase, node, keys):
                    if phase == LinkerTransferPhase.LOOKUP:
                        return PoolTransfer(
                            name=PoolName.SWA,
                            keys=[keys[-1]],
                            hit_policy=PoolHitPolicy.TRAILING_PAGES,
                        )
                    raise AssertionError("SWA LOAD must not be called under SWA branch replay!")

                def update_external_linker_load(self, phase, req, full, transfer, prefix_len):
                    return transfer

            full_comp = FakeFullComp()
            swa_comp = FakeSwaComp()
            fake_cache = types.SimpleNamespace(
                page_size=4,
                tree_components=(ComponentType.FULL, ComponentType.SWA),
                components={ComponentType.FULL: full_comp, ComponentType.SWA: swa_comp},
                _components_tuple=(full_comp, swa_comp),
                tree_core=types.SimpleNamespace(
                    enable_external_cache_linker=False, is_eagle=False
                ),
                _all_reduce_attn_groups=lambda tensor, op: None,
            )
            wrapper = UnifiedCacheLinkerWrapper(fake_cache, linker)

            # 1) Lookahead stage_prefetch discovers FULL=5, SWA=0 -> backs off 1 page -> loads 4 FULL pages!
            req = types.SimpleNamespace(
                rid="branch-1",
                origin_input_ids=prompt,
                output_ids=[],
                extra_key=None,
                cache_salt=None,
                kv=None,
                last_node=0,
                swa_valid_start=0,
                swa_branch_replay=False,
                swa_branching_seqlen=None,
            )
            base_match = MatchResult(
                device_prefix_len=0,
                last_device_node=0,
                last_host_node=0,
                best_match_node=0,
                host_hit_length=0,
            )
            m1 = wrapper.match(RadixKey(prompt), req, base_match)
            assert m1.host_hit_length == 16
            assert m1.swa_branch_replay is True
            assert m1.swa_branching_seqlen == 20
            staged_toks = wrapper.stage_prefetch(req)
            assert staged_toks == 16  # 4 FULL pages (backed off 1 page from 20)
            assert storage.exist_calls == 1
            assert wrapper.submit_prefetch(ready_event=_DummyEvent()) is True
            ready_toks = wrapper.finish_prefetch()
            assert ready_toks == 16
            assert storage.get_calls == 1

            # 2) Fast-path match() + load_back() adopt prefetched GPU slots in ZERO extra RPCs!
            res = wrapper.match(RadixKey(prompt), req, base_match)
            assert storage.exist_calls == 1  # zero extra lookup RPC!
            assert res.host_hit_length == 16
            assert res.swa_branch_replay is True
            assert res.swa_branching_seqlen == 20
            loaded, _ = wrapper.load_back(req)
            assert loaded == 16
            assert storage.get_calls == 1  # zero extra get RPC!
            assert req.swa_valid_start == 16
            assert req.swa_branch_replay is True
            assert req.swa_branching_seqlen == 20
            assert req.kv.get_evicted_seqlen(ComponentType.SWA) == 16
            # Verify GPU buffers actually received Mooncake bytes!
            for page_i in range(4):
                phys_page = int(wrapper.private_load_indices["branch-1"][page_i * 4]) // 4
                assert torch.equal(
                    full_buf[phys_page],
                    torch.full((16,), 50 + page_i, dtype=torch.uint8),
                )

            # 3) Unadmitted prefetched request frees its GPU slots cleanly (zero leaks!).
            req2 = types.SimpleNamespace(
                rid="unadmitted-2",
                origin_input_ids=prompt,
                output_ids=[],
                extra_key=None,
                cache_salt=None,
                kv=None,
                last_node=0,
                swa_valid_start=0,
                swa_branch_replay=False,
                swa_branching_seqlen=None,
            )
            wrapper.match(RadixKey(prompt), req2, base_match)
            assert wrapper.stage_prefetch(req2) == 16
            assert wrapper.submit_prefetch(ready_event=_DummyEvent()) is True
            assert wrapper.finish_prefetch() == 16
            assert wrapper.release_unadmitted_prefetches(set()) == 1
            assert len(freed_full) == 1 and len(freed_full[0]) == 16

            # 4) NextBatchHostPrefetch succeeds on V4.1 is_hybrid_swa with external linker!
            from decoupled_engine.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

            fake_tree = object.__new__(UnifiedRadixCache)
            fake_tree.linker = wrapper
            fake_tree.tree_core = types.SimpleNamespace(page_size=4)
            fake_sched = types.SimpleNamespace(
                enable_overlap=True,
                enable_hierarchical_cache=False,
                enable_unified_cache_external_linker=True,
                is_hybrid_swa=True,
                is_hybrid_ssm=False,
                enable_lora=False,
                tree_cache=fake_tree,
                chunked_prefill_size=16384,
                max_prefill_tokens=32768,
            )
            with mock.patch(
                "decoupled_engine.srt.managers.scheduler_components.next_batch_host_prefetch.get_parallel",
                return_value=types.SimpleNamespace(pp_size=1, attn_cp_size=1),
            ):
                pf = NextBatchHostPrefetch(fake_sched)
                assert pf.is_linker_mode is True
    finally:
        try:
            next(gen)
        except StopIteration:
            pass


def test_release_kv_cache_decode_delta_finish_vs_abort():
    from decoupled_engine.srt.managers.schedule_batch import FINISH_ABORT
    from decoupled_engine.srt.mem_cache.common import release_kv_cache

    def _run(finished_reason):
        offload_calls = []
        free_calls = []
        checkpoint_calls = []

        class FakeLinker:
            def offload_decode_delta(self, req, *, prompt_len, owned_kv_len):
                offload_calls.append((req.rid, prompt_len, owned_kv_len))
                return (512, 1024)

        kv = types.SimpleNamespace(
            holds_kv=True,
            is_kv_released=False,
            cache_protected_len=0,
            kv_allocated_len=1050,
            mark_kv_released=lambda: None,
        )
        req = types.SimpleNamespace(
            rid="dec-test",
            kv=kv,
            lock=None,
            skip_radix_cache_insert=True,
            decode_delta_offload_enabled=True,
            decode_delta_prompt_len=600,
            finished_reason=finished_reason,
            owned_kv_len=lambda: 1050,
        )
        tree_cache = types.SimpleNamespace(
            linker=FakeLinker(),
            supports_mamba=lambda: False,
            claim_kv_row=lambda r: False,
            checkpoint=lambda *a, **kw: checkpoint_calls.append((a, kw)),
            free_kv_row=lambda _kv, ranges: free_calls.extend(ranges),
            unlock=lambda _l: None,
            on_release=lambda *a, **kw: None,
            req_to_token_pool=types.SimpleNamespace(free=lambda r: None),
            token_to_kv_pool_allocator=types.SimpleNamespace(page_size=256),
        )
        with (
            mock.patch(
                "decoupled_engine.srt.mem_cache.common.get_spec",
                return_value=types.SimpleNamespace(speculative_algorithm=None),
            ),
            mock.patch(
                "decoupled_engine.srt.mem_cache.common.get_serving",
                return_value=types.SimpleNamespace(strip_thinking_cache=False),
            ),
        ):
            release_kv_cache(req, tree_cache, checkpoint=True)
        return offload_calls, free_calls, checkpoint_calls

    # Normal finish: calls offload_decode_delta, never checkpoints full prompt, frees [0,512) & [1024,1050).
    off, frees, ckpts = _run(types.SimpleNamespace(type="length"))
    assert off == [("dec-test", 600, 1050)]
    assert ckpts == []
    assert frees == [(0, 512), (1024, 1050)]

    # Aborted finish: skips offload_decode_delta, frees full [0, 1050) synchronously.
    off_a, frees_a, ckpts_a = _run(FINISH_ABORT("cancelled"))
    assert off_a == []
    assert ckpts_a == []
    assert frees_a == [(0, 1050)]


def test_deferred_write_submit_external_linker_shadow_release_and_immediate_kv_events():
    from decoupled_engine.srt.managers.scheduler_components.deferred_write_submit import (
        DeferredWriteSubmit,
    )
    from decoupled_engine.srt.managers.scheduler_components.finish_release_queue import (
        FinishReleaseQueue,
    )

    released_rids = []
    published_now = []

    alloc = types.SimpleNamespace(
        free_group_begin=lambda: None,
        free_group_end=lambda: None,
    )
    fq = FinishReleaseQueue(
        tree_cache=None,
        allocator=alloc,
        tokens_per_pass=131072,
        release=lambda req, tc, checkpoint: released_rids.append((req.rid, checkpoint)),
    )
    pub = types.SimpleNamespace(
        publish_kv_events=lambda now=False: published_now.append(now)
    )
    fake_sched = types.SimpleNamespace(
        tree_cache=types.SimpleNamespace(linker=object(), cache_controller=None),
        batch_result_processor=types.SimpleNamespace(finish_releases=fq),
        kv_events_publisher=pub,
        ps=types.SimpleNamespace(tp_rank=0),
    )
    with mock.patch(
        "decoupled_engine.srt.disaggregation.prefill_loop_unserialize.PrefillUnserializeConfig.from_env",
        return_value=types.SimpleNamespace(defer_write_submit=True),
    ):
        dws = DeferredWriteSubmit.for_loop(fake_sched, "overlap")
    assert dws.active is True
    assert fq.enabled is True
    req = types.SimpleNamespace(
        rid="exp-1",
        kv=types.SimpleNamespace(cache_protected_len=0),
        owned_kv_len=lambda: 8192,
    )
    assert fq.defer(req, checkpoint=True) is True
    dws.mark_pre_launch()
    dws.flush()
    assert released_rids == [("exp-1", True)]
    assert published_now == [True]


def test_swa_delta_r_checkpoint_coverage_preserves_bounded_replay_parent(monkeypatch):
    from decoupled_engine.srt.mem_cache.base_prefix_cache import ComponentType
    from decoupled_engine.srt.mem_cache.hicache_storage import (
        PoolHitPolicy,
        PoolName,
        PoolTransfer,
    )
    from decoupled_engine.srt.mem_cache.unified_cache.unified_cache_linker import (
        UnifiedCacheLinkerWrapper,
    )
    from decoupled_engine.srt.mem_cache.unified_cache.unified_tree_core import (
        UnifiedTreeCore,
    )

    monkeypatch.setenv("SGLANG_SWA_DELTA_R_CHECKPOINT", "1")
    page = 256

    root = types.SimpleNamespace(id=0, parent=None, children={}, key=[], hit_count=0)
    node_a = types.SimpleNamespace(
        id=1,
        parent=root,
        children={},
        key=[1] * (62 * page),
        hit_count=1,
        component_data=[types.SimpleNamespace(lock_ref=0), types.SimpleNamespace(lock_ref=0)],
        external_cache_stored=False,
        write_through_pending_id=None,
    )
    node_b = types.SimpleNamespace(
        id=2,
        parent=node_a,
        children={},
        key=[2] * page,
        hit_count=1,
        component_data=[types.SimpleNamespace(lock_ref=0), types.SimpleNamespace(lock_ref=0)],
        external_cache_stored=False,
        write_through_pending_id=None,
    )
    node_c = types.SimpleNamespace(
        id=3,
        parent=node_b,
        children={},
        key=[3] * page,
        hit_count=1,
        component_data=[types.SimpleNamespace(lock_ref=0), types.SimpleNamespace(lock_ref=0)],
        external_cache_stored=False,
        write_through_pending_id=None,
    )
    root.children = {1: node_a}
    node_a.children = {2: node_b}
    node_b.children = {3: node_c}

    fake_core = types.SimpleNamespace(
        root_node=root,
        page_size=page,
        enable_external_cache_linker=True,
    )
    fake_core.effective_ref_count = types.MethodType(
        UnifiedTreeCore.effective_ref_count, fake_core
    )
    fake_core.is_swa_delta_r_checkpoint = types.MethodType(
        UnifiedTreeCore.is_swa_delta_r_checkpoint, fake_core
    )
    fake_core.needs_swa_checkpoint_coverage = types.MethodType(
        UnifiedTreeCore.needs_swa_checkpoint_coverage, fake_core
    )
    nodes = {0: root, 1: node_a, 2: node_b, 3: node_c}
    fake_core.node_by_id = lambda nid: nodes[nid]

    # Node B is 1 page (256 tokens) above leaf Node C -> covered for bounded replay!
    assert fake_core.is_swa_delta_r_checkpoint(node_c) is True
    assert fake_core.is_swa_delta_r_checkpoint(node_b) is False
    assert fake_core.needs_swa_checkpoint_coverage(node_c, 256) is True
    assert fake_core.needs_swa_checkpoint_coverage(node_b, 256) is True
    assert fake_core.needs_swa_checkpoint_coverage(node_a, 256) is False

    # Check offload_nodes sends SWA for BOTH Node B and Node C, NOT Node A.
    offloaded: dict[int, list[PoolName]] = {}

    def _build_xfers(nid):
        n = nodes[nid]
        npages = len(n.key) // page
        xfers = [
            PoolTransfer(
                name=PoolName.KV,
                device_indices=torch.arange(len(n.key), dtype=torch.int64),
                keys=[f"k_{nid}_{i}" for i in range(npages)],
            )
        ]
        if nid in (2, 3):
            xfers.append(
                PoolTransfer(
                    name=PoolName.SWA,
                    device_indices=torch.arange(page, dtype=torch.int64),
                    keys=[f"k_{nid}_0"],
                    hit_policy=PoolHitPolicy.TRAILING_PAGES,
                )
            )
        return xfers

    fake_core.build_external_linker_offload_transfers = _build_xfers
    fake_core.mark_external_linker_offload_pending = lambda nid: None

    fake_swa = types.SimpleNamespace(
        component_type=ComponentType.SWA, sliding_window_size=128
    )
    fake_full = types.SimpleNamespace(component_type=ComponentType.FULL)
    fake_cache = types.SimpleNamespace(
        tree_components=(ComponentType.FULL, ComponentType.SWA),
        components={ComponentType.FULL: fake_full, ComponentType.SWA: fake_swa},
        _components_tuple=(fake_full, fake_swa),
        page_size=page,
        decoder_swa_bounded_replay=True,
        tree_core=fake_core,
        inc_lock_ref=lambda nid: types.SimpleNamespace(to_dec_params=lambda: None),
        dec_lock_ref=lambda nid, p: None,
    )
    fake_linker = types.SimpleNamespace(
        pools={PoolName.KV: object(), PoolName.SWA: object()},
        layer_done_counter=None,
        stats={"skipped_reoffload_tokens": 0},
        offload=lambda xfers, session_id=None: (
            offloaded.setdefault(len(offloaded) + 1, [t.name for t in xfers]) or True
        ),
    )
    wrapper = UnifiedCacheLinkerWrapper(fake_cache, fake_linker)
    wrapper.offload_nodes([1, 2, 3])
    assert offloaded[1] == [PoolName.KV]
    assert offloaded[2] == [PoolName.KV, PoolName.SWA]
    assert offloaded[3] == [PoolName.KV, PoolName.SWA]

    # Once a second chunk extends Node C, neither Node B nor Node C is covered.
    node_d = types.SimpleNamespace(
        id=4,
        parent=node_c,
        children={},
        key=[4] * (62 * page),
        hit_count=1,
        component_data=[types.SimpleNamespace(lock_ref=0), types.SimpleNamespace(lock_ref=0)],
    )
    node_c.children = {4: node_d}
    assert fake_core.needs_swa_checkpoint_coverage(node_c, 256) is False
    assert fake_core.needs_swa_checkpoint_coverage(node_b, 256) is False


def test_single_copy_write_through_skips_loaded_prefix_and_slices_straddler(monkeypatch):
    from decoupled_engine.srt.mem_cache.base_prefix_cache import ComponentType
    from decoupled_engine.srt.mem_cache.hicache_storage import (
        PoolHitPolicy,
        PoolName,
        PoolTransfer,
    )
    from decoupled_engine.srt.mem_cache.unified_cache.unified_cache_linker import (
        UnifiedCacheLinkerWrapper,
    )
    from decoupled_engine.srt.mem_cache.unified_cache.unified_tree_core import (
        UnifiedTreeCore,
    )

    monkeypatch.setenv("SGLANG_SWA_DELTA_R_CHECKPOINT", "1")
    page = 256

    # Chain: root -> n1 [0, 512) -> n2 [512, 1280) (straddles loaded=768!) -> n3 [1280, 1536)
    root = types.SimpleNamespace(id=0, parent=None, children={}, key=[], hit_count=0)
    n1 = types.SimpleNamespace(
        id=1,
        parent=root,
        children={},
        key=[1] * (2 * page),
        hit_count=1,
        component_data=[types.SimpleNamespace(lock_ref=0), types.SimpleNamespace(lock_ref=0)],
        external_cache_stored=False,
        write_through_pending_id=None,
    )
    n2 = types.SimpleNamespace(
        id=2,
        parent=n1,
        children={},
        key=[2] * (3 * page),
        hit_count=1,
        component_data=[types.SimpleNamespace(lock_ref=0), types.SimpleNamespace(lock_ref=0)],
        external_cache_stored=False,
        write_through_pending_id=None,
    )
    n3 = types.SimpleNamespace(
        id=3,
        parent=n2,
        children={},
        key=[3] * page,
        hit_count=1,
        component_data=[types.SimpleNamespace(lock_ref=0), types.SimpleNamespace(lock_ref=0)],
        external_cache_stored=False,
        write_through_pending_id=None,
    )
    root.children = {1: n1}
    n1.children = {2: n2}
    n2.children = {3: n3}
    nodes = {0: root, 1: n1, 2: n2, 3: n3}

    fake_core = types.SimpleNamespace(
        root_node=root,
        page_size=page,
        enable_external_cache_linker=True,
        node_by_id=lambda nid: nodes[nid],
        mark_external_linker_offload_pending=lambda nid: None,
    )
    fake_core.effective_ref_count = types.MethodType(
        UnifiedTreeCore.effective_ref_count, fake_core
    )
    fake_core.is_swa_delta_r_checkpoint = types.MethodType(
        UnifiedTreeCore.is_swa_delta_r_checkpoint, fake_core
    )
    fake_core.needs_swa_checkpoint_coverage = types.MethodType(
        UnifiedTreeCore.needs_swa_checkpoint_coverage, fake_core
    )

    def _build_xfers(nid):
        n = nodes[nid]
        npages = len(n.key) // page
        xfers = [
            PoolTransfer(
                name=PoolName.KV,
                device_indices=torch.arange(len(n.key), dtype=torch.int64),
                keys=[f"k_{nid}_{i}" for i in range(npages)],
            )
        ]
        if nid == 3:
            xfers.append(
                PoolTransfer(
                    name=PoolName.SWA,
                    device_indices=torch.arange(page, dtype=torch.int64),
                    keys=[f"k_{nid}_0"],
                    hit_policy=PoolHitPolicy.TRAILING_PAGES,
                )
            )
        return xfers

    fake_core.build_external_linker_offload_transfers = _build_xfers

    recorded: list[list[tuple[PoolName, list[str], int]]] = []
    fake_swa = types.SimpleNamespace(
        component_type=ComponentType.SWA, sliding_window_size=128
    )
    fake_full = types.SimpleNamespace(component_type=ComponentType.FULL)
    fake_cache = types.SimpleNamespace(
        tree_components=(ComponentType.FULL, ComponentType.SWA),
        components={ComponentType.FULL: fake_full, ComponentType.SWA: fake_swa},
        _components_tuple=(fake_full, fake_swa),
        page_size=page,
        decoder_swa_bounded_replay=True,
        tree_core=fake_core,
        inc_lock_ref=lambda nid: types.SimpleNamespace(to_dec_params=lambda: None),
        dec_lock_ref=lambda nid, p: None,
    )
    fake_linker = types.SimpleNamespace(
        pools={PoolName.KV: object(), PoolName.SWA: object()},
        layer_done_counter=None,
        stats={"skipped_reoffload_tokens": 0},
        offload=lambda xfers, session_id=None: (
            recorded.append(
                [(t.name, list(t.keys), len(t.device_indices)) for t in xfers]
            )
            or True
        ),
    )
    wrapper = UnifiedCacheLinkerWrapper(fake_cache, fake_linker)
    # 768 tokens (3 pages) were just loaded from Mooncake Shared L2.
    wrapper.offload_nodes([1, 2, 3], external_stored_len=3 * page)

    # n1 [0, 512) completely skipped and marked external_cache_stored=True!
    assert n1.external_cache_stored is True
    # n2 [512, 1280) trimmed to ONLY [768, 1280) (pages 1 & 2, 512 tokens)!
    # n3 [1280, 1536) offloaded intact (FULL + SWA)!
    assert len(recorded) == 2
    assert recorded[0] == [(PoolName.KV, ["k_2_1", "k_2_2"], 2 * page)]
    assert recorded[1] == [
        (PoolName.KV, ["k_3_0"], page),
        (PoolName.SWA, ["k_3_0"], page),
    ]
    assert fake_linker.stats["skipped_reoffload_tokens"] == 3 * page


def test_linker_match_memoizes_hits_and_misses_and_invalidates_on_device_growth(monkeypatch):
    from decoupled_engine.srt.mem_cache.base_prefix_cache import (
        ComponentType,
        MatchResult,
    )
    from decoupled_engine.srt.mem_cache.hicache_storage import (
        PoolHitPolicy,
        PoolName,
        PoolTransfer,
    )
    from decoupled_engine.srt.mem_cache.radix_cache import RadixKey
    from decoupled_engine.srt.mem_cache.unified_cache.unified_cache_linker import (
        UnifiedCacheLinkerWrapper,
    )

    monkeypatch.setenv("SGLANG_MOONCAKE_LINKER_SWA_BRANCH_REPLAY", "1")
    page = 4
    lookup_calls = []

    class FakeFull:
        component_type = ComponentType.FULL

        def build_external_linker_transfer(self, phase, node, keys):
            return PoolTransfer(name=PoolName.KV, keys=list(keys))

    class FakeSWA:
        component_type = ComponentType.SWA
        sliding_window_size = 4

        def build_external_linker_transfer(self, phase, node, keys):
            return PoolTransfer(
                name=PoolName.SWA,
                keys=list(keys[-1:]),
                hit_policy=PoolHitPolicy.TRAILING_PAGES,
            )

    class FakeCacheLinker:
        pools = {PoolName.KV: object(), PoolName.SWA: object()}
        layer_done_counter = None
        stats = {
            "lookup_memo_hits": 0,
            "lookup_memo_misses": 0,
            "exact_hits": 0,
            "swa_branch_replays": 0,
        }

        def lookup_with_full_prefix(self, rid, transfers):
            lookup_calls.append(rid)
            if rid == "hit-req":
                return [1, 2, 3], 3
            return [], 0

    fake_cache = types.SimpleNamespace(
        tree_components=(ComponentType.FULL, ComponentType.SWA),
        components={ComponentType.FULL: FakeFull(), ComponentType.SWA: FakeSWA()},
        _components_tuple=(FakeFull(), FakeSWA()),
        page_size=page,
        tree_core=types.SimpleNamespace(
            is_eagle=False, enable_external_cache_linker=False
        ),
        _all_reduce_attn_groups=lambda t, op: None,
        get_last_hash_value=lambda node: "0" * 64,
    )
    linker = FakeCacheLinker()
    wrapper = UnifiedCacheLinkerWrapper(fake_cache, linker)

    prompt = list(range(12))
    base = MatchResult(
        device_prefix_len=0,
        last_device_node=0,
        last_host_node=0,
        best_match_node=0,
        host_hit_length=0,
    )
    req_hit = types.SimpleNamespace(rid="hit-req")
    req_miss = types.SimpleNamespace(rid="miss-req")

    # 1) Repeated match() on waiting HIT issues ONLY 1 remote lookup RPC!
    r1 = wrapper.match(RadixKey(prompt), req_hit, base)
    r2 = wrapper.match(RadixKey(prompt), req_hit, base)
    r3 = wrapper.match(RadixKey(prompt), req_hit, base)
    assert r1.host_hit_length == 12
    assert r2.host_hit_length == 12 and r3.host_hit_length == 12
    assert r2.swa_host_hit_length == 4
    assert lookup_calls.count("hit-req") == 1
    assert linker.stats["lookup_memo_hits"] == 2

    # 2) Repeated match() on waiting MISS issues ONLY 1 remote lookup RPC!
    m1 = wrapper.match(RadixKey(prompt), req_miss, base)
    m2 = wrapper.match(RadixKey(prompt), req_miss, base)
    m3 = wrapper.match(RadixKey(prompt), req_miss, base)
    assert m1.host_hit_length == 0 and m2.host_hit_length == 0 and m3.host_hit_length == 0
    assert lookup_calls.count("miss-req") == 1
    assert linker.stats["lookup_memo_misses"] == 2

    # 3) If device_hit_len grows (L1 populated), memo invalidates and re-probes once!
    grown = base._replace(device_prefix_len=4)
    wrapper.match(RadixKey(prompt), req_miss, grown)
    assert lookup_calls.count("miss-req") == 2

    # 4) release_request cleans up both hit_markers and miss_cache cleanly.
    wrapper.release_request("hit-req")
    wrapper.release_request("miss-req")
    assert "hit-req" not in wrapper.hit_markers
    assert "miss-req" not in wrapper.miss_cache


def test_finalize_match_result_skips_external_linker_on_disable_peer_kv_decode():
    from decoupled_engine.srt.mem_cache.base_prefix_cache import (
        ComponentType,
        MatchPrefixParams,
        MatchResult,
    )
    from decoupled_engine.srt.mem_cache.radix_cache import RadixKey
    from decoupled_engine.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    called = []
    fake_self = types.SimpleNamespace(
        _resolve_active_components=lambda ac, for_match=False: (),
        linker=types.SimpleNamespace(
            match=lambda key, req, res: (called.append(req.rid) or res)
        ),
    )
    req = types.SimpleNamespace(rid="dec-1")
    res = MatchResult(
        device_prefix_len=0, last_device_node=0, last_host_node=0, best_match_node=0
    )

    # Static Decode under symmetric mode sets disable_peer_kv=True -> ZERO linker.match()!
    with (
        mock.patch(
            "decoupled_engine.srt.mem_cache.unified_radix_cache.get_disagg",
            return_value=types.SimpleNamespace(disaggregation_mode="symmetric"),
        ),
        mock.patch(
            "decoupled_engine.srt.mem_cache.unified_radix_cache.get_memory",
            return_value=types.SimpleNamespace(disable_peer_kv=True),
        ),
    ):
        UnifiedRadixCache._finalize_match_result(
            fake_self, MatchPrefixParams(key=RadixKey([1, 2, 3, 4]), req=req), res
        )
    assert called == []

    # Partial-component content-only import on symmetric worker -> ZERO linker.match()!
    with (
        mock.patch(
            "decoupled_engine.srt.mem_cache.unified_radix_cache.get_disagg",
            return_value=types.SimpleNamespace(disaggregation_mode="symmetric"),
        ),
        mock.patch(
            "decoupled_engine.srt.mem_cache.unified_radix_cache.get_memory",
            return_value=types.SimpleNamespace(disable_peer_kv=False),
        ),
    ):
        UnifiedRadixCache._finalize_match_result(
            fake_self,
            MatchPrefixParams(
                key=RadixKey([1, 2, 3, 4]),
                req=req,
                active_components=(ComponentType.FULL,),
            ),
            res,
        )
        assert called == []
        # Full Prefill match -> DOES call linker.match()!
        UnifiedRadixCache._finalize_match_result(
            fake_self, MatchPrefixParams(key=RadixKey([1, 2, 3, 4]), req=req), res
        )
        assert called == ["dec-1"]


def test_export_table_swa_branch_window_respects_external_linker_floor():
    """Regression test for the 48-GPU SWA pool accounting bug:
    Under external-linker SWA branch replay, ``cache_protected_len == 0`` while
    ``swa_valid_start == swa_external_evicted_floor == prefix_len`` (unmapped
    FULL-only prefix). ``ExportTable.swa_branch_window_open`` MUST NOT rewind
    ``req.kv.swa_evicted_seqlen`` below ``prefix_len`` (otherwise ``SWARebuild``
    translates sentinel 0 slots into tree nodes, inflating ``evictable`` above
    ``total`` and failing Mooncake's aligned-page check).
    """
    from decoupled_engine.srt.disaggregation.symmetric.export_table import ExportTable
    from decoupled_engine.srt.managers.schedule_batch import ReqKvInfo
    from decoupled_engine.srt.mem_cache.base_prefix_cache import ComponentType

    table = object.__new__(ExportTable)
    table.swa_tail_window = 128
    table.page_size = 256
    table.stats_swa_trimmed_tokens = 0
    freed_segments = []

    class FakeAllocator:
        def free_swa_segment(self, slots, *, start_pos):
            freed_segments.append((start_pos, int(slots.numel())))

    table.token_to_kv_pool_allocator = FakeAllocator()
    table.req_to_token_pool = types.SimpleNamespace(
        req_to_token=torch.arange(30000, dtype=torch.int64).unsqueeze(0)
    )

    # Case 1: External-linker SWA branch replay:
    # FULL loaded [0, 23296) with NO SWA; branch at B=23552; prompt=26688.
    kv = ReqKvInfo(req_pool_idx=0, kv_allocated_len=26688, kv_committed_len=26688)
    kv.set_evicted_seqlen(ComponentType.SWA, 23296)
    req = types.SimpleNamespace(
        kv=kv,
        cache_protected_len=0,
        origin_input_ids=list(range(26688)),
        swa_branching_seqlen=23552,
        swa_valid_start=23296,
        swa_external_evicted_floor=23296,
        swa_export_cache_retain_floor=None,
    )

    # Window MUST start at 23296 (live_floor), NEVER 23040 (_window_floor(23552))!
    assert table.swa_branch_window(req) == (23296, 23552)

    # Simulate trim_swa jumping past [23296, 23552) and freeing [23552, 26368).
    table.trim_swa(req, pre_len=26688)
    assert req.kv.swa_evicted_seqlen == 26112 or req.kv.swa_evicted_seqlen == 26368
    assert table._kept_swa_branch_window(req) == (23296, 23552)

    # Opening the branch window for release insert MUST rewind only to 23296!
    with table.swa_branch_window_open(req):
        assert req.kv.swa_evicted_seqlen == 23296
        # Simulate successful branch insert clearing swa_branching_seqlen.
        req.swa_branching_seqlen = None
    assert req.kv.swa_evicted_seqlen >= 26112

    # Case 2: Abort path (drop_swa_branch_window) frees ONLY [23296, 23552)!
    freed_segments.clear()
    req.swa_branching_seqlen = 23552
    table.drop_swa_branch_window(req)
    assert freed_segments == [(23296, 256)]
    assert req.swa_branching_seqlen is None


def test_decode_delta_offload_zero_sync_and_background_swa_validation():
    """Verify Decode ``offload_decode_delta`` performs ZERO synchronous tensor
    reductions on the scheduler thread and validates SWA slots on the background
    hash-resolver thread (dropping invalid SWA/state pools while preserving FULL).
    """
    from decoupled_engine.srt.managers.schedule_batch import ReqKvInfo
    from decoupled_engine.srt.mem_cache.base_prefix_cache import ComponentType
    from decoupled_engine.srt.mem_cache.hicache_storage import (
        PoolHitPolicy,
        PoolName,
        PoolTransfer,
    )
    from decoupled_engine.srt.mem_cache.unified_cache.unified_cache_linker import (
        UnifiedCacheLinkerWrapper,
    )

    captured = {}

    class FakeLinker:
        pools = {PoolName.KV: object(), PoolName.SWA: object()}
        layer_done_counter = None

        def offload_delta_pages(
            self, transfers, *, release_payload, tokens, session_id=None, hash_resolver=None
        ):
            captured["transfers"] = transfers
            captured["hash_resolver"] = hash_resolver
            captured["tokens"] = tokens
            return True

    class NoBoolTensor(torch.Tensor):
        """Fails immediately if scheduler thread calls bool() / .item() (CUDA sync!)."""

        def __bool__(self):
            raise AssertionError("Scheduler thread must not call bool() on GPU tensor!")

    page = 4
    swa_map = torch.tensor([0, 0, 0, 0, 12, 13, 14, 15], dtype=torch.int64)

    class FakeAlloc:
        def translate_swa_indices_for_transfer(self, full_slice):
            # Return a tensor that explodes if scheduler thread calls bool() on it!
            return swa_map[: full_slice.numel()].as_subclass(NoBoolTensor)

    swa_comp = types.SimpleNamespace(
        component_type=ComponentType.SWA, sliding_window_size=4
    )
    full_comp = types.SimpleNamespace(component_type=ComponentType.FULL)
    row = torch.arange(4, 16, dtype=torch.int64).unsqueeze(0)
    fake_cache = types.SimpleNamespace(
        page_size=page,
        decoder_swa_bounded_replay=True,
        tree_components=(ComponentType.FULL, ComponentType.SWA),
        components={ComponentType.FULL: full_comp, ComponentType.SWA: swa_comp},
        _components_tuple=(full_comp, swa_comp),
        tree_core=types.SimpleNamespace(
            is_eagle=False, enable_external_cache_linker=False
        ),
        req_to_token_pool=types.SimpleNamespace(req_to_token=row),
        token_to_kv_pool_allocator=FakeAlloc(),
    )
    wrapper = UnifiedCacheLinkerWrapper(fake_cache, FakeLinker())

    kv = ReqKvInfo(req_pool_idx=0, kv_allocated_len=12, kv_committed_len=12)
    kv.set_evicted_seqlen(ComponentType.SWA, 4)
    req = types.SimpleNamespace(
        rid="dec-delta-nosync",
        origin_input_ids=[1, 2, 3, 4],
        output_ids=[5, 6, 7, 8, 9, 10, 11, 12],
        extra_key=None,
        cache_salt=None,
        kv=kv,
        session_id="s1",
    )

    # Scheduler thread call must NOT invoke bool() on the GPU SWA tensor!
    span = wrapper.offload_decode_delta(req, prompt_len=4, owned_kv_len=12)
    assert span == (4, 12)
    assert captured["tokens"] == 8

    # Background thread resolver sees unmapped 0s in SWA -> drops SWA + derived state, keeps FULL!
    expanded = [
        PoolTransfer(
            name=PoolName.KV,
            host_indices=torch.arange(8, 16, dtype=torch.int64),
            keys=["__delta_0__", "__delta_1__"],
            hit_policy=PoolHitPolicy.ALL_PAGES,
        ),
        PoolTransfer(
            name=PoolName.SWA,
            host_indices=torch.tensor([0, 0, 0, 0, 12, 13, 14, 15], dtype=torch.int64),
            keys=["__delta_0__", "__delta_1__"],
            hit_policy=PoolHitPolicy.TRAILING_PAGES,
        ),
        PoolTransfer(
            name=PoolName.DEEPSEEK_V4_C4_STATE,
            host_indices=torch.tensor([0, 0, 0, 0, 12, 13, 14, 15], dtype=torch.int64),
            keys=["__delta_0__", "__delta_1__"],
            hit_policy=PoolHitPolicy.TRAILING_PAGES,
        ),
    ]
    resolved = captured["hash_resolver"](expanded)
    assert [t.name for t in resolved] == [PoolName.KV]
    assert len(resolved[0].keys) == 2

    # When SWA indices are all valid (> 0), BOTH FULL and SWA/state are kept!
    expanded_ok = [
        PoolTransfer(
            name=PoolName.KV,
            host_indices=torch.arange(8, 16, dtype=torch.int64),
            keys=["__delta_0__", "__delta_1__"],
            hit_policy=PoolHitPolicy.ALL_PAGES,
        ),
        PoolTransfer(
            name=PoolName.SWA,
            host_indices=torch.arange(8, 16, dtype=torch.int64),
            keys=["__delta_0__", "__delta_1__"],
            hit_policy=PoolHitPolicy.TRAILING_PAGES,
        ),
    ]
    resolved_ok = captured["hash_resolver"](expanded_ok)
    assert [t.name for t in resolved_ok] == [PoolName.KV, PoolName.SWA]
    assert resolved_ok[1].keys == resolved_ok[0].keys


def test_head_segment_gb_override_in_stack_start_mooncake_l2(tmp_path):
    from evolving_infra.launch.__main__ import load as load_config
    from evolving_infra.launch.serve import Stack

    repo = Path(__file__).resolve().parents[2]
    cfg = load_config(repo / "examples/gb300/v41-flash-memv2.yaml")
    hosts = [f"10.0.0.{i + 1}" for i in range(12)]
    nics = {0: "mlx5_0", 1: "mlx5_1", 2: "mlx5_4", 3: "mlx5_5"}

    def _capture_started(rank: int) -> tuple[list[float], list[str]]:
        started = []
        with (
            mock.patch("evolving_infra.launch.hardware.gpu_count", return_value=4),
            mock.patch("evolving_infra.launch.hardware.address", side_effect=lambda h: h),
            mock.patch("evolving_infra.launch.serve._cpu_numa_node_for_nic", return_value=None),
            mock.patch.object(Stack, "wait", return_value=None),
            mock.patch.object(
                Stack,
                "start",
                side_effect=lambda name, argv, env=None: started.append((name, argv)),
            ),
            mock.patch("urllib.request.urlopen") as m_open,
        ):
            m_open.return_value.__enter__.return_value.read.return_value = b"seg0"
            stack = Stack(cfg, hosts, rank=rank, work_dir=tmp_path / f"r{rank}")
            stack.start_mooncake_l2(nics)
        seg_sizes = []
        master_argv: list[str] = []
        for name, argv in started:
            if name.startswith("mooncake-seg-"):
                seg_sizes.append(float(argv[argv.index("--segment-gb") + 1]))
            elif name == "mooncake-master":
                master_argv = list(argv)
        return seg_sizes, master_argv

    head_segs, master_argv = _capture_started(0)
    worker_segs, _ = _capture_started(1)
    assert len(head_segs) == 4 and sum(head_segs) == pytest.approx(320.0)
    assert len(worker_segs) == 4 and sum(worker_segs) == pytest.approx(480.0)
    assert "--allocation_strategy=free_ratio_first" in master_argv
    assert "--eviction_high_watermark_ratio=0.85" in master_argv
    assert "--eviction_ratio=0.05" in master_argv
    assert "--default_kv_soft_pin_ttl=3600000" in master_argv
    assert "--allow_evict_soft_pinned_objects=true" in master_argv
    assert "--client_ttl=600" in master_argv
    assert "--default_kv_lease_ttl=60000" in master_argv
    assert "--rpc_enable_tcp_no_delay=true" in master_argv
    assert "--drop_log_memory=true" in master_argv


def test_batch_exists_v2_two_stage_miss_short_circuit_and_swa_tail_window():
    from decoupled_engine.srt.mem_cache.hicache_storage import (
        PoolHitPolicy,
        PoolName,
        PoolTransfer,
    )
    from decoupled_engine.srt.mem_cache.storage.mooncake_store.mooncake_store import (
        MooncakeStore,
    )

    store = object.__new__(MooncakeStore)
    store.mem_pool_host = types.SimpleNamespace(kv_buffer=None)
    store.config_prefix = None
    store.mla_suffix = "cp0_pp0"
    store.mha_suffix = "cp0_pp0"
    store.is_mla_backend = True
    store.should_split_heads = False

    present: set[str] = set()
    exist_calls: list[list[str]] = []

    def _fake_batch_exist(key_strs):
        exist_calls.append(list(key_strs))
        return [1 if k in present else 0 for k in key_strs]

    store._batch_exist = _fake_batch_exist
    store._tag_keys = lambda ks: list(ks)
    store._get_hybrid_page_component_keys = (
        lambda ks, xfer: ([f"{k}_{xfer.name.value}" for k in ks], 1)
    )

    keys = [f"p{i}" for i in range(20)]
    transfers = [
        PoolTransfer(name=PoolName.KV, keys=keys, hit_policy=PoolHitPolicy.ALL_PAGES),
        PoolTransfer(
            name=PoolName.DEEPSEEK_V4_C2_INDEXER,
            keys=keys,
            hit_policy=PoolHitPolicy.ALL_PAGES,
        ),
        PoolTransfer(
            name=PoolName.SWA, keys=keys[-2:], hit_policy=PoolHitPolicy.TRAILING_PAGES
        ),
    ]

    # 1) Pure miss: short-circuits after probing primary ALL_PAGES pool only (1 RPC, 20 keys vs 60).
    res_miss = store.batch_exists_v2(keys, transfers, trailing_tail_window=4)
    assert res_miss.full_prefix_pages == 0
    assert res_miss.restorable_prefix_pages == []
    assert len(exist_calls) == 1
    assert len(exist_calls[0]) == 20

    # 2) Hit on first 16 pages (exact SWA at pages 14, 15): probes 20 primary + (16 indexer + 4 SWA) = 40 keys!
    exist_calls.clear()
    for i in range(16):
        present.add(f"p{i}_{PoolName.KV.value}")
        present.add(f"p{i}_{PoolName.DEEPSEEK_V4_C2_INDEXER.value}")
    present.add(f"p14_{PoolName.SWA.value}")
    present.add(f"p15_{PoolName.SWA.value}")

    res_hit = store.batch_exists_v2(keys, transfers, trailing_tail_window=4)
    assert res_hit.full_prefix_pages == 16
    assert res_hit.restorable_prefix_pages == [16]
    assert len(exist_calls) == 2
    assert len(exist_calls[0]) == 20
    # 16 indexer keys + ONLY 4 trailing SWA keys (not 20!)
    assert len(exist_calls[1]) == 20
    swa_probed = [k for k in exist_calls[1] if k.endswith(f"_{PoolName.SWA.value}")]
    assert swa_probed == [
        f"p12_{PoolName.SWA.value}",
        f"p13_{PoolName.SWA.value}",
        f"p14_{PoolName.SWA.value}",
        f"p15_{PoolName.SWA.value}",
    ]


def test_prelookup_waiting_requests_eliminates_sync_match_rpc():
    from decoupled_engine.srt.mem_cache.base_prefix_cache import MatchResult
    from decoupled_engine.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
    from decoupled_engine.srt.mem_cache.radix_cache import RadixKey
    from decoupled_engine.srt.mem_cache.unified_cache.components.base import (
        ComponentType,
        LinkerTransferPhase,
    )
    from decoupled_engine.srt.mem_cache.unified_cache.unified_cache_linker import (
        UnifiedCacheLinkerWrapper,
    )

    lookup_calls: list[tuple[str, int]] = []

    class FakeComp:
        component_type = ComponentType.FULL

        def build_external_linker_transfer(self, phase, node, keys):
            if phase == LinkerTransferPhase.LOOKUP:
                return PoolTransfer(name=PoolName.KV, keys=list(keys))
            return None

    class FakeBackend:
        pools = {PoolName.KV: object()}
        layer_done_counter = None
        stats = {"lookup_memo_hits": 0, "lookup_memo_misses": 0, "lookup_prelookup_hits": 0, "exact_hits": 0, "swa_branch_replays": 0}

        def lookup_with_full_prefix(self, rid, transfers, *, trailing_tail_window=0):
            lookup_calls.append((rid, len(transfers[0].keys)))
            return [len(transfers[0].keys)], len(transfers[0].keys)

        def close(self):
            pass

        def reset(self):
            pass

    root = types.SimpleNamespace(children={})
    fake_cache = types.SimpleNamespace(
        tree_components={ComponentType.FULL},
        components={ComponentType.FULL: FakeComp()},
        _components_tuple=(FakeComp(),),
        page_size=4,
        tree_core=types.SimpleNamespace(
            root_node=root,
            is_eagle=False,
            enable_external_cache_linker=False,
        ),
        swa_reprefill_tail_tokens=lambda req: 0,
        get_last_hash_value=lambda node: None,
        _all_reduce_attn_groups=lambda t, op: None,
    )
    backend = FakeBackend()
    wrapper = UnifiedCacheLinkerWrapper(fake_cache, backend)
    try:
        req = types.SimpleNamespace(
            rid="wait-1",
            full_untruncated_fill_ids=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
            extra_key=None,
            cache_salt=None,
            finished=lambda: False,
            pending_bootstrap=False,
            beam_group=None,
            positional_embed_overrides=None,
        )
        submitted = wrapper.prelookup_waiting_requests([req])
        assert submitted == 1
        # Wait for the background worker to finish before match() runs on scheduler thread.
        fut = next(iter(wrapper._prelookup_futures.values()))
        fut.result(timeout=5.0)
        assert len(lookup_calls) == 1

        base_match = MatchResult(
            device_prefix_len=0,
            last_device_node=0,
            last_host_node=0,
            host_hit_length=0,
            best_match_node=0,
        )
        res = wrapper.match(RadixKey(req.full_untruncated_fill_ids), req, base_match)
        # Consumed pre-warmed future with ZERO extra synchronous RPC!
        assert res.host_hit_length == 12
        assert len(lookup_calls) == 1
        assert backend.stats["lookup_prelookup_hits"] == 1

        # Regression: non-page-aligned prompt matching a full page-aligned L1 node
        # leaving a partial trailing page (< page_size) must NOT raise IndexError.
        child_node = types.SimpleNamespace(
            key=RadixKey([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]),
            evicted=False,
            children={},
            component_data={
                ComponentType.FULL: types.SimpleNamespace(value=torch.arange(12)),
            },
            hash_value=["h0", "h1", "h2"],
            get_last_hash_value=lambda: "h2",
        )
        root.children[child_node.key.child_key_at(0, 4)] = child_node
        req_unaligned = types.SimpleNamespace(
            rid="wait-unaligned",
            full_untruncated_fill_ids=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14],
            extra_key=None,
            cache_salt=None,
            finished=lambda: False,
            pending_bootstrap=False,
            beam_group=None,
            positional_embed_overrides=None,
        )
        # Should stop cleanly at offset=12 (2 trailing tokens < page=4) without raising!
        dev_len, last_h = wrapper._peek_device_prefix(
            RadixKey(req_unaligned.full_untruncated_fill_ids)
        )
        assert dev_len == 12 and last_h == "h2"
        assert wrapper.prelookup_waiting_requests([req_unaligned]) == 0
        # Regression (v2.5): once full-L1-hit, hit_markers, or miss_cache records
        # a request, subsequent prelookup_waiting_requests() calls MUST skip it in
        # O(1) before ever calling _peek_device_prefix or copying token_ids!
        assert "wait-unaligned" in wrapper._prelookup_skip
        wrapper.miss_cache["wait-miss"] = (0, 12)
        req_miss = types.SimpleNamespace(
            rid="wait-miss",
            full_untruncated_fill_ids=[9] * 12,
            finished=lambda: False,
            pending_bootstrap=False,
            beam_group=None,
            positional_embed_overrides=None,
        )
        with mock.patch.object(
            wrapper, "_peek_device_prefix", side_effect=AssertionError("must skip O(1)")
        ):
            assert wrapper.prelookup_waiting_requests([req, req_unaligned, req_miss]) == 0
        wrapper.release_request("wait-unaligned")
        assert "wait-unaligned" not in wrapper._prelookup_skip
    finally:
        wrapper.close()


def test_fast_miss_head_probe_cold_short_delta_and_deep_l2_hit():
    from decoupled_engine.srt.mem_cache.base_prefix_cache import MatchResult
    from decoupled_engine.srt.mem_cache.hicache_storage import (
        PoolHitPolicy,
        PoolName,
        PoolTransfer,
    )
    from decoupled_engine.srt.mem_cache.radix_cache import RadixKey
    from decoupled_engine.srt.mem_cache.unified_cache.components import ComponentType
    from decoupled_engine.srt.mem_cache.unified_cache.unified_cache_linker import (
        UnifiedCacheLinkerWrapper,
    )

    page = 4
    total_pages = 100
    full_tokens = list(range(1, total_pages * page + 1))

    class FakeComp:
        component_type = ComponentType.FULL
        sliding_window_size = 0

        def build_external_linker_transfer(self, phase, indices, keys):
            return PoolTransfer(
                name=PoolName.KV,
                device_indices=None,
                keys=list(keys),
                hit_policy=PoolHitPolicy.ALL_PAGES,
            )

    hit_depth_box = [0]
    lookup_key_counts: list[int] = []

    class FakeBackend:
        pools = {PoolName.KV: object()}
        layer_done_counter = object()
        stats = {
            "lookup_memo_hits": 0,
            "lookup_memo_misses": 0,
            "lookup_prelookup_hits": 0,
            "lookup_fast_miss_probes": 0,
            "exact_hits": 0,
            "swa_branch_replays": 0,
        }

        def lookup_with_full_prefix(self, rid, transfers, *, trailing_tail_window=0):
            n = len(transfers[0].keys)
            lookup_key_counts.append(n)
            depth = min(n, hit_depth_box[0])
            return list(range(1, depth + 1)), depth

        def close(self):
            pass

        def reset(self):
            pass

    fake_cache = types.SimpleNamespace(
        tree_components={ComponentType.FULL},
        components={ComponentType.FULL: FakeComp()},
        _components_tuple=(FakeComp(),),
        page_size=page,
        tree_core=types.SimpleNamespace(
            root_node=types.SimpleNamespace(children={}),
            is_eagle=False,
            enable_external_cache_linker=False,
        ),
        swa_reprefill_tail_tokens=lambda req: 0,
        get_last_hash_value=lambda node: None,
        _all_reduce_attn_groups=lambda t, op: None,
    )
    backend = FakeBackend()
    wrapper = UnifiedCacheLinkerWrapper(fake_cache, backend)
    base_match = MatchResult(
        device_prefix_len=0,
        last_device_node=0,
        last_host_node=0,
        host_hit_length=0,
        best_match_node=0,
    )
    try:
        # 1) Cold prompt (100 pages, 0 hit): single 16-page head probe, never sends 100 keys!
        hit_depth_box[0] = 0
        req_cold = types.SimpleNamespace(rid="cold-100")
        res_cold = wrapper.match(RadixKey(full_tokens), req_cold, base_match)
        assert res_cold.host_hit_length == 0
        assert lookup_key_counts == [16]
        assert backend.stats["lookup_fast_miss_probes"] == 1

        # 2) Short Decode-delta hit (4 pages inside 100-page tail): resolved in 1 tiny 16-page probe!
        lookup_key_counts.clear()
        hit_depth_box[0] = 4
        req_delta = types.SimpleNamespace(rid="delta-4")
        res_delta = wrapper.match(RadixKey(full_tokens), req_delta, base_match)
        assert res_delta.host_hit_length == 4 * page
        assert lookup_key_counts == [16]
        assert backend.stats["lookup_fast_miss_probes"] == 2

        # 3) Deep L2 hit (80 pages inside 100-page tail): probes 16, then seamlessly continues
        #    hashing from probe_hashes[-1] and hits all 80 pages with exact chained hashes!
        lookup_key_counts.clear()
        hit_depth_box[0] = 80
        req_deep = types.SimpleNamespace(rid="deep-80")
        res_deep = wrapper.match(RadixKey(full_tokens), req_deep, base_match)
        assert res_deep.host_hit_length == 80 * page
        assert lookup_key_counts == [16, 100]
        from decoupled_engine.srt.mem_cache.utils import get_storage_hash_str

        expected_hashes = get_storage_hash_str(
            RadixKey(full_tokens[: 80 * page]), None, page_size=page
        )
        assert wrapper.hit_markers["deep-80"].tail_hashes == expected_hashes
    finally:
        wrapper.close()


def test_skip_external_swa_store_offload_and_branch_replay(monkeypatch):
    """SGLANG_MOONCAKE_LINKER_SKIP_SWA=1 skips 5.7 MB/page SWA in Mooncake L2
    for Prefill offload, Decode delta offload, and Lookup, while reconstructing
    the 1-page SWA window via SWA branch replay on L2 hits."""
    from decoupled_engine.srt.mem_cache.base_prefix_cache import MatchResult
    from decoupled_engine.srt.mem_cache.hicache_storage import (
        PoolHitPolicy,
        PoolName,
        PoolTransfer,
    )
    from decoupled_engine.srt.mem_cache.radix_cache import RadixKey
    from decoupled_engine.srt.mem_cache.unified_cache.components import ComponentType
    from decoupled_engine.srt.mem_cache.unified_cache.unified_cache_linker import (
        UnifiedCacheLinkerWrapper,
    )

    monkeypatch.setenv("SGLANG_MOONCAKE_LINKER_SWA_BRANCH_REPLAY", "1")
    monkeypatch.setenv("SGLANG_MOONCAKE_LINKER_SKIP_SWA", "1")

    page = 4

    class FakeFullComp:
        component_type = ComponentType.FULL
        sliding_window_size = 0

        def build_external_linker_transfer(self, phase, indices, keys):
            return PoolTransfer(
                name=PoolName.KV,
                device_indices=None,
                keys=list(keys),
                hit_policy=PoolHitPolicy.ALL_PAGES,
            )

    class FakeSWAComp:
        component_type = ComponentType.SWA
        sliding_window_size = 2  # ceil(2 / 4) = 1 replay page

        def build_external_linker_transfer(self, phase, indices, keys):
            raise AssertionError("SWA transfer must NOT be built during LOOKUP when SKIP_SWA=1")

    lookup_pools_seen: list[list[PoolName]] = []
    offload_pools_seen: list[list[PoolName]] = []
    delta_pools_seen: list[list[PoolName]] = []
    hit_pages_box = [6]

    class FakeBackend:
        pools = {PoolName.KV: object(), PoolName.SWA: object()}
        layer_done_counter = object()
        stats = {
            "lookup_memo_hits": 0,
            "lookup_memo_misses": 0,
            "lookup_prelookup_hits": 0,
            "lookup_fast_miss_probes": 0,
            "exact_hits": 0,
            "swa_branch_replays": 0,
            "skipped_reoffload_tokens": 0,
        }

        def lookup_with_full_prefix(self, rid, transfers, *, trailing_tail_window=0):
            lookup_pools_seen.append([t.name for t in transfers])
            d = min(len(transfers[0].keys), hit_pages_box[0])
            return list(range(1, d + 1)), d

        def offload(self, transfers, session_id=None, *, soft_pin=False):
            offload_pools_seen.append([t.name for t in transfers])
            return True

        def offload_delta_pages(
            self, transfers, *, release_payload, tokens, session_id=None, hash_resolver=None
        ):
            delta_pools_seen.append([t.name for t in transfers])
            return True

        def close(self):
            pass

        def reset(self):
            pass

    node = types.SimpleNamespace(
        id=1,
        key=list(range(16)),
        parent=None,
        children={},
        hit_count=0,
        external_cache_stored=False,
    )
    root = types.SimpleNamespace(children={})
    node.parent = root

    class FakeTreeCore:
        root_node = root
        is_eagle = False
        enable_external_cache_linker = False

        def build_external_linker_offload_transfers(self, nid):
            return [
                PoolTransfer(
                    name=PoolName.KV,
                    device_indices=torch.arange(16, dtype=torch.int64),
                    keys=["k0", "k1", "k2", "k3"],
                    hit_policy=PoolHitPolicy.ALL_PAGES,
                ),
                PoolTransfer(
                    name=PoolName.SWA,
                    device_indices=torch.arange(4, dtype=torch.int64),
                    keys=["k3"],
                    hit_policy=PoolHitPolicy.TRAILING_PAGES,
                ),
            ]

        def node_by_id(self, nid):
            return node

        def mark_external_linker_offload_pending(self, nid):
            pass

        def finish_external_linker_offload(self, nids, lock_id, ok):
            pass

    full_c = FakeFullComp()
    swa_c = FakeSWAComp()
    fake_cache = types.SimpleNamespace(
        tree_components={ComponentType.FULL, ComponentType.SWA},
        components={ComponentType.FULL: full_c, ComponentType.SWA: swa_c},
        _components_tuple=(full_c, swa_c),
        page_size=page,
        tree_core=FakeTreeCore(),
        decoder_swa_bounded_replay=True,
        req_to_token_pool=types.SimpleNamespace(
            req_to_token=torch.arange(64, dtype=torch.int32).reshape(1, 64)
        ),
        token_to_kv_pool_allocator=types.SimpleNamespace(
            translate_swa_indices_for_transfer=lambda x: x
        ),
        inc_lock_ref=lambda nid: types.SimpleNamespace(to_dec_params=lambda: None),
        dec_lock_ref=lambda nid, p: None,
        get_last_hash_value=lambda n: None,
        _all_reduce_attn_groups=lambda t, op: None,
    )
    backend = FakeBackend()
    wrapper = UnifiedCacheLinkerWrapper(fake_cache, backend)
    assert wrapper._skip_external_swa_store is True
    try:
        # 1) Lookup skips SWA completely and uses SWA branch replay (F - 1 = 5 pages)
        base_match = MatchResult(
            device_prefix_len=0,
            last_device_node=0,
            last_host_node=0,
            host_hit_length=0,
            best_match_node=0,
        )
        req = types.SimpleNamespace(rid="r-replay")
        res = wrapper.match(RadixKey(list(range(1, 41))), req, base_match)
        assert lookup_pools_seen == [[PoolName.KV]]
        assert res.swa_branch_replay is True
        assert res.host_hit_length == 5 * page
        assert res.swa_branching_seqlen == 6 * page
        assert res.swa_host_hit_length == 0
        assert backend.stats["swa_branch_replays"] == 1

        # 2) Short 1-page hit (<= 1 replay page) cleanly falls back to miss
        hit_pages_box[0] = 1
        req_short = types.SimpleNamespace(rid="r-short")
        res_short = wrapper.match(RadixKey(list(range(1, 41))), req_short, base_match)
        assert res_short.host_hit_length == 0

        # 3) Prefill offload drops SWA transfer
        wrapper.offload_nodes([1])
        assert offload_pools_seen == [[PoolName.KV]]

        # 4) Decode delta offload drops SWA transfer
        decode_req = types.SimpleNamespace(
            origin_input_ids=list(range(1, 9)),
            output_ids=list(range(9, 25)),
            kv=types.SimpleNamespace(
                req_pool_idx=0,
                cache_protected_len=8,
                get_evicted_seqlen=lambda ct: 0,
            ),
            extra_key=None,
            cache_salt=None,
            session_id="s1",
            decode_delta_prompt_tail_hash="anchor",
        )
        span = wrapper.offload_decode_delta(decode_req, prompt_len=8, owned_kv_len=24)
        assert span == (8, 24)
        assert delta_pools_seen == [[PoolName.KV]]
    finally:
        wrapper.close()


def test_soft_pin_shared_roots_and_mooncake_store_replicate_config(monkeypatch):
    """Shared radix roots (shallow depth, branched, or hit) pass soft_pin=True
    while deep unshared leaves pass soft_pin=False; MooncakeStore sets
    ReplicateConfig.soft_pin_action = SoftPinAction.ENABLE when supported."""
    from decoupled_engine.srt.mem_cache.hicache_storage import (
        PoolHitPolicy,
        PoolName,
        PoolTransfer,
    )
    from decoupled_engine.srt.mem_cache.storage.mooncake_store.mooncake_store import (
        MooncakeStore,
    )
    from decoupled_engine.srt.mem_cache.unified_cache.components import ComponentType
    from decoupled_engine.srt.mem_cache.unified_cache.unified_cache_linker import (
        UnifiedCacheLinkerWrapper,
    )

    monkeypatch.setenv("SGLANG_MOONCAKE_SOFT_PIN_SHARED_ROOTS", "1")
    monkeypatch.setenv("SGLANG_MOONCAKE_SOFT_PIN_MAX_DEPTH_TOKENS", "16")

    root = types.SimpleNamespace(id=0, key=[], parent=None, children={}, hit_count=0)
    # 1) Shallow root [0, 16) -> soft_pin=True (node_start=0 < 16)
    n_shallow = types.SimpleNamespace(
        id=1, key=[0] * 16, parent=root, children={}, hit_count=0, external_cache_stored=False
    )
    # 2) Deep unshared leaf [16, 32) -> soft_pin=False
    n_deep_leaf = types.SimpleNamespace(
        id=2, key=[0] * 16, parent=n_shallow, children={}, hit_count=0, external_cache_stored=False
    )
    # 3) Deep branch [16, 32) with child -> soft_pin=True
    n_deep_branch = types.SimpleNamespace(
        id=3,
        key=[0] * 16,
        parent=n_shallow,
        children={"c": object()},
        hit_count=0,
        external_cache_stored=False,
    )
    # 4) Deep reused node [16, 32) with hit_count=2 -> soft_pin=True
    n_deep_hit = types.SimpleNamespace(
        id=4, key=[0] * 16, parent=n_shallow, children={}, hit_count=2, external_cache_stored=False
    )
    nodes = {1: n_shallow, 2: n_deep_leaf, 3: n_deep_branch, 4: n_deep_hit}
    recorded_pins: list[tuple[int, bool]] = []

    class FakeBackend:
        pools = {PoolName.KV: object()}
        layer_done_counter = object()

        def offload(self, transfers, session_id=None, *, soft_pin=False):
            recorded_pins.append((int(transfers[0].keys[0]), bool(soft_pin)))
            return True

        def close(self):
            pass

        def reset(self):
            pass

    class FakeTreeCore:
        root_node = root
        is_eagle = False
        enable_external_cache_linker = False

        def build_external_linker_offload_transfers(self, nid):
            return [
                PoolTransfer(
                    name=PoolName.KV,
                    device_indices=torch.arange(16, dtype=torch.int64),
                    keys=[str(nid)],
                    hit_policy=PoolHitPolicy.ALL_PAGES,
                )
            ]

        def node_by_id(self, nid):
            return nodes[nid]

        def mark_external_linker_offload_pending(self, nid):
            pass

        def finish_external_linker_offload(self, nids, lock_id, ok):
            pass

    full_c = types.SimpleNamespace(component_type=ComponentType.FULL, sliding_window_size=0)
    fake_cache = types.SimpleNamespace(
        tree_components={ComponentType.FULL},
        components={ComponentType.FULL: full_c},
        _components_tuple=(full_c,),
        page_size=4,
        tree_core=FakeTreeCore(),
        inc_lock_ref=lambda nid: types.SimpleNamespace(to_dec_params=lambda: None),
        dec_lock_ref=lambda nid, p: None,
        _all_reduce_attn_groups=lambda t, op: None,
    )
    wrapper = UnifiedCacheLinkerWrapper(fake_cache, FakeBackend())
    try:
        wrapper.offload_nodes([1, 2, 3, 4])
        assert recorded_pins == [(1, True), (2, False), (3, True), (4, True)]
    finally:
        wrapper.close()

    # Verify MooncakeStore._put_batch_zero_copy_impl sets ReplicateConfig.soft_pin_action
    class FakeSoftPinAction:
        PRESERVE = 0
        ENABLE = 1
        DISABLE = 2

    class FakeReplicateConfig:
        def __init__(self):
            self.soft_pin_action = FakeSoftPinAction.PRESERVE
            self.group_ids = None
            self.session_ids = None

    captured_cfgs = []

    class FakeRawStore:
        def batch_put_from_multi_buffers(self, keys, ptrs, sizes, cfg):
            captured_cfgs.append(cfg)
            return [0] * len(keys)

    ms_obj = MooncakeStore.__new__(MooncakeStore)
    ms_obj.store = FakeRawStore()
    ms_obj._use_group_semantics = False
    ms_obj._replicate_config_cls = FakeReplicateConfig
    ms_obj._soft_pin_action_enum = FakeSoftPinAction

    ms_obj._put_batch_zero_copy_impl(["k1"], [[100]], [[64]], soft_pin=True)
    ms_obj._put_batch_zero_copy_impl(["k2"], [[200]], [[64]], soft_pin=False)
    assert len(captured_cfgs) == 2
    assert captured_cfgs[0].soft_pin_action == FakeSoftPinAction.ENABLE
    assert captured_cfgs[1].soft_pin_action == FakeSoftPinAction.PRESERVE


def test_v41_flash_memv2_yaml_eviction_hardening():
    """v41-flash-memv2.yaml enables SKIP_SWA, SOFT_PIN_SHARED_ROOTS, 5.47 TB L2,
    and 0.85 eviction watermark to prevent the 817904 eviction cliff."""
    from pathlib import Path
    import yaml

    cfg_path = (
        Path(__file__).resolve().parents[2]
        / "examples"
        / "gb300"
        / "v41-flash-memv2.yaml"
    )
    cfg = yaml.safe_load(cfg_path.read_text())
    mc = cfg["mooncake_l2"]
    assert mc["segment_gb_per_node"] == 480
    assert mc["head_segment_gb"] == 320
    assert mc["eviction_high_watermark_ratio"] == 0.85
    assert mc["eviction_ratio"] == 0.05
    assert mc["default_kv_lease_ttl"] == 60000
    assert mc["client_ttl"] == 600
    assert mc["default_kv_soft_pin_ttl"] == 3600000
    assert mc["allow_evict_soft_pinned_objects"] is True
    p_env = cfg["roles"]["prefill"]["engine_env"]
    d_env = cfg["roles"]["decode"]["engine_env"]
    assert p_env["SGLANG_MOONCAKE_LINKER_SKIP_SWA"] == 1
    assert p_env["SGLANG_MOONCAKE_SOFT_PIN_SHARED_ROOTS"] == 1
    assert p_env["SGLANG_MOONCAKE_SOFT_PIN_MAX_DEPTH_TOKENS"] == 65536
    assert p_env["SGLANG_HICACHE_PREFETCH_MAX_TOKENS"] == 1048576
    assert d_env["SGLANG_MOONCAKE_LINKER_SKIP_SWA"] == 1


def test_load_whole_batch_retries_once_on_lease_expired_after_refresh():
    """Transient LEASE_EXPIRED failures in load_whole_batch refresh leases via
    batch_is_exist and retry failed pages once before raising."""
    from decoupled_engine.srt.mem_cache.hicache_storage import (
        PoolHitPolicy,
        PoolName,
        PoolTransfer,
    )

    class _Counter:
        def __init__(self):
            self.completed = []

        def complete(self, idx, layer):
            self.completed.append((idx, layer))

    def _make_linker(storage):
        linker = object.__new__(MooncakeDirectLinker)
        linker.storage = storage
        linker.num_layers = 2
        linker.page_size = 2
        linker.layer_done_counter = _Counter()
        linker.stats = {"load_tokens": 0, "load_ms": 0.0}
        linker._maybe_log_stats = lambda: None
        return linker

    # Case 1: Partial page failure (1 of 2 pages returns False), batch_is_exist refreshes -> retry succeeds on only the failed page.
    calls = []
    refreshed_keys = []

    class _PartialLeaseStorage:
        def _get_hybrid_page_component_keys(self, keys, transfer):
            return [f"{k}_c1" for k in keys], 1

        def _tag_keys(self, keys):
            return [f"tag:{k}" for k in keys]

        def _batch_exist(self, keys):
            refreshed_keys.append(list(keys))
            return [1] * len(keys)

        def batch_get_v2(self, transfers):
            calls.append([(t.name, list(t.keys), t.host_indices.tolist()) for t in transfers])
            if len(calls) == 1:
                return {PoolName.DEEPSEEK_V4_C1: [True, False]}
            return {PoolName.DEEPSEEK_V4_C1: [True]}

    linker = _make_linker(_PartialLeaseStorage())
    t_full = PoolTransfer(
        name=PoolName.DEEPSEEK_V4_C1,
        keys=["k0", "k1"],
        host_indices=torch.tensor([10, 11, 20, 21]),
        hit_policy=PoolHitPolicy.ALL_PAGES,
    )
    linker.load_whole_batch(7, [[t_full]])
    assert len(calls) == 2
    assert calls[1] == [(PoolName.DEEPSEEK_V4_C1, ["k1"], [20, 21])]
    assert refreshed_keys == [["tag:k1_c1"]]
    assert linker.layer_done_counter.completed == [(7, 0), (7, 1)]

    # Case 2: C++ RuntimeError("LEASE_EXPIRED (-706)") refreshes all keys and succeeds on retry.
    calls2 = []
    refreshed2 = []

    class _ExcLeaseStorage(_PartialLeaseStorage):
        def _batch_exist(self, keys):
            refreshed2.append(list(keys))
            return [1] * len(keys)

        def batch_get_v2(self, transfers):
            calls2.append([list(t.keys) for t in transfers])
            if len(calls2) == 1:
                raise RuntimeError("BatchGet failed: LEASE_EXPIRED (-706)")
            return {PoolName.DEEPSEEK_V4_C1: [True, True]}

    linker2 = _make_linker(_ExcLeaseStorage())
    linker2.load_whole_batch(8, [[t_full]])
    assert len(calls2) == 2
    assert refreshed2 == [["tag:k0_c1", "tag:k1_c1"]]
    assert linker2.layer_done_counter.completed == [(8, 0), (8, 1)]

    # Case 3: Genuine miss (batch_is_exist returns 0) must NOT retry and must raise RuntimeError.
    calls3 = []

    class _GenuineMissStorage(_PartialLeaseStorage):
        def _batch_exist(self, keys):
            return [0] * len(keys)

        def batch_get_v2(self, transfers):
            calls3.append([list(t.keys) for t in transfers])
            return {PoolName.DEEPSEEK_V4_C1: [True, False]}

    linker3 = _make_linker(_GenuineMissStorage())
    with pytest.raises(RuntimeError, match="Mooncake whole-batch direct RDMA get failed"):
        linker3.load_whole_batch(9, [[t_full]])
    assert len(calls3) == 1







def test_final_meta_prompt_tail_hash_wire_roundtrip_and_validation():
    """Verify FinalMeta.prompt_tail_hash round-trips over pull protocol wire format
    and cleanly drops absent or malformed values for backward compatibility."""
    from decoupled_engine.srt.disaggregation.pull.api import FinalMeta
    from decoupled_engine.srt.disaggregation.pull.protocol import (
        decode,
        encode,
        make_final,
    )

    valid_hash = "a" * 64
    meta = FinalMeta(
        transfer_id=42,
        total_tokens=1024,
        aux_index=3,
        state_indices={},
        prompt_tail_hash=valid_hash,
    )
    msg = make_final(final=meta, attempt_id=1)
    assert msg.payload.get("prompt_tail_hash") == valid_hash
    decoded = decode(encode(msg)).final()
    assert decoded.prompt_tail_hash == valid_hash

    # Absent or malformed prompt_tail_hash must be omitted on encode and decode to None.
    for bad in (None, "", "abc", "g" * 64, "a" * 63, "a" * 65):
        m_bad = FinalMeta(
            transfer_id=43,
            total_tokens=1024,
            aux_index=4,
            state_indices={},
            prompt_tail_hash=bad,
        )
        wire_msg = make_final(final=m_bad, attempt_id=1)
        assert "prompt_tail_hash" not in wire_msg.payload
        assert decode(encode(wire_msg)).final().prompt_tail_hash is None


def test_decode_delta_prompt_tail_hash_exact_parity_and_no_prompt_rescan():
    """Verify P->D prompt_tail_hash handoff yields bit-for-bit identical page hashes
    to full-prompt hashing for both page-aligned and non-page-aligned prompts while
    NEVER reading or copying origin_input_ids[:delta_start] on Decode."""
    from decoupled_engine.srt.disaggregation.pull.api import FinalMeta
    from decoupled_engine.srt.disaggregation.symmetric.export_table import ExportTable
    from decoupled_engine.srt.managers.schedule_batch import ReqKvInfo
    from decoupled_engine.srt.mem_cache.base_prefix_cache import ComponentType
    from decoupled_engine.srt.mem_cache.hicache_storage import (
        PoolHitPolicy,
        PoolName,
        PoolTransfer,
    )
    from decoupled_engine.srt.mem_cache.radix_cache import RadixKey
    from decoupled_engine.srt.mem_cache.utils import get_storage_hash_str
    from decoupled_engine.srt.mem_cache.unified_cache.unified_cache_linker import (
        UnifiedCacheLinkerWrapper,
    )

    page = 4
    # Test both exact page-aligned prompt (len=16 -> 4 pages) and unaligned prompt
    # (len=18 -> 4 full pages + 2 partial prompt tokens merged with output into page 4!).
    for prompt_len in (16, 18):
        origin = list(range(100, 100 + prompt_len))
        output = list(range(500, 500 + 10))
        prompt_pages = prompt_len // page
        delta_start = prompt_pages * page
        full_ids = origin + output
        delta_end = (len(full_ids) // page) * page

        # Ground truth: full-chain storage hashes from token 0.
        expected_all = get_storage_hash_str(
            RadixKey(full_ids[:delta_end]), None, page_size=page
        )
        prompt_tail_hash = expected_all[prompt_pages - 1]
        expected_delta = expected_all[prompt_pages:]

        # ExportTable._prompt_tail_hash_for must validate page count match.
        et = object.__new__(ExportTable)
        et.page_size = page
        req_p = types.SimpleNamespace(
            decode_delta_prompt_tail_hash=prompt_tail_hash,
            decode_delta_prompt_tail_pages=prompt_pages,
        )
        assert et._prompt_tail_hash_for(req_p, prompt_len) == prompt_tail_hash
        # Mismatched page boundary returns None safely.
        assert et._prompt_tail_hash_for(req_p, prompt_len + page) is None

        # Custom sequence that explodes if Decode ever touches tokens before delta_start!
        class _GuardedOrigin:
            def __init__(self, data: list[int], forbidden_below: int):
                self._data = data
                self._forbidden_below = forbidden_below

            def __len__(self) -> int:
                return len(self._data)

            def __getitem__(self, item):
                if isinstance(item, slice):
                    start = 0 if item.start is None else item.start
                    stop = len(self._data) if item.stop is None else item.stop
                    if stop > start and start < self._forbidden_below:
                        raise AssertionError(
                            f"Decode touched prompt prefix [{start}:{stop}) < {self._forbidden_below}!"
                        )
                    return self._data[item]
                raise AssertionError("Unexpected scalar access")

        captured = {}

        class FakeLinker:
            pools = {PoolName.KV: object()}
            layer_done_counter = None

            def offload_delta_pages(
                self,
                transfers,
                *,
                release_payload,
                tokens,
                session_id=None,
                hash_resolver=None,
            ):
                captured["transfers"] = transfers
                captured["hash_resolver"] = hash_resolver
                return True

        full_comp = types.SimpleNamespace(component_type=ComponentType.FULL)
        row = torch.arange(1, 1 + delta_end, dtype=torch.int64).unsqueeze(0)
        fake_cache = types.SimpleNamespace(
            page_size=page,
            decoder_swa_bounded_replay=False,
            tree_components=(ComponentType.FULL,),
            components={ComponentType.FULL: full_comp},
            _components_tuple=(full_comp,),
            tree_core=types.SimpleNamespace(
                is_eagle=False, enable_external_cache_linker=False
            ),
            req_to_token_pool=types.SimpleNamespace(req_to_token=row),
            token_to_kv_pool_allocator=types.SimpleNamespace(),
        )
        wrapper = UnifiedCacheLinkerWrapper(fake_cache, FakeLinker())
        kv = ReqKvInfo(req_pool_idx=0, kv_allocated_len=delta_end, kv_committed_len=delta_end)
        req_d = types.SimpleNamespace(
            rid=f"dec-anchor-{prompt_len}",
            origin_input_ids=_GuardedOrigin(origin, delta_start),
            output_ids=output,
            extra_key=None,
            cache_salt=None,
            kv=kv,
            session_id="s-anchor",
            decode_delta_prompt_tail_hash=prompt_tail_hash,
            decode_delta_prompt_tail_pages=prompt_pages,
        )
        span = wrapper.offload_decode_delta(
            req_d, prompt_len=prompt_len, owned_kv_len=delta_end
        )
        assert span == (delta_start, delta_end)
        placeholder = [
            PoolTransfer(
                name=PoolName.KV,
                host_indices=torch.arange(delta_start + 1, delta_end + 1, dtype=torch.int64),
                keys=[f"__delta_{i}__" for i in range(len(expected_delta))],
                hit_policy=PoolHitPolicy.ALL_PAGES,
            )
        ]
        resolved = captured["hash_resolver"](placeholder)
        assert resolved[0].keys == expected_delta


def test_mooncake_delta_side_stream_staging_and_pinned_pool_reuse(monkeypatch):
    """Verify _stage_delta_indices_async copies GPU delta indices on the dedicated
    side stream, deduplicates shared GPU index tensors, hands pure CPU int64
    tensors to batch_set_v2, and recycles pinned buffers."""
    import contextlib
    import threading
    from decoupled_engine.srt.mem_cache.hicache_storage import (
        PoolHitPolicy,
        PoolName,
        PoolTransfer,
    )
    from decoupled_engine.srt.mem_cache.storage.mooncake_store import (
        mooncake_direct_linker as mdl,
    )
    from decoupled_engine.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import (
        _DeltaOffloadTask,
    )

    events_recorded = []
    waited_events = []
    stream_entered = []

    class _FakeEvent:
        def __init__(self):
            self.synced = False
            self.stream = None

        def record(self, stream=None):
            self.stream = stream
            events_recorded.append(stream)

        def synchronize(self):
            self.synced = True

    class _FakeStream:
        def __init__(self, name):
            self.name = name

        def wait_event(self, evt):
            waited_events.append((self.name, evt))

    @contextlib.contextmanager
    def _fake_stream_ctx(s):
        stream_entered.append(s.name)
        yield

    monkeypatch.setattr(
        mdl,
        "device_module",
        types.SimpleNamespace(Event=_FakeEvent, stream=_fake_stream_ctx),
    )

    # Lightweight fake GPU tensor wrapper around a real CPU tensor so .is_cuda is True
    # and pinned[:n].copy_(flat, non_blocking=True) succeeds on CPU-only test runners.
    class _FakeGpuTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    copy_stream = _FakeStream("delta_copy")
    fwd_stream = _FakeStream("forward")

    linker = object.__new__(MooncakeDirectLinker)
    linker._delta_copy_stream = copy_stream
    linker._delta_pin_memory = False
    linker._delta_pinned_pool = []
    linker._delta_pool_lock = threading.Lock()
    linker.forward_stream = fwd_stream

    shared_gpu = torch.tensor([11, 12, 13, 14], dtype=torch.int32).as_subclass(
        _FakeGpuTensor
    )
    t_c1 = PoolTransfer(
        name=PoolName.DEEPSEEK_V4_C1,
        keys=["k0"],
        host_indices=shared_gpu,
        hit_policy=PoolHitPolicy.ALL_PAGES,
    )
    t_c2 = PoolTransfer(
        name=PoolName.DEEPSEEK_V4_C2,
        keys=["k0"],
        host_indices=shared_gpu,
        hit_policy=PoolHitPolicy.ALL_PAGES,
    )

    ready_events, staged_copies, gpu_refs = linker._stage_delta_indices_async([t_c1, t_c2])
    assert len(ready_events) == 1
    assert stream_entered == ["delta_copy"]
    assert len(waited_events) == 2  # cur_evt + forward_stream kv_evt
    assert len(gpu_refs) == 1  # shared GPU tensor copied ONCE, not twice!
    assert staged_copies[0][0] is staged_copies[1][0]  # single shared pinned buffer

    task = _DeltaOffloadTask(
        transfers=[t_c1, t_c2],
        tokens=4,
        ready_events=ready_events,
        release_payload="rel",
        staged_cpu_copies=staged_copies,
        staged_gpu_refs=gpu_refs,
    )
    linker._materialize_delta_cpu_indices(task)
    assert ready_events[0].synced is True
    assert task.staged_gpu_refs is None
    assert task.staged_cpu_copies is None
    assert len(linker._delta_pinned_pool) == 1  # recycled cleanly!
    # Both transfers now carry pure CPU int64 tensors sharing the same materialized tensor.
    assert t_c1.host_indices is t_c2.host_indices
    assert not t_c1.host_indices.is_cuda
    assert t_c1.host_indices.dtype == torch.int64
    assert t_c1.host_indices.tolist() == [11, 12, 13, 14]


def test_mooncake_delta_offload_batch_coalescing_and_shutdown_sentinel():
    """Verify offload_thread_func coalesces compatible queued _DeltaOffloadTasks into
    one batch_set_v2 RPC, splits on session_id or duplicate keys, tracks per-task
    pass/fail accurately, and never drops the None shutdown sentinel."""
    import threading
    from queue import Queue
    from decoupled_engine.srt.mem_cache.hicache_storage import (
        PoolHitPolicy,
        PoolName,
        PoolTransfer,
    )
    from decoupled_engine.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import (
        _DeltaOffloadTask,
    )

    rpc_calls = []

    class _FakeStorage:
        def batch_set_v2(self, transfers, extra_info=None):
            sess = extra_info.extra_info.get("session_id") if extra_info else None
            rpc_calls.append(
                (
                    sess,
                    [
                        (t.name, list(t.keys), t.host_indices.tolist())
                        for t in transfers
                    ],
                )
            )
            # Fail only key "k_bad" to verify per-task failure isolation inside a coalesced RPC!
            return {
                t.name: [k != "k_bad" for k in t.keys]
                for t in transfers
            }

    linker = object.__new__(MooncakeDirectLinker)
    linker.storage = _FakeStorage()
    linker.offload_owner = True
    linker.offload_queue = Queue()
    linker.offload_results = Queue()
    linker.completed_delta_offloads = Queue()
    linker._delta_max_batch = 16
    linker._delta_pinned_pool = []
    linker._delta_pool_lock = threading.Lock()
    linker.stats = {
        "delta_offload": 0,
        "delta_offload_tokens": 0,
        "delta_offload_ms": 0.0,
    }
    linker._maybe_log_stats = lambda force=False: None

    def _mk(keys, vals, payload, sess):
        return _DeltaOffloadTask(
            transfers=[
                PoolTransfer(
                    name=PoolName.DEEPSEEK_V4_C1,
                    keys=keys,
                    host_indices=torch.tensor(vals, dtype=torch.int64),
                    hit_policy=PoolHitPolicy.ALL_PAGES,
                )
            ],
            tokens=len(vals),
            ready_events=[],
            release_payload=payload,
            session_id=sess,
        )

    # Enqueue 4 tasks + None shutdown sentinel BEFORE starting worker thread so the
    # drain loop exercises coalescing, key-conflict split, session split, AND None deferral!
    linker.offload_queue.put(_mk(["k1"], [1, 2], "p1", "sessA"))
    linker.offload_queue.put(_mk(["k_bad"], [3, 4], "p2", "sessA"))  # coalesced with p1!
    linker.offload_queue.put(_mk(["k1"], [5, 6], "p3", "sessA"))  # duplicate key -> split!
    linker.offload_queue.put(_mk(["k2"], [7, 8], "p4", "sessB"))  # different session -> split!
    linker.offload_queue.put(None)  # shutdown sentinel immediately after delta tasks!

    t = threading.Thread(target=linker.offload_thread_func, daemon=True)
    t.start()
    t.join(timeout=5.0)
    assert not t.is_alive(), "offload_thread_func hung — None shutdown sentinel was lost!"
    linker.offload_queue.join()

    # Expect exactly 3 RPCs: [p1+p2 merged], [p3 key-split], [p4 session-split].
    assert len(rpc_calls) == 3
    assert rpc_calls[0] == ("sessA", [(PoolName.DEEPSEEK_V4_C1, ["k1", "k_bad"], [1, 2, 3, 4])])
    assert rpc_calls[1] == ("sessA", [(PoolName.DEEPSEEK_V4_C1, ["k1"], [5, 6])])
    assert rpc_calls[2] == ("sessB", [(PoolName.DEEPSEEK_V4_C1, ["k2"], [7, 8])])

    completed = []
    while not linker.completed_delta_offloads.empty():
        completed.append(linker.completed_delta_offloads.get_nowait())
    assert completed == [
        (True, "p1"),
        (False, "p2"),
        (True, "p3"),
        (True, "p4"),
    ]
    assert linker.stats["delta_offload"] == 3
    assert linker.stats["delta_offload_tokens"] == 6


def test_check_hicache_events_single_tp_rank_fast_path():
    """Verify UnifiedRadixCache.check_hicache_events skips tensor allocation and
    collective all-reduce when attn_tp has no TP peers (DP-attention Decode)."""
    from decoupled_engine.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    events = []

    class _FakeLinker:
        def drain_completed_delta_offloads(self):
            events.append("drain_delta")

        def num_completed_offloads(self):
            return 2

        def take_completed_offloads(self, n):
            events.append(("take", n))
            return [True, False]

        def commit_completed_offloads(self, statuses):
            events.append(("commit", statuses))

    cache = object.__new__(UnifiedRadixCache)
    cache.linker = _FakeLinker()
    cache._has_tp_peers = lambda: False

    def _forbid_all_reduce(*_args, **_kwargs):
        raise AssertionError("Must not invoke all-reduce when _has_tp_peers() is False!")

    cache._all_reduce_attn_groups = _forbid_all_reduce
    cache.check_hicache_events()
    assert events == [
        "drain_delta",
        ("take", 2),
        ("commit", [True, False]),
    ]
