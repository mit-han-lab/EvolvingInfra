# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""A prompt that branches inside an earlier prompt reuses its cached FULL KV up to one SWA window before the
branch point (SWA branch replay, UnifiedRadixCache._match_swa_branch_replay).

The radix tree keeps an exported prompt's SWA (sliding-window) KV only on its tail pages
(symmetric/export_table.py trim_swa), and a match may end only after a cached SWA window
(SWAComponent.create_match_validator). A later prompt whose shared prefix ends inside the earlier one (a branch
point: a subagent preamble, a rewritten tail, a fork) used to back off to the deepest page with a cached window,
often to 0, although every FULL page was cached. With SWA branch replay the match ends R = ceil_page(window)
before the branch point; the request recomputes the rest from an empty window.

Needs the engine (decoupled_engine), DeepSeek-V4.1's geometry: page 256, SWA window 128, so R = 256. Real paged
pools and a real radix tree. The host-tier test needs CUDA (the HiCache controller); the others run on CPU.
"""
import dataclasses
import unittest
from array import array

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.mem_cache.base_prefix_cache import (  # noqa: E402
    EvictParams,
    InitLoadBackParams,
    InsertParams,
    MatchPrefixParams,
)
from decoupled_engine.srt.mem_cache.cache_init_params import CacheInitParams  # noqa: E402
from decoupled_engine.srt.mem_cache.common import match_kv_cache  # noqa: E402
from decoupled_engine.srt.mem_cache.memory_pool import ReqToTokenPool  # noqa: E402
from decoupled_engine.srt.mem_cache.radix_cache import RadixKey  # noqa: E402
from decoupled_engine.srt.mem_cache.unified_cache.components import ComponentType  # noqa: E402
from decoupled_engine.srt.mem_cache.unified_radix_cache import UnifiedRadixCache  # noqa: E402
from decoupled_engine.test.unified_allocator_fixtures import (  # noqa: E402
    build_swa_pool,
    setup_allocator_context,
)

PAGE, WINDOW = 256, 128
REPLAY = 256  # ceil_page(WINDOW): a replay starts on a page boundary
FULL, SWA = ComponentType.FULL, ComponentType.SWA


def _pages(n, start):
    return list(range(start, start + n * PAGE))


# An earlier prompt of 8 pages, cached as an export leaves it: SWA only on its last 2 pages.
EARLIER = _pages(8, 0)
KEPT_TAIL = 6 * PAGE


def _cache(window=WINDOW):
    setup_allocator_context()
    allocator = build_swa_pool(page_size=PAGE, lazy=False)
    params = CacheInitParams(
        disable=False,
        req_to_token_pool=ReqToTokenPool(
            size=4, max_context_len=100 * PAGE, device="cpu", enable_memory_saver=False
        ),
        token_to_kv_pool_allocator=allocator,
        page_size=PAGE,
        sliding_window_size=window,
        tree_components=(FULL, SWA),
        tree_core_backend="python",
    )
    # Set as an attribute, so the same tests run on a base without the option.
    params.swa_branch_replay = True
    return allocator, UnifiedRadixCache(params)


def _cache_prompt(allocator, cache, tokens, swa_from, value=None):
    """Cache a prompt as an export's release insert leaves it: FULL on every page, SWA only from `swa_from` on
    (export_table.trim_swa freed the rest)."""
    if value is None:
        value = allocator.alloc(len(tokens))
    allocator.free_swa(value[:swa_from])
    params = InsertParams(key=RadixKey(array("q", tokens)), value=value)
    params.set_evicted_seqlen(SWA, swa_from)
    cache.insert(params)


def _match(cache, tokens):
    return cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", tokens))))


def test_a_branch_inside_an_earlier_prompt_reuses_its_full_kv_up_to_one_window_before_the_branch():
    allocator, cache = _cache()
    _cache_prompt(allocator, cache, EARLIER, swa_from=KEPT_TAIL)
    branch = 5 * PAGE  # shares 5 pages, inside the earlier prompt's pages without SWA
    match = _match(cache, EARLIER[:branch] + _pages(3, 100_000))
    assert match.device_prefix_len == branch - REPLAY, (
        f"the match backs off to {match.device_prefix_len} although FULL is cached up to {branch}"
    )
    assert match.swa_branch_replay
    assert match.swa_branching_seqlen == branch  # the request caches its window there


def test_an_exact_continuation_reuses_the_cached_window_without_replay():
    allocator, cache = _cache()
    _cache_prompt(allocator, cache, EARLIER, swa_from=KEPT_TAIL)
    match = _match(cache, EARLIER + _pages(2, 100_000))
    assert match.device_prefix_len == len(EARLIER)
    assert not match.swa_branch_replay
    assert match.swa_branching_seqlen is None


def test_a_branch_just_before_the_kept_tail_replays_from_the_page_before():
    allocator, cache = _cache()
    _cache_prompt(allocator, cache, EARLIER, swa_from=KEPT_TAIL)
    # The window below the branch point is gone; the kept tail starts right at it.
    match = _match(cache, EARLIER[:KEPT_TAIL] + _pages(3, 100_000))
    assert match.device_prefix_len == KEPT_TAIL - REPLAY
    assert match.swa_branch_replay


@pytest.mark.parametrize("window, replay", [(128, 256), (384, 512)])
def test_the_replay_starts_on_a_page_and_covers_a_whole_window(window, replay):
    allocator, cache = _cache(window)
    _cache_prompt(allocator, cache, EARLIER, swa_from=KEPT_TAIL)
    branch = 5 * PAGE
    match = _match(cache, EARLIER[:branch] + _pages(3, 100_000))
    start = match.device_prefix_len
    # A request cannot write into a page of the tree, and recomputes at least one window before the branch.
    assert start % PAGE == 0 and branch - start >= window
    assert start == branch - replay


def test_a_branch_within_one_replay_of_the_last_window_is_a_plain_hit():
    allocator, cache = _cache()
    _cache_prompt(allocator, cache, EARLIER, swa_from=KEPT_TAIL)
    match = _match(cache, EARLIER[:REPLAY] + _pages(3, 100_000))  # branch - REPLAY = 0: nothing to reuse
    assert match.device_prefix_len == 0
    assert not match.swa_branch_replay


def test_the_window_a_replay_caches_at_the_branch_point_serves_the_next_branch_there():
    allocator, cache = _cache()
    _cache_prompt(allocator, cache, EARLIER, swa_from=KEPT_TAIL)
    prompt = EARLIER[: 5 * PAGE] + _pages(3, 100_000)
    match = _match(cache, prompt)
    start, branch = match.device_prefix_len, match.swa_branching_seqlen
    # The request computed [start, branch) in its own slots; its insert at the branch point (the chunk insert
    # of SWAComponent.prepare_for_caching_req) caches that window.
    own = allocator.alloc(branch - start)
    params = InsertParams(
        key=RadixKey(array("q", prompt[:branch])),
        value=torch.cat([cache.path_device_indices(match.last_device_node), own]),
        prev_prefix_len=start,
        swa_branching_seqlen=branch,
    )
    params.set_evicted_seqlen(SWA, start)
    cache.insert(params)
    again = _match(cache, EARLIER[: 5 * PAGE] + _pages(3, 200_000))
    assert again.device_prefix_len == branch
    assert not again.swa_branch_replay


def _resolve(monkeypatch, **changes):
    """deepseek_v4_hook.resolve_swa_branch_replay on a DeepSeek-V4.1 prefill config (CUDA, paged SWA,
    flashmla_mega, no CP) with `changes`; the option's resolved value, or what an explicit setting left."""
    from types import SimpleNamespace

    from decoupled_engine.srt.arg_groups import deepseek_v4_hook as hook

    ratios = changes.pop("compress_ratios", [0, 0, 2, 2, 1, 1, 0])
    cfg = SimpleNamespace(
        enable_swa_branch_replay=None, enable_encoder_swa_bounded_replay=False, disable_radix_cache=False,
        dsv4_attn_backend="flashmla_mega", enable_prefill_cp=False, attn_cp_size=1,
        disaggregation_mode="symmetric",
    )
    for name, value in changes.items():
        setattr(cfg, name, value)
    resolved = {}
    monkeypatch.setattr(hook, "resolving_view", lambda server_args: cfg)
    monkeypatch.setattr(
        hook, "model_config_of",
        lambda server_args: SimpleNamespace(hf_config=None, hf_text_config=SimpleNamespace(compress_ratios=ratios)),
    )
    monkeypatch.setattr(hook, "get_platform", lambda: SimpleNamespace(is_cuda=changes.get("is_cuda", True)))
    monkeypatch.setattr(hook, "declare_resolution", lambda server_args, source, **fields: resolved.update(fields))
    hook.resolve_swa_branch_replay(object())
    return resolved.get("enable_swa_branch_replay", cfg.enable_swa_branch_replay)


@pytest.mark.parametrize(
    "changes, enabled",
    [
        ({}, True),
        ({"disaggregation_mode": "null"}, True),
        ({"disaggregation_mode": "decode"}, False),  # a PD decode server never prefills a matched prompt
        ({"dsv4_attn_backend": "trtllm"}, False),  # its sparse MLA reads a fixed SWA length per row
        ({"enable_encoder_swa_bounded_replay": True}, False),  # the tree does not own the window
        ({"enable_prefill_cp": True}, False),
        ({"is_cuda": False}, False),
        ({"compress_ratios": [0, 4, 128]}, False),  # c4/c128 keep a compressor state in SWA pages
        ({"enable_swa_branch_replay": False}, False),  # the operator's setting wins
    ],
)
def test_deepseek_v41_turns_swa_branch_replay_on_where_prefill_floors_the_window(monkeypatch, changes, enabled):
    assert _resolve(monkeypatch, **changes) is enabled


def test_an_explicit_swa_branch_replay_on_an_unsupported_config_is_refused(monkeypatch):
    with pytest.raises(ValueError, match="trtllm"):
        _resolve(monkeypatch, enable_swa_branch_replay=True, dsv4_attn_backend="trtllm")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the HiCache controller needs CUDA")
def test_a_branch_whose_full_kv_is_on_the_host_tier_loads_full_up_to_the_replay_start():
    """The branch's FULL KV is only on the host tier (L2): the replay is a host hit, and its load-back restores
    FULL only, since the matched path holds no SWA on any tier."""
    from unittest import mock

    from decoupled_engine.srt.mem_cache.unified_cache.tree_core_registry import _TREE_CORE_REGISTRY
    from decoupled_engine.test.kits.unified_radix_cache.config import CacheConfig
    from decoupled_engine.test.kits.unified_radix_cache.fixtures import build_fixture
    from decoupled_engine.test.kits.unified_radix_cache.mixins import UnifiedRadixCacheFixtures
    from decoupled_engine.test.kits.unified_radix_cache.unified_tree_core_inspector import (
        UnifiedTreeCoreInspector,
    )

    class Kit(UnifiedRadixCacheFixtures, unittest.TestCase):
        cfg = CacheConfig(
            page_size=PAGE, components=(FULL, SWA), sliding_window_size=WINDOW,
            kv_size=40 * PAGE, max_context_len=40 * PAGE,
        )

        def runTest(self):
            pass

    kit = Kit()
    try:
        kit_cache, allocator, req_to_token_pool = build_fixture(kit.cfg)
        params = dataclasses.replace(kit_cache.cache_init_params, tree_core_backend="python")
        params.swa_branch_replay = True
        # The kit's backup and load-back steps walk the tree through its inspection interface.
        with mock.patch.dict(_TREE_CORE_REGISTRY, {"python": UnifiedTreeCoreInspector}):
            cache = UnifiedRadixCache(params)
        cache.cache_init_params = params
        kit._init_hicache(cache)
        value = kit._alloc(allocator, len(EARLIER))
        _cache_prompt(allocator, cache, EARLIER, swa_from=KEPT_TAIL, value=value)
        kit._backup_tree(cache)
        cache.evict(EvictParams(num_tokens=len(EARLIER)))  # FULL stays on the host tier only

        branch = 5 * PAGE
        req = kit._make_req(req_to_token_pool)
        tokens = array("q", EARLIER[:branch] + _pages(3, 100_000))
        req.origin_input_ids = req.full_untruncated_fill_ids = tokens
        match = match_kv_cache(req, cache, tokens)
        assert (match.device_prefix_len, match.host_hit_length) == (0, branch - REPLAY), (
            f"device {match.device_prefix_len} + host {match.host_hit_length} although FULL is on the host "
            f"tier up to {branch}"
        )
        assert req.swa_branch_replay

        loaded, node = cache.init_load_back(
            InitLoadBackParams(
                best_match_node=req.best_match_node, host_hit_length=req.host_hit_length, req=req
            )
        )
        assert loaded == branch - REPLAY
        assert cache.ready_to_load_host_cache() != -1
        for ack in list(cache.cache_controller.ack_load_queue):
            ack.finish_event.synchronize()
        cache.loading_check()
        assert len(cache.path_device_indices(node)) == branch - REPLAY
        kit._release_ongoing_load_back_locks(cache)
    finally:
        kit.doCleanups()
