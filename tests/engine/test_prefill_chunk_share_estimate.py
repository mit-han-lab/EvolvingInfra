"""FCFS chunk sharing's estimate of a waiting request (SchedulePolicy._match_for_chunk_share), CPU only.

Under FCFS on a cache without fast matching (the unified cache), nothing matches a waiting request before the admission
scan reaches it, and while a chunk takes whole passes the scan reaches none. The cap therefore matches each waiting
request of its scan window once, so a short uncached suffix on a long cached prefix gets room beside the chunk instead
of counting at its full prompt length.
"""
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.managers.schedule_policy import (  # noqa: E402
    CHUNK_SHARE_SCAN,
    CacheAgnosticPolicy,
    SchedulePolicy,
)

PAGE = 256
BUDGET = 8192  # one DP rank's chunk budget in the V4.1 presets


class FakeCache:
    """The cached prefix a match finds per request; counts the matches."""

    def __init__(self, cached, prefetching=()):
        self.cached = cached
        self.prefetching = set(prefetching)
        self.matches = 0

    def has_ongoing_prefetch(self, handle):
        return handle in self.prefetching


class Waiting:
    """A waiting request, not matched yet unless `matched` is given."""

    def __init__(self, rid, prompt, matched=0):
        self.rid = rid
        self.cache_request_handle = rid
        self.origin_input_ids = [0] * prompt
        self.output_ids = []
        self.num_matched_prefix_tokens = matched
        self.chunk_share_matched = False

    def init_next_round_input(self, tree_cache, cow_mamba=None):
        assert cow_mamba is False, "a probe match: no mamba copy-on-write"
        tree_cache.matches += 1
        self.num_matched_prefix_tokens = tree_cache.cached.get(self.rid, 0)


def policy(cache):
    p = object.__new__(SchedulePolicy)  # the cap reads the policy kind and the tree cache
    p.policy = CacheAgnosticPolicy.FCFS
    p.tree_cache = cache
    return p


def chunked(remaining, done=40960):
    return SimpleNamespace(full_untruncated_fill_ids=[0] * (done + remaining), prefix_len=done, chunk_share_left=None)


@pytest.fixture
def share(monkeypatch):
    monkeypatch.setenv("SGLANG_PREFILL_CHUNK_SHARE", "0.5")


def test_a_short_suffix_on_a_long_cached_prefix_gets_room(share):
    # 1,000 uncached tokens on 60,000 cached ones: matched, it takes 4 pages beside the chunk
    cache = FakeCache({"a": 60000})
    queue = [Waiting("a", 61000)]
    assert policy(cache).chunk_share_limit(chunked(65536), queue, BUDGET, PAGE) == BUDGET - 1024
    assert queue[0].num_matched_prefix_tokens == 60000


def test_unmatched_it_counts_at_its_full_length(share):
    # the same request without a match (no cache to match against): 61,000 tokens, no room is kept
    assert policy(None).chunk_share_limit(chunked(65536), [Waiting("a", 61000)], BUDGET, PAGE) is None


def test_each_request_is_matched_once(share):
    cache = FakeCache({"a": 60000, "b": 0})
    queue = [Waiting("a", 61000), Waiting("b", 9000)]
    p = policy(cache)
    for _ in range(5):
        p.chunk_share_limit(chunked(65536), queue, BUDGET, PAGE)
    assert cache.matches == 2, "one match per request, not one per pass"


def test_only_the_scan_window_is_matched(share):
    cache = FakeCache({})
    queue = [Waiting(str(i), 9000) for i in range(CHUNK_SHARE_SCAN + 8)]
    assert policy(cache).chunk_share_limit(chunked(65536), queue, BUDGET, PAGE) is None
    assert cache.matches == CHUNK_SHARE_SCAN


def test_a_matched_or_prefetching_request_keeps_its_estimate(share):
    cache = FakeCache({"a": 60000, "b": 60000}, prefetching={"b"})
    matched = Waiting("a", 61000, matched=59000)  # e.g. by its arrival prefetch
    prefetching = Waiting("b", 61000)
    policy(cache).chunk_share_limit(chunked(65536), [matched, prefetching], BUDGET, PAGE)
    assert cache.matches == 0
    assert matched.num_matched_prefix_tokens == 59000
    assert prefetching.num_matched_prefix_tokens == 0


def test_no_sharing_or_a_spent_allowance_matches_no_one(share, monkeypatch):
    cache = FakeCache({"a": 60000})
    req = chunked(65536)
    req.chunk_share_left = 100
    assert policy(cache).chunk_share_limit(req, [Waiting("a", 61000)], BUDGET, PAGE) is None
    monkeypatch.setenv("SGLANG_PREFILL_CHUNK_SHARE", "0")
    assert policy(cache).chunk_share_limit(chunked(65536), [Waiting("a", 61000)], BUDGET, PAGE) is None
    assert cache.matches == 0
