"""FCFS chunk sharing's cap on an active chunk (SchedulePolicy.chunk_share_limit), CPU only.

With SGLANG_PREFILL_CHUNK_SHARE > 0 under FCFS, a long prompt's chunk leaves room in each pass for the waiting
prompts that fit whole beside it, taken in arrival order and skipping (not reordering) the ones that do not fit, and
keeps at least the share of the budget. The scheduler's admission scan skips the same prompts while the chunk runs on.
"""
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.managers.schedule_policy import (  # noqa: E402
    CHUNK_SHARE_SCAN,
    CacheAgnosticPolicy,
    CacheAwarePolicy,
    SchedulePolicy,
)

PAGE = 256
BUDGET = 8192  # one DP rank's chunk budget in the V4.1 presets


def policy(kind=CacheAgnosticPolicy.FCFS):
    p = object.__new__(SchedulePolicy)  # the cap reads only the policy kind
    p.policy = kind
    return p


def chunked(remaining, done=40960):
    return SimpleNamespace(full_untruncated_fill_ids=[0] * (done + remaining), prefix_len=done)


def waiting(*uncached):
    # 1,000 cached tokens each, in arrival order
    return [SimpleNamespace(origin_input_ids=[0] * (1000 + n), output_ids=[], num_matched_prefix_tokens=1000)
            for n in uncached]


@pytest.fixture
def share(monkeypatch):
    monkeypatch.setenv("SGLANG_PREFILL_CHUNK_SHARE", "0.5")


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("SGLANG_PREFILL_CHUNK_SHARE", raising=False)
    assert policy().chunk_share_limit(chunked(65536), waiting(512), BUDGET, PAGE) is None


def test_only_under_fcfs(share):
    spf = policy(CacheAwarePolicy.SHORTEST_PREFILL_FIRST)
    assert spf.chunk_share_limit(chunked(65536), waiting(512), BUDGET, PAGE) is None


def test_waiting_prompts_that_fit_join_in_arrival_order_skipping_the_rest(share):
    # 5,000 does not fit the reservable half (4,096) and is skipped, not a stop; 1,000 and 2,000 join:
    # 4 + 8 pages = 3,072 tokens, so the chunk keeps 5,120
    limit = policy().chunk_share_limit(chunked(65536), waiting(5000, 1000, 2000), BUDGET, PAGE)
    assert limit == BUDGET - 3072


def test_a_prompt_as_long_as_the_chunks_rest_is_not_reserved(share):
    assert policy().chunk_share_limit(chunked(2048), waiting(2048), BUDGET, PAGE) is None


def test_the_chunk_keeps_its_share(share):
    # forty one-page prompts: the reserve stops at the floor, 4,096 of 8,192
    assert policy().chunk_share_limit(chunked(65536), waiting(*[200] * 40), BUDGET, PAGE) == 4096


def test_the_scan_is_bounded(share):
    # only the first CHUNK_SHARE_SCAN waiting prompts are looked at
    queue = waiting(*([9000] * CHUNK_SHARE_SCAN + [300]))
    assert policy().chunk_share_limit(chunked(65536), queue, BUDGET, PAGE) is None


def test_no_cap_without_a_fitting_prompt(share):
    assert policy().chunk_share_limit(chunked(65536), [], BUDGET, PAGE) is None
    assert policy().chunk_share_limit(chunked(65536), waiting(6000, 7000), BUDGET, PAGE) is None
