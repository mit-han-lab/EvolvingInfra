"""FCFS chunk sharing's pass allowance (SGLANG_PREFILL_CHUNK_SHARE_ALLOWANCE), CPU only.

A chunked prompt lets other prompts' tokens join its passes up to the allowance (alpha x its uncached tokens), then
takes whole passes again, so it ends at most that fraction later than under plain FCFS whatever the arrivals.
The cap (SchedulePolicy.chunk_share_limit) reserves at most what is left; the requests admitted beside the chunk
spend it (spend_chunk_share); a new chunked request gets it (chunk_share_allowance).
"""
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.managers.schedule_policy import (  # noqa: E402
    CacheAgnosticPolicy,
    SchedulePolicy,
    chunk_share_allowance,
    spend_chunk_share,
)

PAGE = 256
BUDGET = 8192  # one DP rank's chunk budget in the V4.1 presets


def policy():
    p = object.__new__(SchedulePolicy)  # the cap reads only the policy kind
    p.policy = CacheAgnosticPolicy.FCFS
    return p


def chunked(remaining, left=None, done=40960):
    return SimpleNamespace(full_untruncated_fill_ids=[0] * (done + remaining), prefix_len=done,
                           chunk_share_left=left)


def waiting(*uncached):
    # 1,000 cached tokens each, in arrival order
    return [SimpleNamespace(origin_input_ids=[0] * (1000 + n), output_ids=[], num_matched_prefix_tokens=1000)
            for n in uncached]


@pytest.fixture
def share(monkeypatch):
    monkeypatch.setenv("SGLANG_PREFILL_CHUNK_SHARE", "0.5")


def test_without_an_allowance_the_cap_is_chunk_sharings(share):
    # as test_prefill_chunk_share: 1,000 and 2,000 join (3,072 in pages), 5,000 is skipped
    assert policy().chunk_share_limit(chunked(65536), waiting(5000, 1000, 2000), BUDGET, PAGE) == BUDGET - 3072


def test_the_room_stops_at_the_allowance_left(share):
    # 2,048 left: 1,000 joins (4 pages), 2,000 (8 pages) would pass the allowance and waits
    assert policy().chunk_share_limit(chunked(65536, left=2048), waiting(1000, 2000), BUDGET, PAGE) == BUDGET - 1024


def test_a_spent_allowance_gives_the_chunk_whole_passes(share):
    assert policy().chunk_share_limit(chunked(65536, left=100), waiting(200), BUDGET, PAGE) is None
    assert policy().chunk_share_limit(chunked(65536, left=-500), waiting(200), BUDGET, PAGE) is None


def test_the_allowance_is_alpha_times_the_uncached_prompt(share, monkeypatch):
    req = chunked(65536)
    monkeypatch.setenv("SGLANG_PREFILL_CHUNK_SHARE_ALLOWANCE", "0.25")
    assert chunk_share_allowance(req) == 0.25 * 65536
    monkeypatch.setenv("SGLANG_PREFILL_CHUNK_SHARE_ALLOWANCE", "0")
    assert chunk_share_allowance(req) is None, "0: no cap"
    monkeypatch.setenv("SGLANG_PREFILL_CHUNK_SHARE_ALLOWANCE", "0.25")
    monkeypatch.setenv("SGLANG_PREFILL_CHUNK_SHARE", "0")
    assert chunk_share_allowance(req) is None, "no sharing, nothing to cap"


def test_the_requests_beside_the_chunk_spend_its_allowance():
    owner = SimpleNamespace(chunk_share_left=4096.0, extend_len=4096)
    beside = [SimpleNamespace(extend_len=1000), SimpleNamespace(extend_len=1500)]
    spend_chunk_share(owner, [owner] + beside)
    assert owner.chunk_share_left == 4096 - 2500, "the chunk's own tokens do not count"
    spend_chunk_share(owner, [owner])
    assert owner.chunk_share_left == 1596


def test_no_allowance_no_spending():
    owner = SimpleNamespace(chunk_share_left=None, extend_len=4096)
    spend_chunk_share(owner, [owner, SimpleNamespace(extend_len=1000)])
    assert owner.chunk_share_left is None
    spend_chunk_share(None, [SimpleNamespace(extend_len=1000)])  # no chunk: nothing to spend


def test_the_bound(share, monkeypatch):
    # Every pass, prompts that fit join the chunk until the allowance is spent; then the chunk takes whole passes.
    # Over its life, the tokens that joined stay within alpha x its uncached tokens (plus at most one pass's room).
    monkeypatch.setenv("SGLANG_PREFILL_CHUNK_SHARE_ALLOWANCE", "0.25")
    uncached = 65536
    req = chunked(uncached)
    req.chunk_share_left = chunk_share_allowance(req)
    joined = 0
    done = 0
    while done < uncached:
        req.full_untruncated_fill_ids = [0] * (40960 + uncached)
        req.prefix_len = 40960 + done
        limit = policy().chunk_share_limit(req, waiting(*[1000] * 8), BUDGET, PAGE)
        chunk = min(limit if limit is not None else BUDGET, uncached - done)
        room = BUDGET - chunk
        beside = [SimpleNamespace(extend_len=1024)] * (room // 1024)
        req.extend_len = chunk
        spend_chunk_share(req, [req] + beside)
        joined += sum(r.extend_len for r in beside)
        done += chunk
    assert joined <= 0.25 * uncached + BUDGET // 2
    assert joined >= 0.25 * uncached - 1024
