# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""A radix node's KV store events, built when the node is stored.

A node publishes one BlockStored per page, and the queue coalesces a node's pages into
one event for its full pages and one for a short last page. With the fast build
(SGLANG_KV_EVENTS_LAZY_FAST_BUILD, on in the symmetric presets) record_store builds
those coalesced events directly: the same events, byte for byte, without one event and
one token list per page. A finished 150K-token request on a decode worker stores ~600
pages, twice (the radix insert and the write-through's host copy).

Needs the engine (``decoupled_engine``); no GPU.
"""
import hashlib
from array import array
from types import SimpleNamespace

from decoupled_engine.srt.disaggregation.kv_events import StorageMedium
from decoupled_engine.srt.mem_cache import events as ev
from decoupled_engine.srt.mem_cache.radix_cache import RadixKey

PAGE = 4
ROOT = SimpleNamespace(parent=None, hash_value=[], event_hash_value=None)


def _recorder(monkeypatch, fast):
    for name in ("SGLANG_KV_EVENTS_LAZY_LOAD_BACK", "SGLANG_KV_EVENTS_LAZY_FAST_BUILD"):
        if fast:
            monkeypatch.setenv(name, "1")
        else:
            monkeypatch.delenv(name, raising=False)
    return ev.KVCacheEventRecorder(enabled=True, page_size=PAGE)


def _node(n, *, parent=ROOT, bigram=False, first=0):
    """A node of n tokens (n bigrams over n + 1 raw tokens) with one hash per page."""
    raw = array("q", range(first, first + n + (1 if bigram else 0)))
    pages = -(-n // PAGE)
    hashes = [hashlib.sha256(f"{first}/{i}".encode()).hexdigest() for i in range(pages)]
    return SimpleNamespace(
        key=RadixKey(raw, is_bigram=bigram), hash_value=hashes, parent=parent, event_hash_value=None
    )


def test_a_long_store_is_built_in_one_pass(monkeypatch):
    rec = _recorder(monkeypatch, fast=True)
    queued = []
    enqueue = rec.enqueue
    rec.enqueue = lambda event: (queued.append(event), enqueue(event))
    rec.record_store(_node(64 * PAGE + 3))
    assert len(queued) <= 2, f"record_store built {len(queued)} events for a 65-page node, one per page"
    events = rec.take()
    assert [len(e.block_hashes) for e in events] == [64, 1]
    assert [len(e.token_ids) for e in events] == [64 * PAGE, 3]


def test_one_pass_stores_publish_the_per_page_events(monkeypatch):
    fast, slow = _recorder(monkeypatch, fast=True), _recorder(monkeypatch, fast=False)
    assert fast.lazy_fast and not slow.lazy_fast
    parent = _node(4 * PAGE, first=1000)
    for rec in (fast, slow):
        for node, medium in (
            (_node(4 * PAGE), None),                       # full pages only
            (_node(4 * PAGE + 2, first=50), None),         # a short last page
            (_node(3, first=90), None),                    # one short page
            (_node(2 * PAGE + 1, bigram=True, first=200), None),
            (parent, None),
            (_node(2 * PAGE, parent=parent, first=300), None),  # coalesces into its parent's event
            (_node(4 * PAGE + 2, first=50), StorageMedium.CPU),  # a write-through's host copy
        ):
            rec.record_store(node, medium=medium, session_id="s")
    published, expected = fast.take(), slow.take()
    assert published == expected
    assert any(len(e.block_hashes) == 6 for e in expected)  # the child joined its parent's event
