# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""KV store events whose token ids are views of the radix key's token array.

A stored node's BlockStored carries its token ids: one int per token, or a (t_i, t_{i+1})
pair per token for the bigram keys of DeepSeek-V4-class models. A finished 150K-token
request stores its node twice. Building those as Python ints and tuples, and encoding them
one by one, held the GIL for tens of milliseconds per finish. With the fast build the
events carry ``TokenIds`` views, and the publisher's encoder writes them with numpy: the
same msgpack values, each id as a uint32.

Needs the engine (``decoupled_engine``); no GPU.
"""
import hashlib
import tracemalloc
from array import array
from types import SimpleNamespace

import msgspec

from decoupled_engine.srt.disaggregation import kv_events as kve
from decoupled_engine.srt.disaggregation.kv_events import (
    KV_EVENTS_WIRE_EI_ARRAY,
    EventBatch,
    StorageMedium,
    cap_event_batch,
    to_wire_batch,
)
from decoupled_engine.srt.mem_cache import events as ev
from decoupled_engine.srt.mem_cache.radix_cache import RadixKey

PAGE = 16
ROOT = SimpleNamespace(parent=None, hash_value=[], event_hash_value=None)


def _recorder(monkeypatch, fast):
    for name in ("SGLANG_KV_EVENTS_LAZY_LOAD_BACK", "SGLANG_KV_EVENTS_LAZY_FAST_BUILD"):
        if fast:
            monkeypatch.setenv(name, "1")
        else:
            monkeypatch.delenv(name, raising=False)
    return ev.KVCacheEventRecorder(enabled=True, page_size=PAGE)


def _node(n, *, parent=ROOT, bigram=False, first=0):
    raw = array("q", ((first + i) * 7919 % 129280 for i in range(n + (1 if bigram else 0))))
    pages = -(-n // PAGE)
    hashes = [hashlib.sha256(f"{first}/{i}".encode()).hexdigest() for i in range(pages)]
    return SimpleNamespace(
        key=RadixKey(raw, is_bigram=bigram), hash_value=hashes, parent=parent, event_hash_value=None
    )


def _decode(events, encoder):
    batch = to_wire_batch(EventBatch(ts=1.0, events=events, attn_dp_rank=0), KV_EVENTS_WIRE_EI_ARRAY)
    return msgspec.msgpack.decode(encoder.encode(batch))


def test_a_long_bigram_store_builds_no_python_object_per_token(monkeypatch):
    rec = _recorder(monkeypatch, fast=True)
    node = _node(20_000, bigram=True)
    tracemalloc.start()
    rec.record_store(node)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 256 * 1024, f"record_store allocated {peak / 2**20:.1f} MiB for a 20K-token bigram store"
    assert len(rec.take()[0].token_ids) == 20_000 - 20_000 % PAGE


def test_view_events_encode_to_the_per_page_values(monkeypatch):
    fast, slow = _recorder(monkeypatch, fast=True), _recorder(monkeypatch, fast=False)
    parent = _node(4 * PAGE, first=500)
    for rec in (fast, slow):
        for node, medium in (
            (_node(5 * PAGE + 3), None),
            (_node(3 * PAGE + 1, bigram=True, first=100), None),
            (parent, None),
            (_node(2 * PAGE, parent=parent, first=900), None),  # coalesces into its parent's event
            (_node(5 * PAGE + 3), StorageMedium.CPU),
        ):
            rec.record_store(node, medium=medium)
    fast_events, slow_events = fast.take(), slow.take()
    assert any(isinstance(e.token_ids, kve.TokenIds) for e in fast_events)
    assert fast_events == slow_events
    hook = msgspec.msgpack.Encoder(enc_hook=kve.kv_event_enc_hook)
    assert _decode(fast_events, hook) == _decode(slow_events, msgspec.msgpack.Encoder())


def test_capped_messages_of_a_view_event_carry_the_same_tokens(monkeypatch):
    rec = _recorder(monkeypatch, fast=True)
    node = _node(400 * PAGE, bigram=True)
    rec.record_store(node)
    events = rec.take()
    cap = 16 * 1024
    hook = msgspec.msgpack.Encoder(enc_hook=kve.kv_event_enc_hook)
    batch = to_wire_batch(EventBatch(ts=1.0, events=events, attn_dp_rank=0), KV_EVENTS_WIRE_EI_ARRAY)
    messages, n_split = cap_event_batch(batch, cap, 0, hook.encode)
    assert n_split == 1 and all(len(m) <= cap for m in messages)
    tokens = [tuple(t) for m in messages for e in msgspec.msgpack.decode(m)[1] for t in e[3]]
    assert tokens == list(events[0].token_ids)


def test_token_ids_behave_as_their_list():
    raw = array("q", range(10, 30))
    view = kve.TokenIds.of_array(raw, 2, 5, False)
    assert list(view) == [12, 13, 14, 15, 16] and view[1] == 13 and view[-1] == 16
    view.extend([7, 8])
    view.extend(kve.TokenIds.of_array(raw, 0, 2, True))
    expected = [12, 13, 14, 15, 16, 7, 8, (10, 11), (11, 12)]
    assert view == expected and len(view) == 9 and view[3:8] == expected[3:8]
    assert msgspec.msgpack.decode(msgspec.msgpack.encode(view, enc_hook=kve.kv_event_enc_hook)) == [
        list(t) if isinstance(t, tuple) else t for t in expected
    ]
