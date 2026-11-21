# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Batched KV-event publication within the message caps (SGLANG_KV_EVENTS_BATCH_PUBLISH).

The ZMQ publisher thread cuts a batch above SGLANG_KV_EVENTS_BATCH_MAX_BYTES into messages,
splitting an event that alone is too large at block boundaries. A finished long request's
store is such an event (a 150K-token bigram page chain encodes to ~1.3 MiB). The cut is
made by encoded-size bounds and each message is encoded once, so the thread (which holds
the GIL while it encodes) does about one encode of the bytes it sends.

Needs the engine (``decoupled_engine``); no GPU.
"""
import msgspec

from decoupled_engine.srt.disaggregation.kv_events import (
    KV_EVENTS_WIRE_EI_ARRAY,
    BlockRemoved,
    BlockStored,
    EventBatch,
    cap_event_batch,
    to_wire_batch,
)

BLOCK = 4
CAP = 16 * 1024


def _stored(n_blocks, *, bigram=False, first=0, parent=None):
    n = n_blocks * BLOCK
    tokens = [(first + i) * 997 % 129280 for i in range(n + 1)]
    token_ids = [(tokens[i], tokens[i + 1]) for i in range(n)] if bigram else tokens[:n]
    return BlockStored(
        block_hashes=[(first + i) * 6364136223846793005 % 2**63 for i in range(n_blocks)],
        parent_block_hash=parent,
        token_ids=token_ids,
        block_size=BLOCK,
        lora_id=None,
        medium="GPU",
    )


def _wire(*events):
    return to_wire_batch(EventBatch(ts=1.0, events=list(events), attn_dp_rank=3), KV_EVENTS_WIRE_EI_ARRAY)


class _CountingEncoder:
    def __init__(self):
        self.encoder = msgspec.msgpack.Encoder()
        self.bytes = 0

    def encode(self, obj):
        payload = self.encoder.encode(obj)
        self.bytes += len(payload)
        return payload


def _decoded_events(messages):
    out = []
    for payload in messages:
        ts, events, rank = msgspec.msgpack.decode(payload)
        assert (ts, rank) == (1.0, 3)
        out.extend(events)
    return out


def test_a_long_store_is_encoded_about_once():
    counter = _CountingEncoder()
    messages, n_split = cap_event_batch(_wire(_stored(3000, bigram=True)), CAP, 0, counter.encode)
    sent = sum(len(m) for m in messages)
    assert n_split == 1 and len(messages) > 1
    assert counter.bytes <= 1.2 * sent, (
        f"the capped path encoded {counter.bytes / sent:.1f}x the bytes it sent"
    )


def test_capped_messages_carry_the_blocks_in_order():
    for bigram in (False, True):
        first = _stored(2000, bigram=bigram, parent=12345)
        removed = BlockRemoved(block_hashes=list(range(5000)), medium="GPU")
        messages, _ = cap_event_batch(_wire(first, removed), CAP, 0, msgspec.msgpack.Encoder().encode)
        assert all(len(m) <= CAP for m in messages)
        events = _decoded_events(messages)
        stored = [e for e in events if e[0] == "BlockStored"]
        assert [h for e in stored for h in e[1]] == first.block_hashes
        assert [tuple(t) if bigram else t for e in stored for t in e[3]] == first.token_ids
        parents = [e[2] for e in stored]
        assert parents == [12345] + [e[1][-1] for e in stored[:-1]]
        assert [h for e in events if e[0] == "BlockRemoved" for h in e[1]] == removed.block_hashes


def test_a_batch_that_fits_is_one_message_as_before():
    encoder = msgspec.msgpack.Encoder()
    batch = _wire(_stored(10), _stored(10, first=99))
    assert cap_event_batch(batch, CAP, 0, encoder.encode) == ([encoder.encode(batch)], 0)


def test_token_ids_beyond_the_bound_still_stay_within_the_cap():
    event = _stored(600)
    event.token_ids = [2**40 + t for t in event.token_ids]  # 9 msgpack bytes each, above the 5-byte bound
    messages, _ = cap_event_batch(_wire(event), CAP, 0, msgspec.msgpack.Encoder().encode)
    assert all(len(m) <= CAP for m in messages)
    assert [t for e in _decoded_events(messages) for t in e[3]] == event.token_ids
