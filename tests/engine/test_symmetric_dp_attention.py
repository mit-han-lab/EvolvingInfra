# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Symmetric P/D on workers with DP attention: where the DP controller puts each leg
(symmetric/dp_placement.py) and how a decode leg finds the prefill leg's DP rank
(pull/protocol.py, pull/importer.py). Needs the engine (decoupled_engine) and zmq."""
from types import SimpleNamespace
from unittest import mock

import pytest

pytest.importorskip("torch")
pytest.importorskip("zmq")
pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.disaggregation.pull import protocol as wire  # noqa: E402
from decoupled_engine.srt.disaggregation.pull.api import ChunkReady, ImportMark, PoolPages  # noqa: E402
from decoupled_engine.srt.disaggregation.pull.importer import ReaderPlane  # noqa: E402
from decoupled_engine.srt.disaggregation.symmetric.dp_placement import (  # noqa: E402
    SymmetricDpPlacement,
)
from decoupled_engine.srt.disaggregation.symmetric.planes import (  # noqa: E402
    dp_pairing,
    first_host_peers,
    import_dp_rank,
)

PAGE = 4


def snapshot(rank, queued, stamp, waiting=0):
    return SimpleNamespace(dp_rank=rank, num_waiting_uncached_tokens=queued, num_waiting_reqs=waiting,
                           num_running_reqs=0, timestamp=stamp)


def decode_snapshot(rank, stamp, running, context, importing=0, import_tokens=0):
    sym = SimpleNamespace(import_deferred_reqs=0, import_deferred_tokens=0, import_bound_reqs=importing,
                          import_bound_tokens=import_tokens, import_active_reqs=0, import_active_tokens=0)
    return SimpleNamespace(dp_rank=rank, timestamp=stamp, num_running_reqs=running, num_waiting_reqs=0,
                           num_waiting_uncached_tokens=0, num_context_tokens=context, symmetric=sym)


def test_dp_pairing_needs_attention_tp_one_and_several_dp_ranks():
    assert dp_pairing(SimpleNamespace(attn_dp_size=4, attn_tp_size=1, attn_cp_size=1))
    assert not dp_pairing(SimpleNamespace(attn_dp_size=1, attn_tp_size=4, attn_cp_size=1))
    assert not dp_pairing(SimpleNamespace(attn_dp_size=2, attn_tp_size=2, attn_cp_size=1))


def test_a_decode_leg_goes_to_the_rank_that_keeps_the_load_even():
    placement = SymmetricDpPlacement(dp_size=4, page_size=PAGE)
    # Rank 1 has the fewest sequences but long ones; rank 2 has more, shorter ones. Rank 3 is importing two legs.
    placement.update_loads([decode_snapshot(0, 1.0, 10, 1_000_000), decode_snapshot(1, 1.0, 6, 1_400_000),
                            decode_snapshot(2, 1.0, 9, 500_000), decode_snapshot(3, 1.0, 5, 600_000, 2, 300_000)],
                           now=1.0)
    assert placement._seqs == [10, 6, 9, 7] and placement._ctx == [1_000_000, 1_400_000, 500_000, 900_000]
    # A short leg goes to the rank with the fewest sequences, a long one to the rank with the least context.
    assert placement.place([1] * 1_000, None, {"transfer_id": 1}) == 1
    assert placement.place([1] * 200_000, None, {"transfer_id": 2}) == 2
    assert placement._seqs == [10, 7, 10, 7] and placement._ctx[2] == 700_000


def test_decode_legs_placed_after_a_snapshot_count_until_the_next_one():
    placement = SymmetricDpPlacement(dp_size=2, page_size=PAGE)
    placement.update_loads([decode_snapshot(r, 1.0, 4, 400_000) for r in range(2)], now=1.0)
    assert placement.decode_rank(100_000, now=10.0) == 0
    # A snapshot taken just after the leg left may not show it yet; one taken later does.
    placement.update_loads([decode_snapshot(0, 10.01, 4, 400_000)], now=10.02)
    assert (placement._seqs[0], placement._ctx[0]) == (5, 500_000)
    placement.update_loads([decode_snapshot(0, 10.2, 5, 500_000)], now=10.2)
    assert (placement._seqs[0], placement._ctx[0]) == (5, 500_000)
    assert placement.decode_rank(100_000, now=10.3) == 1


def _replay_decode(choose, dp_size, placement=None, steps=6000, seed=7):
    """A decode worker under a steady load: each step one leg arrives (context 20k-260k tokens) and, once 30 legs
    per rank are running, a random running leg finishes; every 15 steps each rank reports a snapshot to
    ``placement``. Returns the mean over steps, after warm-up, of the busiest rank's sequences over the mean."""
    import random

    rng = random.Random(seed)
    ranks = [[] for _ in range(dp_size)]
    ratios = []
    for step in range(steps):
        now = 100.0 + step * 0.1
        if placement is not None and step % 15 == 0:
            placement.update_loads([decode_snapshot(r, now, len(legs), sum(legs)) for r, legs in enumerate(ranks)],
                                   now=now)
        tokens = rng.randrange(20_000, 260_000)
        ranks[choose(tokens, now, step)].append(tokens)
        total = sum(map(len, ranks))
        if total > 30 * dp_size:  # every running leg is as likely to finish
            pick = rng.randrange(total)
            for legs in ranks:
                if pick < len(legs):
                    legs.pop(pick)
                    break
                pick -= len(legs)
        if step > steps // 3:
            sizes = [len(legs) for legs in ranks]
            ratios.append(max(sizes) * dp_size / sum(sizes))
    return sum(ratios) / len(ratios)


def test_the_balance_keeps_the_busiest_decode_rank_near_the_mean():
    placement = SymmetricDpPlacement(dp_size=24, page_size=PAGE)
    balanced = _replay_decode(lambda tokens, now, step: placement.decode_rank(tokens, now=now), 24, placement)
    hashed = _replay_decode(lambda tokens, now, step: import_dp_rank(step, 24), 24)
    # The transfer-id hash leaves the busiest of 24 ranks well above the mean; the balance keeps it close.
    assert hashed > 1.3 and balanced < 1.15, (hashed, balanced)


def test_the_next_turn_returns_to_the_rank_that_holds_the_conversation():
    placement = SymmetricDpPlacement(dp_size=4, page_size=PAGE)
    turn1 = list(range(100, 140))
    first = placement.place(turn1, {"transfer_id": 1}, None)
    # Another conversation loads the other ranks, the holder becomes the busiest.
    placement.update_loads([snapshot(r, 10 if r == first else 0, 1.0) for r in range(4)])
    turn2 = turn1 + list(range(500, 508))
    assert placement.place(turn2, {"transfer_id": 2}, None) == first


def test_a_prefix_every_rank_holds_prefers_the_least_loaded_rank():
    placement = SymmetricDpPlacement(dp_size=4, page_size=PAGE)
    system = list(range(40))
    # Conversations longer than twice the shared prefix go by load, which leaves the prefix on every rank.
    for t, rank in enumerate(range(4)):
        placement.update_loads([snapshot(r, 0 if r == rank else 1000, t + 1.0) for r in range(4)])
        assert placement.place(system + [9000 + t] * 48, {"transfer_id": t}, None) == rank
    placement.update_loads([snapshot(r, 0 if r == 2 else 50, 9.0) for r in range(4)])
    assert placement.place(system + [7] * 8, {"transfer_id": 9}, None) == 2


def test_a_turn_stays_on_its_rank_when_that_rank_has_the_longest_queue():
    # The queues of a saturated 6P6D prefill worker at c=1024 (job 504647, 08:05): waiting requests and queued
    # uncached tokens per DP rank. The holder's queue is 1.36M tokens longer than the shortest one.
    placement = SymmetricDpPlacement(dp_size=4, page_size=PAGE)
    prompt = list(range(4096))
    holder = placement.place(prompt, {"transfer_id": 1}, None)
    loads = {holder: (42, 6_349_056)}
    others = [r for r in range(4) if r != holder]
    loads.update(zip(others, [(43, 4_989_056), (43, 5_469_888), (25, 5_767_296)]))
    placement.update_loads([snapshot(r, loads[r][1], 2.0, waiting=loads[r][0]) for r in range(4)])
    assert placement.place(prompt + list(range(9000, 9064)), {"transfer_id": 2}, None) == holder


def test_a_turn_stays_on_its_rank_while_every_rank_is_busy_even_with_far_more_requests_there():
    # A replay's cold start at c=2048: every rank holds millions of queued tokens, and the holder 70 more requests
    # than each other rank.
    placement = SymmetricDpPlacement(dp_size=4, page_size=PAGE)
    prompt = list(range(4096))
    holder = placement.place(prompt, {"transfer_id": 1}, None)
    placement.update_loads([snapshot(r, 6_349_056 if r == holder else 4_989_056, 2.0, waiting=80 if r == holder else 10)
                            for r in range(4)])
    assert placement.place(prompt + list(range(9000, 9064)), {"transfer_id": 2}, None) == holder


def test_a_turn_stays_on_its_rank_when_another_rank_is_idle():
    # The holder has more queued tokens than the whole prompt and 80 requests; another rank has nothing. There the
    # turn would compute its prompt again: in the 6P6D replay at c=2048, turns moved like this cached 37.5% of their
    # prompts, against 97% on their own rank.
    placement = SymmetricDpPlacement(dp_size=4, page_size=PAGE)
    prompt = list(range(64))
    holder = placement.place(prompt, {"transfer_id": 1}, None)
    idle = (holder + 1) % 4
    placement.update_loads([snapshot(r, 0 if r == idle else 10_000, 2.0, waiting=0 if r == idle else 80)
                            for r in range(4)])
    assert placement.place(prompt + [1, 2, 3, 4], {"transfer_id": 2}, None) == holder


def test_a_routed_p_leg_goes_to_its_rank_and_the_rank_then_holds_the_prompt():
    # The router priced the ranks one by one and sent the P leg to a rank that does not hold
    # the prompt (it fetches the prefix from the holder). The controller obeys and records
    # the leg as its own choice, so a later turn the router leaves to it follows the prompt.
    placement = SymmetricDpPlacement(dp_size=4, page_size=PAGE)
    prompt = list(range(64))
    holder = placement.place(prompt, {"transfer_id": 1}, None)
    routed = (holder + 1) % 4
    turn2 = prompt + list(range(500, 508))
    assert placement.place(turn2, {"transfer_id": 2}, None, rank=routed) == routed
    assert placement.held_pages(placement._page_hashes(turn2))[routed] == len(turn2) // PAGE
    assert placement._reqs[routed] == 1 and placement._given[routed] == len(turn2)
    # A later turn that the router leaves to the controller follows the prompt to the routed
    # rank, which now holds its longest prefix.
    placement.update_loads([snapshot(r, 50 if r == holder else 0, 2.0) for r in range(4)])
    assert placement.place(turn2 + [9, 9, 9, 9], {"transfer_id": 3}, None) == routed
    with pytest.raises(ValueError):
        placement.place(prompt, {"transfer_id": 4}, None, rank=4)


def test_a_routed_decode_leg_counts_on_its_rank():
    placement = SymmetricDpPlacement(dp_size=2, page_size=PAGE)
    placement.update_loads([decode_snapshot(r, 1.0, 4, 400_000) for r in range(2)], now=1.0)
    assert placement.place([1] * 100_000, None, {"transfer_id": 1}, rank=1) == 1
    assert (placement._seqs, placement._ctx) == ([4, 5], [400_000, 500_000])


def test_stale_snapshots_keep_the_queue_estimate():
    placement = SymmetricDpPlacement(dp_size=2, page_size=PAGE)
    placement.update_loads([snapshot(0, 0, 1.0), snapshot(1, 0, 1.0)])
    a = placement.place(list(range(8)), {"transfer_id": 1}, None)
    placement.update_loads([snapshot(0, 0, 1.0), snapshot(1, 0, 1.0)])  # same timestamps
    b = placement.place(list(range(100, 108)), {"transfer_id": 2}, None)
    assert a != b  # the first request's 8 tokens still count on its rank


def test_new_conversations_spread_over_the_ranks_while_every_rank_reads_idle():
    # Below saturation a fresh snapshot often shows every rank idle when a new conversation arrives. Its later turns
    # follow it, so these placements set each rank's share of the worker's prompts.
    placement = SymmetricDpPlacement(dp_size=4, page_size=PAGE)
    ranks = []
    for t in range(8):
        placement.update_loads([snapshot(r, 0, t + 1.0) for r in range(4)])
        ranks.append(placement.place(list(range(1000 * t, 1000 * t + 64)), {"transfer_id": t}, None))
    assert sorted(ranks) == [0, 0, 1, 1, 2, 2, 3, 3]


def test_registrations_match_on_the_kv_shard():
    def reg(tp_rank, kv_shard, attn_tp_size=1):
        region = wire.ItemRegion(ptrs=[0], item_lens=[64])
        return wire.Registration(session_id="s", tp_rank=tp_rank, attn_tp_size=attn_tp_size,
                                 page_size=PAGE, pools={}, aux=region, kv_shard=kv_shard)

    # DP attention: different DP ranks, the same (whole) KV.
    assert wire.check_compatible(local=reg(1, 0), remote=reg(3, 0)) is None
    # Plain TP: rank i only with rank i; a peer without kv_shard compares tp_rank.
    assert wire.check_compatible(local=reg(1, 1, 4), remote=reg(3, 3, 4)) is not None
    assert wire.check_compatible(local=reg(2, None, 4), remote=reg(2, 2, 4)) is None
    assert wire.check_compatible(local=reg(2, None, 4), remote=reg(1, 1, 4)) is not None
    blob = reg(3, 0).to_wire()
    assert wire.Registration.from_wire(blob).kv_shard == 0
    del blob["kv_shard"]
    assert wire.Registration.from_wire(blob).kv_shard is None


def test_a_publication_names_its_owner_rank():
    chunk = ChunkReady(transfer_id=7, chunk_seq=0, token_start=0, token_end=4,
                       pools=[PoolPages(pool="full", page_indices=[1], generations=[0])])
    msg = wire.decode(wire.encode(wire.make_chunk_ready(chunk=chunk, attempt_id=1,
                                                        owner_addr="tcp://p:9004")))
    assert msg.owner_addr == "tcp://p:9004" and msg.chunk().token_end == 4
    assert wire.rank_channel("tcp://p:9000", 2) == "tcp://p:9004"


@pytest.fixture
def reader():
    region = wire.ItemRegion(ptrs=[0], item_lens=[64])
    registration = wire.Registration(session_id="s", tp_rank=1, attn_tp_size=1, page_size=PAGE,
                                     pools={}, aux=region, kv_shard=0)
    plane = ReaderPlane(registration=registration, read_engine=mock.Mock(),
                        bind_addr="inproc://test-dp-reader", owner_ranks=4, waiting_timeout_s=30)
    yield plane
    plane.close()


def test_the_reader_moves_an_import_to_the_owner_rank_of_its_first_publication(reader):
    sent = []
    reader._send = lambda addr, msg: sent.append((addr, msg.type))
    mark = ImportMark(transfer_id=7, owner_worker="p", owner_addr="tcp://p:9000", local_aux_index=0)
    reader.begin_import(mark, "r7", lambda chunk: {})
    imp = reader._imports[7]
    # Before any publication an ABORT reaches every rank of the prefill worker.
    with reader._mutex:
        assert reader._owner_addrs(imp) == [f"tcp://p:{9000 + 2 * r}" for r in range(4)]
    chunk = ChunkReady(transfer_id=7, chunk_seq=0, token_start=0, token_end=4,
                       pools=[PoolPages(pool="full", page_indices=[1], generations=[0])])
    msg = wire.make_chunk_ready(chunk=chunk, attempt_id=1, owner_addr="tcp://p:9004")
    admitted, owner_reg = reader._admit(msg)
    assert admitted is imp and owner_reg is None  # REGISTER from that rank still pending
    assert imp.mark.owner_addr == "tcp://p:9004" and imp.owner_known
    assert "tcp://p:9004" in reader._owners
    with reader._mutex:
        assert reader._owner_addrs(imp) == ["tcp://p:9004"]
    reader.abort_pending(ImportMark(transfer_id=8, owner_worker="p", owner_addr="tcp://p:9000",
                                    local_aux_index=1), "client gone")
    assert [a for a, t in sent if t == wire.MSG_ABORT] == [f"tcp://p:{9000 + 2 * r}" for r in range(4)]


def registration(tp_rank, dp_size=None):
    region = wire.ItemRegion(ptrs=[0], item_lens=[64])
    return wire.Registration(session_id="s", tp_rank=tp_rank, attn_tp_size=1, page_size=PAGE,
                             pools={}, aux=region, kv_shard=0, dp_size=dp_size)


# A decode worker over six 4-GPU hosts (DP24) that reads from prefill workers of one host (DP4).
WIDE = [f"tcp://d{r // 4}:{9001 + 2 * r}" for r in range(24)]


def test_registrations_name_their_worker_dp_size():
    blob = registration(0, dp_size=4).to_wire()
    assert wire.Registration.from_wire(blob).dp_size == 4
    del blob["dp_size"]
    assert wire.Registration.from_wire(blob).dp_size is None
    # Workers of different DP sizes pair: the DP size is not a layout property.
    assert wire.check_compatible(local=registration(5, 24), remote=registration(2, 4)) is None


def test_a_rank_claims_its_imports_at_the_other_ranks_of_its_first_host():
    # The owner (DP4) sends to the rank its own DP size names, which is on the reader worker's first host.
    assert all(WIDE[import_dp_rank(t, 4)].startswith("tcp://d0:") for t in range(200))
    assert first_host_peers(WIDE, 4, 13) == WIDE[:4]
    assert first_host_peers(WIDE, 4, 1) == [WIDE[0], WIDE[2], WIDE[3]]
    assert first_host_peers(WIDE[:4], 4, 2) == [WIDE[0], WIDE[1], WIDE[3]]
    claim = wire.decode(wire.encode(wire.make_claim(transfer_id=9, reader_addr=WIDE[13])))
    assert (claim.type, claim.transfer_id, claim.reader_addr) == (wire.MSG_CLAIM, 9, WIDE[13])
    with pytest.raises(wire.ProtocolError):
        wire.decode(wire.encode(wire.Message(type=wire.MSG_CLAIM, transfer_id=9, attempt_id=0)))


def wide_plane(rank):
    """DP rank `rank` of the six-host decode worker."""
    return ReaderPlane(registration=registration(rank), read_engine=mock.Mock(),
                       bind_addr=f"inproc://test-wide-reader-{rank}", advertised_addr=WIDE[rank], owner_ranks=24,
                       waiting_timeout_s=30, claim_channels=first_host_peers(WIDE, 4, rank))


@pytest.fixture
def wide_reader():
    plane = wide_plane(1)
    yield plane
    plane.close()


def chunk_ready(tid, seq=0):
    chunk = ChunkReady(transfer_id=tid, chunk_seq=seq, token_start=4 * seq, token_end=4 * seq + 4,
                       pools=[PoolPages(pool="full", page_indices=[1], generations=[0])])
    return wire.encode(wire.make_chunk_ready(chunk=chunk, attempt_id=1, owner_addr="tcp://p:9002"))


def test_the_rank_that_begins_an_import_claims_it_on_the_first_host():
    holder = wide_plane(13)
    try:
        sent = []
        holder._send = lambda addr, msg: sent.append((addr, msg))
        mark = ImportMark(transfer_id=7, owner_worker="p", owner_addr="tcp://p:9000", local_aux_index=0)
        holder.begin_import(mark, "r7", lambda chunk: {})
        claims = [(addr, msg.transfer_id, msg.reader_addr) for addr, msg in sent if msg.type == wire.MSG_CLAIM]
        assert claims == [(WIDE[r], 7, WIDE[13]) for r in range(4)]
    finally:
        holder.close()


def test_a_rank_passes_on_the_publications_of_an_import_another_rank_claims(wide_reader):
    forwarded = []
    wide_reader._forward = lambda addr, raw: forwarded.append((addr, wire.decode(raw)))
    # The owner's first chunk of transfer 5 reaches rank 1 before rank 13's claim: parked here.
    wide_reader._handle_raw(chunk_ready(5, 0))
    assert forwarded == [] and 5 in wide_reader._early
    # The claim passes it on to the holder, and the next publication goes straight there.
    wide_reader._handle_raw(wire.encode(wire.make_claim(transfer_id=5, reader_addr=WIDE[13])))
    wide_reader._handle_raw(chunk_ready(5, 1))
    assert [(addr, msg.transfer_id, msg.chunk().chunk_seq) for addr, msg in forwarded] == [
        (WIDE[13], 5, 0), (WIDE[13], 5, 1)]
    assert 5 not in wide_reader._early and WIDE[13].startswith("tcp://d3:")
    # A publication for an import no rank claimed stays here (this rank's own import, parked until begin_import).
    wide_reader._handle_raw(chunk_ready(6))
    assert len(forwarded) == 2 and 6 in wide_reader._early
    # A claim is forgotten after the import's waiting timeout.
    wide_reader._expire_claims(wide_reader._claims[5][1] + 31)
    assert 5 not in wide_reader._claims


def test_an_early_abort_reaches_the_ranks_the_owner_registration_names(wide_reader):
    wide_reader._send = lambda addr, msg: None
    tid = 11
    mark = ImportMark(transfer_id=tid, owner_worker="p", owner_addr="tcp://p:9000", local_aux_index=0)
    wide_reader.begin_import(mark, "r", lambda chunk: {})
    imp = wide_reader._imports[tid]
    with wide_reader._mutex:
        assert len(wide_reader._owner_addrs(imp)) == 24, "this worker's DP size until the owner registers"
    reg = wire.make_register(reg=registration(0, dp_size=4), owner_addr="tcp://p:9000")
    wide_reader._handle_raw(wire.encode(reg))
    with wide_reader._mutex:
        assert wide_reader._owner_addrs(imp) == [f"tcp://p:{9000 + 2 * r}" for r in range(4)]
