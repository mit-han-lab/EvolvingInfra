# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Recovery of a stalled or failed PD KV transfer (Mooncake), without CUDA
import dependencies.

Load environ.py and the disaggregation connectors (base, common, mooncake) from
their source files with the rest of the engine stubbed, and compile the decode
metadata gate from disaggregation/utils.py. Managers are built without
__init__, which registers RDMA memory and starts threads: each rig sets the
state the code under test reads. A fake Mooncake engine and a fake clock stand
in for the transfer engine and for time.
"""
import ast
from collections import defaultdict
import dataclasses
import enum
import importlib.util
import logging
from pathlib import Path
import random
import sys
import threading
import types
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
for _module in ("msgspec", "zmq", "requests", "aiohttp"):
    pytest.importorskip(_module)

SRT = Path(__file__).resolve().parents[2] / "evolving_infra/engine/decoupled_engine/srt"
PKG = "decoupled_engine.srt"
STALL_S = 300.0
ROOM = 4242
SESSION = "10.0.0.2:17001"  # the decode rank's Mooncake session
DECODE = ("10.0.0.2", 18001)  # the decode rank's status endpoint
PREFILL = "10.0.0.1:8998"
PREFILL_RANK = {"rank_ip": "10.0.0.1", "rank_port": 17500, "is_dummy": False}
PAGES = np.arange(2, dtype=np.int32)


# ----------------------------------------------------------------------
# Loading the connectors
# ----------------------------------------------------------------------


class _Trace:
    """TraceNullContext / TraceReqContext stand-in: every call is a no-op."""

    tracing_enable = False

    def __init__(self, *args, **kwargs):
        pass

    def copy_for_thread(self):
        return self

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


@dataclasses.dataclass(frozen=True)
class _NetworkAddress:
    host: str
    port: int

    @property
    def is_ipv6(self):
        return ":" in self.host

    def to_tcp(self):
        return f"tcp://{self.host}:{self.port}"

    def to_host_port_str(self):
        return f"{self.host}:{self.port}"


class DisaggregationMode(enum.Enum):
    NULL = "null"
    PREFILL = "prefill"
    DECODE = "decode"


class _LateDConnState:
    @classmethod
    def create(cls, mgr, mode):
        return None


def _stubs():
    def package(name):
        module = types.ModuleType(name)
        module.__path__ = []
        return module

    def module(name, **attrs):
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        return mod

    def noop(*args, **kwargs):
        return None

    parallel = SimpleNamespace(
        num_dp_ranks=1,
        load_balance_method="round_robin",
        enable_dsa_cache_layer_split=False,
        enable_cp_tp_group_sharing=False,
        enable_kv_cache_sharding=False,
    )
    disagg = SimpleNamespace(
        disaggregation_decode_allocation_policy="early",
        disaggregation_transfer_backend="mooncake",
    )
    dist = module(
        "torch.distributed",
        get_world_size=lambda group=None: 1,
        ReduceOp=SimpleNamespace(MIN="min", MAX="max"),
    )
    torch = package("torch")
    torch.Tensor = type("Tensor", (), {})
    torch.distributed = dist
    stage = SimpleNamespace(stage_name="stage", level=1)
    stubs = {name: package(name) for name in (
        "decoupled_engine", PKG, f"{PKG}.disaggregation", f"{PKG}.disaggregation.base",
        f"{PKG}.disaggregation.common", f"{PKG}.disaggregation.mooncake",
        f"{PKG}.mem_cache", f"{PKG}.observability", f"{PKG}.distributed", f"{PKG}.utils",
    )}
    stubs.update({
        "torch": torch,
        "torch.distributed": dist,
        "prometheus_client": module("prometheus_client",
                                    Counter=lambda *a, **k: SimpleNamespace(inc=noop)),
        f"{PKG}.server_args": module(f"{PKG}.server_args", ServerArgs=object),
        f"{PKG}.disaggregation.late_d": module(
            f"{PKG}.disaggregation.late_d",
            LATE_D_OFF="off", LateDConnState=_LateDConnState, late_d_timer_verdict=noop,
            ADMIT_HEADER=b"LATE_D_ADMIT", INTENT_HEADER=b"LATE_D_INTENT",
            RELEASE_HEADER=b"LATE_D_RELEASE", intent_parts=noop,
            prefill_leader_bootstrap_info=noop, registration_frame=noop,
            registration_mode=noop),
        f"{PKG}.disaggregation.pp_consensus_store": module(
            f"{PKG}.disaggregation.pp_consensus_store", PPConsensusStore=dict),
        f"{PKG}.disaggregation.utils": module(
            f"{PKG}.disaggregation.utils", DisaggregationMode=DisaggregationMode,
            **{name: noop for name in (
                "filter_kv_indices_for_cp_rank", "filter_kv_indices_for_shard_rank",
                "get_dsv41_spec_layout", "build_dsa_tail_transfer_blocks",
                "build_transfer_entry_pairs", "compute_mamba_state_slice_byte_blocks",
                "is_elided_entry", "resolve_dcp_dst_entry_indices",
                "should_send_replicated_state", "slice_dsa_tail_dst_ptrs_for_pp")}),
        f"{PKG}.mem_cache.page_interleave": module(
            f"{PKG}.mem_cache.page_interleave", get_kv_shard_group=noop),
        f"{PKG}.observability.trace": module(
            f"{PKG}.observability.trace", TraceNullContext=_Trace,
            TraceReqContext=_Trace, trace_set_thread_info=noop),
        f"{PKG}.observability.mooncake_trace": module(
            f"{PKG}.observability.mooncake_trace",
            MooncakeRequestStage=SimpleNamespace(
                MOONCAKE_SEND=stage, MOONCAKE_WORKER_SEND=stage,
                MOONCAKE_WORKER_SEND_SESSION=stage),
            mooncake_trace_func=lambda stage: (lambda fn: fn),
            mooncake_trace_slice=noop),
        f"{PKG}.runtime_context": module(
            f"{PKG}.runtime_context",
            get_parallel=lambda: parallel, get_disagg=lambda: disagg,
            get_observability=lambda: SimpleNamespace(enable_trace=False),
            **{name: lambda: SimpleNamespace() for name in (
                "get_device", "get_schedule", "get_serving", "get_memory", "get_spec")},
            linear_attn_tp_size=lambda: 1, max_prefill_buffer_tokens=lambda: 0),
        f"{PKG}.utils.common": module(f"{PKG}.utils.common", ceil_align=noop),
        f"{PKG}.utils.network": module(
            f"{PKG}.utils.network", NetworkAddress=_NetworkAddress,
            get_local_ip_auto=noop, get_zmq_socket_on_host=noop),
        f"{PKG}.disaggregation.common.staging_handler": module(
            f"{PKG}.disaggregation.common.staging_handler",
            STAGING_WATERMARK_WAIT_S=1.0, StagingManagerMixin=type("Mixin", (), {}),
            **{name: noop for name in (
                "DecodeStagingContext", "PrefillStagingContext", "StagingRegisterInfo",
                "StagingTransferInfo", "handle_staging_rsp", "handle_watermark_msg")}),
        f"{PKG}.disaggregation.mooncake.utils": module(
            f"{PKG}.disaggregation.mooncake.utils",
            _validate_efa_allocator_compatibility=noop,
            check_mooncake_custom_mem_pool_enabled=lambda: (False, None)),
        f"{PKG}.distributed.parallel_state": module(
            f"{PKG}.distributed.parallel_state", get_mooncake_transfer_engine=noop),
    })
    return stubs, disagg


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, SRT / rel)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _compile_gate(namespace):
    """The decode metadata gate and the poll it runs in, from utils.py."""
    names = {"_poll_with_failure_injection", "_is_fake_transfer", "_apply_metadata_gate",
             "all_reduce_flags", "_all_reduce_polls", "poll_and_all_reduce"}
    path = SRT / "disaggregation/utils.py"
    tree = ast.parse(path.read_text())
    selected = [node for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in selected} == names
    module = ast.Module(body=[
        ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
        *selected,
    ], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return SimpleNamespace(**namespace)


@pytest.fixture(scope="module")
def engine():
    stubs, disagg = _stubs()
    loaded = {
        f"{PKG}.environ": "environ.py",
        f"{PKG}.disaggregation.base.conn": "disaggregation/base/conn.py",
        f"{PKG}.disaggregation.common.bootstrap": "disaggregation/common/bootstrap.py",
        f"{PKG}.disaggregation.common.utils": "disaggregation/common/utils.py",
        f"{PKG}.disaggregation.common.conn": "disaggregation/common/conn.py",
        f"{PKG}.disaggregation.mooncake.conn": "disaggregation/mooncake/conn.py",
    }
    saved = {name: sys.modules.get(name) for name in [*stubs, *loaded]}
    sys.modules.update(stubs)
    try:
        modules = {name: _load(name, rel) for name, rel in loaded.items()}
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
    envs = modules[f"{PKG}.environ"].envs
    base = modules[f"{PKG}.disaggregation.base.conn"]
    gate = _compile_gate({
        "envs": envs, "random": random, "KVPoll": base.KVPoll,
        "FAKE_BOOTSTRAP_HOST": "2.2.2.2", "get_disagg": lambda: disagg,
        "dist": stubs["torch.distributed"], "timed_phase": lambda name, **kw: (lambda fn: fn),
    })
    return SimpleNamespace(
        KVPoll=base.KVPoll,
        conn=modules[f"{PKG}.disaggregation.common.conn"],
        mooncake=modules[f"{PKG}.disaggregation.mooncake.conn"],
        utils=modules[f"{PKG}.disaggregation.common.utils"],
        gate=gate,
    )


class Clock:
    """time.time, time.monotonic and time.perf_counter of the connectors."""

    def __init__(self):
        self.now = 1_000_000.0

    def time(self):
        return self.now

    monotonic = perf_counter = time

    def sleep(self, seconds):
        self.now += seconds

    advance = sleep


@pytest.fixture
def clock(engine, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(engine.conn, "time", clock)
    monkeypatch.setattr(engine.mooncake, "time", clock)
    # The engine gets Logger.warning_once from transformers.
    monkeypatch.setattr(logging.Logger, "warning_once", logging.Logger.warning, raising=False)
    return clock


class Socket:
    def __init__(self):
        self.sent = []

    def send_multipart(self, parts, flags=0):
        self.sent.append(list(parts))


@pytest.fixture(autouse=True)
def prefill_socket(engine, monkeypatch):
    """The decode's socket to the prefill rank's bootstrap thread. Every test
    gets it: a real socket would keep the receivers' ZMQ context from closing."""
    socket = Socket()
    lock = threading.Lock()
    monkeypatch.setattr(engine.conn.CommonKVReceiver, "_connect_to_bootstrap_server",
                        classmethod(lambda cls, info: (socket, lock)))
    return socket


class FakeEngine:
    """Mooncake TransferEngine stand-in: KV writes and probes return scripted
    codes (0 once the script runs out)."""

    def __init__(self):
        self.kv_results, self.probe_results = [], []
        self.kv_writes, self.probes = [], []

    def write_kv(self, session_id, *args, **kwargs):
        self.kv_writes.append(session_id)
        return self.kv_results.pop(0) if self.kv_results else 0

    def batch_transfer_sync(self, session_id, src, dst, lengths):
        return 0

    def send_probe(self, session_id):
        self.probes.append(session_id)
        return self.probe_results.pop(0) if self.probe_results else 0

    def get_session_id(self):
        return SESSION


# ----------------------------------------------------------------------
# Rigs
# ----------------------------------------------------------------------


def _manager(engine, mode):
    """A MooncakeKVManager with the state CommonKVManager.__init__ sets for the
    transfer paths, and its control-plane sends recorded instead of sent."""
    mgr = object.__new__(engine.mooncake.MooncakeKVManager)
    mgr.disaggregation_mode = mode
    mgr.request_status = {}
    mgr.failure_records = {}
    mgr.failure_lock = threading.Lock()
    mgr._staging_outstanding = defaultdict(int)
    mgr._deferred_ack_targets = {}
    mgr._deferred_ack_poisoned_rooms = set()
    mgr.deferred_bootstrap = None
    mgr.defer_decode_allocation = False
    mgr.enable_deferred_decode_kv_release = False
    mgr.enable_staging = False
    mgr._staging_ctx = None
    mgr.late_d = None
    mgr.attn_tp_rank = mgr.attn_cp_rank = mgr.pp_rank = 0
    mgr.attn_tp_size = mgr.attn_cp_size = mgr.pp_size = 1
    mgr.kv_shard_size = 1
    mgr.waiting_timeout = 300
    mgr.transfer_stall_timeout = STALL_S
    mgr._transfer_progress = {}
    mgr.engine = FakeEngine()
    mgr.sent = []
    mgr._send_multipart_locked = (
        lambda endpoint, parts, is_ipv6=False, flags=0: mgr.sent.append((endpoint, list(parts))))
    return mgr


def decode_manager(engine):
    mgr = _manager(engine, DisaggregationMode.DECODE)
    mgr.local_ip, mgr.rank_port = DECODE
    mgr._staging_handler = None
    mgr.prefill_response_tracker = {}
    mgr.required_prefill_response_num_table = {}
    mgr.addr_to_rooms_tracker = defaultdict(set)
    mgr.connection_lock = threading.Lock()
    mgr.connection_pool = {}
    return mgr


def receiver_after_metadata(engine, mgr):
    """A decode receiver that sent its KV destination to the prefill."""
    receiver = engine.mooncake.MooncakeKVReceiver(mgr, PREFILL, ROOM)
    # What init() resolves from the prefill's bootstrap server ("early" policy).
    receiver.bootstrap_infos = [PREFILL_RANK]
    receiver.required_dst_info_num = receiver.required_prefill_response_num = 1
    mgr.required_prefill_response_num_table[ROOM] = 1
    mgr.update_status(ROOM, engine.KVPoll.WaitingForInput)
    receiver.send_metadata(np.arange(4, dtype=np.int32), aux_index=0)
    return receiver


def prefill_manager(engine):
    mgr = _manager(engine, DisaggregationMode.PREFILL)
    mgr.is_dummy_cp_rank = False
    mgr.enable_all_cp_ranks_for_transfer = False
    mgr.transfer_infos = {}
    mgr.req_to_decode_prefix_len = {}
    mgr.decode_kv_args_table = {}
    mgr.session_lock = threading.Lock()
    mgr.session_failures = defaultdict(int)
    mgr.failed_sessions = set()
    mgr.failed_session_probes = {}
    mgr.state_layout_rejections = {}
    mgr.failed_session_threshold = 3
    mgr.failed_session_probe_interval = 30.0
    mgr.failed_session_probe_max_interval = 300.0
    mgr.failed_session_idle_timeout = 600.0
    mgr.transfer_queues = [engine.utils.FastQueue()]
    mgr.enable_trace = False
    mgr.enable_custom_mem_pool = False
    mgr.custom_mem_pool_type = None
    mgr.is_mla_backend = True
    mgr.is_hybrid_mla_backend = False
    mgr._dcp_pack_max_tokens = None
    mgr.kv_args = SimpleNamespace(kv_data_ptrs=[0x1000], aux_data_ptrs=[0x2000],
                                  aux_item_lens=[64], state_types=[])
    mgr.send_kvcache = mgr.engine.write_kv
    return mgr


def bound_sender(engine, mgr, room):
    """A prefill sender whose decode destination arrived (the bootstrap
    thread's work), for a request of len(PAGES) pages."""
    sender = engine.mooncake.MooncakeKVSender(mgr, PREFILL, room)
    mgr.transfer_infos[room] = {SESSION: engine.mooncake.TransferInfo(
        room=room, endpoint=DECODE[0], dst_port=DECODE[1], mooncake_session_id=SESSION,
        dst_kv_indices=np.arange(len(PAGES), dtype=np.int32), dst_aux_index=0,
        dst_state_indices=[], required_dst_info_num=1, is_dummy=False)}
    mgr.decode_kv_args_table[SESSION] = engine.mooncake.KVArgsRegisterInfo(
        room="None", endpoint=DECODE[0], dst_port=DECODE[1], mooncake_session_id=SESSION,
        dst_kv_ptrs=[0x3000], dst_aux_ptrs=[0x4000], dst_state_data_ptrs=[],
        dst_tp_rank=0, dst_attn_tp_size=1, dst_kv_item_len=64, dst_state_item_lens=[],
        dst_state_dim_per_tensor=[], dst_kv_layer_ids=[0], dst_state_layer_ids=[])
    mgr.update_status(room, engine.KVPoll.WaitingForInput)
    sender.init(num_kv_indices=len(PAGES), aux_index=0)
    return sender


def run_worker(mgr):
    """Run the transfer worker over the queued chunks, then stop it."""
    mgr.transfer_queues[0].put(None)
    mgr.transfer_worker(mgr.transfer_queues[0], None)


def statuses_sent(mgr):
    """(decode endpoint, room, status) of each status message the prefill sent."""
    out = []
    for endpoint, parts in mgr.sent:
        parsed = mgr.parse_kv_status_message(parts)
        if parsed is not None:
            host, port = endpoint.removeprefix("tcp://").rsplit(":", 1)
            out.append(((host, int(port)), parsed[0], parsed[1]))
    return out


def failure_reason(engine, endpoint):
    with pytest.raises(engine.conn.KVTransferError) as err:
        endpoint.failure_exception()
    return err.value.failure_reason


# ----------------------------------------------------------------------
# Decode: a started transfer that stops making progress
# ----------------------------------------------------------------------


def test_decode_fails_a_started_transfer_that_stops_making_progress(
        engine, clock, prefill_socket):
    KVPoll = engine.KVPoll
    mgr = decode_manager(engine)
    mgr.waiting_timeout = 1500  # the symmetric preset's value
    receiver = receiver_after_metadata(engine, mgr)
    clock.advance(10)
    mgr.apply_prefill_status(bootstrap_room=ROOM, status=KVPoll.Transferring, prefill_rank=0)
    clock.advance(STALL_S - 1)
    assert receiver.poll() != KVPoll.Failed
    clock.advance(2)
    assert receiver.poll() == KVPoll.Failed
    # The prefill is told to drop the room, and the room's state here is freed.
    assert [parts[:2] for parts in prefill_socket.sent[1:]] == [[b"ABORT", str(ROOM).encode()]]
    assert "no progress" in failure_reason(engine, receiver)
    assert ROOM not in mgr.request_status


def test_decode_keeps_a_transfer_open_while_chunks_arrive(engine, clock):
    KVPoll = engine.KVPoll
    mgr = decode_manager(engine)
    receiver = receiver_after_metadata(engine, mgr)
    # Late D need mode: the destination is sent at the first prefill chunk and
    # the rest of a long prefill follows, one chunk every 100 s for 1000 s.
    for _ in range(10):
        clock.advance(100)
        mgr.apply_prefill_status(bootstrap_room=ROOM, status=KVPoll.Transferring, prefill_rank=0)
        assert receiver.poll() != KVPoll.Failed


def test_decode_fails_a_room_whose_metadata_never_arrives(engine, clock, prefill_socket):
    KVPoll = engine.KVPoll
    mgr = decode_manager(engine)
    receiver = receiver_after_metadata(engine, mgr)
    mgr.apply_prefill_status(bootstrap_room=ROOM, status=KVPoll.Success, prefill_rank=0)
    decode_req = SimpleNamespace(req=SimpleNamespace(bootstrap_host="10.0.0.1"),
                                 metadata_buffer_index=0, kv_receiver=receiver)
    empty_metadata = SimpleNamespace(bootstrap_room=np.zeros((1, 1), dtype=np.uint64))

    def poll():
        return engine.gate.poll_and_all_reduce(
            [receiver], None, decode_reqs=[decode_req], metadata_buffers=empty_metadata)[0]

    clock.advance(STALL_S - 1)
    assert poll() == KVPoll.Transferring
    clock.advance(2)
    assert poll() == KVPoll.Failed
    assert "metadata" in failure_reason(engine, receiver)


# ----------------------------------------------------------------------
# Prefill: the inflight queue's wait for transfer completion
# ----------------------------------------------------------------------


def test_prefill_fails_an_inflight_transfer_that_makes_no_progress(engine, clock):
    KVPoll = engine.KVPoll
    mgr = prefill_manager(engine)
    sender = bound_sender(engine, mgr, ROOM)
    sender.send(PAGES)  # the last chunk; the transfer worker never completes it
    clock.advance(STALL_S - 1)
    assert sender.poll() == KVPoll.WaitingForInput
    clock.advance(2)
    assert sender.poll() == KVPoll.Failed
    assert statuses_sent(mgr) == [(DECODE, ROOM, KVPoll.Failed)]
    assert "no progress" in failure_reason(engine, sender)


def test_prefill_chunk_progress_restarts_the_stall_clock(engine, clock):
    KVPoll = engine.KVPoll
    mgr = prefill_manager(engine)
    sender = bound_sender(engine, mgr, ROOM)
    sender.send(PAGES[:1])
    mgr.transfer_queues[0].put(None)  # the worker stops after the first chunk
    sender.send(PAGES[1:])  # the last chunk, which it never reaches
    clock.advance(200)
    mgr.transfer_worker(mgr.transfer_queues[0], None)
    clock.advance(STALL_S - 1)
    assert sender.poll() == KVPoll.WaitingForInput
    clock.advance(2)
    assert sender.poll() == KVPoll.Failed


def test_prefill_reports_each_chunk_but_the_last_to_the_decode(engine, clock):
    KVPoll = engine.KVPoll
    mgr = prefill_manager(engine)
    sender = bound_sender(engine, mgr, ROOM)
    sender.send(PAGES[:1])
    sender.send(PAGES[1:])
    run_worker(mgr)
    assert statuses_sent(mgr) == [(DECODE, ROOM, KVPoll.Transferring),
                                  (DECODE, ROOM, KVPoll.Success)]


# ----------------------------------------------------------------------
# Prefill: a failed send and the decode session
# ----------------------------------------------------------------------


def test_failed_send_fails_only_its_own_room(engine, clock):
    KVPoll = engine.KVPoll
    mgr = prefill_manager(engine)
    first, second = (bound_sender(engine, mgr, room) for room in (1, 2))
    mgr.engine.kv_results = [-1, 0]
    first.send(PAGES)
    second.send(PAGES)
    run_worker(mgr)
    assert mgr.engine.kv_writes == [SESSION, SESSION]
    assert (first.poll(), second.poll()) == (KVPoll.Failed, KVPoll.Success)
    assert "Failed to send kv chunk" in failure_reason(engine, first)


def test_session_fails_after_consecutive_failed_sends(engine, clock):
    KVPoll = engine.KVPoll
    mgr = prefill_manager(engine)
    senders = [bound_sender(engine, mgr, room) for room in (1, 2, 3, 4)]
    mgr.engine.kv_results = [-1, -1, -1]
    for sender in senders:
        sender.send(PAGES)
    run_worker(mgr)
    # The third failure marks the session failed: the fourth room is not sent.
    assert mgr.engine.kv_writes == [SESSION] * 3
    assert [sender.poll() for sender in senders] == [KVPoll.Failed] * 4
    assert "could be dead" in failure_reason(engine, senders[3])


def test_successful_send_restarts_the_failure_count(engine, clock):
    KVPoll = engine.KVPoll
    mgr = prefill_manager(engine)
    senders = [bound_sender(engine, mgr, room) for room in (1, 2, 3, 4, 5)]
    mgr.engine.kv_results = [-1, -1, 0, -1, -1]
    for sender in senders:
        sender.send(PAGES)
    run_worker(mgr)
    assert mgr.engine.kv_writes == [SESSION] * 5
    assert [sender.poll() for sender in senders] == [
        KVPoll.Failed, KVPoll.Failed, KVPoll.Success, KVPoll.Failed, KVPoll.Failed]


def test_failed_probe_marks_the_session_failed(engine, clock):
    KVPoll = engine.KVPoll
    mgr = prefill_manager(engine)
    first, second, third = (bound_sender(engine, mgr, room) for room in (1, 2, 3))
    mgr.engine.kv_results = [-1, -1]
    first.send(PAGES)
    second.send(PAGES)
    run_worker(mgr)  # two failed sends, below the three that mark the session failed
    mgr.engine.probe_results = [-1]
    mgr._run_one_probe_pass()  # the probe loop's pass
    third.send(PAGES)
    run_worker(mgr)
    assert mgr.engine.probes == [SESSION]
    assert mgr.engine.kv_writes == [SESSION, SESSION]
    assert third.poll() == KVPoll.Failed
    assert "could be dead" in failure_reason(engine, third)
