# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: Apache-2.0
"""Direct DP-rank -> detokenizer TCP routing (SGLANG_DIRECT_DP_DETOKENIZER).

Under DP attention with detokenizer_worker_num > 1 (and <= num_dp_ranks), each
request is permanently owned by one DP rank for its full decode lifetime, so
every DP rank scheduler pushes directly to detokenizer[dp_rank % N] on node 0
instead of funneling through a single-process Python MultiDetokenizerRouter.

Needs the engine (``decoupled_engine``); skips without it.
"""
from collections import Counter
from types import SimpleNamespace

import pytest

pytest.importorskip("decoupled_engine")

from decoupled_engine.srt import server_args as sa  # noqa: E402
from decoupled_engine.srt.entrypoints import engine as eng  # noqa: E402


def _make_server_args(**overrides):
    defaults = dict(
        model_path="/models/dummy",
        port=30000,
        nnodes=8,
        node_rank=0,
        tp_size=32,
        dp_size=1,
        attn_dp_size=32,
        attn_cp_size=1,
        enable_dp_attention=True,
        dist_init_addr="10.0.0.5:30233",
        nccl_port=25000,
        tokenizer_worker_num=2,
        detokenizer_worker_num=8,
        skip_tokenizer_init=False,
        use_ray=False,
        elastic_ep_backend=None,
        ep_join_mode=None,
        decoupled_spec_role="null",
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


@pytest.fixture
def fake_port_checks(monkeypatch):
    checked = []
    monkeypatch.setattr(sa, "wait_port_available", lambda port, name="": checked.append((port, name)))
    return checked


def test_direct_dp_detokenizer_disabled_by_default(monkeypatch, fake_port_checks):
    monkeypatch.delenv("SGLANG_DIRECT_DP_DETOKENIZER", raising=False)
    args = _make_server_args()
    assert not sa.direct_dp_detokenizer_enabled(args)

    pa_node0 = sa.PortArgs.init_new(args)
    assert pa_node0.detokenizer_ipc_names == ()
    assert pa_node0.detokenizer_ipc_name == "tcp://10.0.0.5:30235"

    worker_ports = [40000 + r for r in range(32)]
    for dp_rank in (0, 1, 7, 15, 31):
        pa_rank = sa.PortArgs.init_new(args, dp_rank=dp_rank, worker_ports=worker_ports)
        assert pa_rank.detokenizer_ipc_name == "tcp://10.0.0.5:30235"
        assert pa_rank.detokenizer_ipc_names == ()


def test_direct_dp_detokenizer_multi_host_ports_and_balanced_rank_mapping(monkeypatch, fake_port_checks):
    # Fails on base b13 (which has no SGLANG_DIRECT_DP_DETOKENIZER / detokenizer_ipc_names).
    monkeypatch.setenv("SGLANG_DIRECT_DP_DETOKENIZER", "1")
    monkeypatch.setenv("SGLANG_REMOTE_FRONTENDS", "1")
    args = _make_server_args(nnodes=8, tp_size=32, attn_dp_size=32, detokenizer_worker_num=8,
                             dist_init_addr="10.0.0.5:6233", port=6000)
    assert sa.direct_dp_detokenizer_enabled(args)

    pa_node0 = sa.PortArgs.init_new(args)
    assert len(pa_node0.detokenizer_ipc_names) == 8
    assert pa_node0.detokenizer_ipc_name == "tcp://10.0.0.5:6235"
    assert pa_node0.detokenizer_ipc_names[0] == "tcp://10.0.0.5:6235"
    # Extra endpoints start right after dist_init_port + DP_ATTENTION_HANDSHAKE_PORT_DELTA (+13).
    assert pa_node0.detokenizer_ipc_names[1:] == tuple(
        f"tcp://10.0.0.5:{6233 + 13 + i}" for i in range(1, 8)
    )
    # Every endpoint uses node 0's host IP (never 127.0.0.1) and avoids all fixed/handshake ports.
    ports = [int(ep.rsplit(":", 1)[1]) for ep in pa_node0.detokenizer_ipc_names]
    assert len(set(ports)) == 8
    assert all(ep.startswith("tcp://10.0.0.5:") for ep in pa_node0.detokenizer_ipc_names)
    reserved = {6233, 6234, 6236, 6237, 6238, 6239, 6240, 6246}
    assert not (set(ports) & reserved)
    # All extra detokenizer ports were prechecked on node 0.
    checked_ports = {p for p, _ in fake_port_checks}
    assert set(ports) <= checked_ports

    # Ranks across all 8 hosts (including node_rank > 0) map deterministically via dp_rank % 8.
    worker_ports = [41000 + r for r in range(32)]
    counts = Counter()
    for node_rank in range(8):
        remote_args = _make_server_args(
            nnodes=8, node_rank=node_rank, tp_size=32, attn_dp_size=32,
            detokenizer_worker_num=8, dist_init_addr="10.0.0.5:6233", port=6000,
        )
        for local in range(4):
            dp_rank = node_rank * 4 + local
            pa_rank = sa.PortArgs.init_new(remote_args, dp_rank=dp_rank, worker_ports=worker_ports)
            assert pa_rank.detokenizer_ipc_name == pa_node0.detokenizer_ipc_names[dp_rank % 8]
            counts[pa_rank.detokenizer_ipc_name] += 1
    assert dict(counts) == {ep: 4 for ep in pa_node0.detokenizer_ipc_names}


def test_direct_dp_detokenizer_port_overflow_has_no_collisions(monkeypatch, fake_port_checks):
    monkeypatch.setenv("SGLANG_DIRECT_DP_DETOKENIZER", "1")
    for dist_port in (65520, 65532):
        args = _make_server_args(dist_init_addr=f"10.0.0.5:{dist_port}", detokenizer_worker_num=8)
        pa = sa.PortArgs.init_new(args)
        ports = [int(ep.rsplit(":", 1)[1]) for ep in pa.detokenizer_ipc_names]
        assert len(set(ports)) == 8
        assert all(1 <= p <= 65535 for p in ports)
        tok_port = int(pa.tokenizer_ipc_name.rsplit(":", 1)[1])
        rpc_port = int(pa.rpc_ipc_name.rsplit(":", 1)[1])
        metrics_port = int(pa.metrics_ipc_name.rsplit(":", 1)[1])
        sched_port = int(pa.scheduler_input_ipc_name.rsplit(":", 1)[1])
        load_port = int(pa.load_collector_ipc_name.rsplit(":", 1)[1])
        fixed = {dist_port, tok_port, rpc_port, metrics_port, sched_port, load_port}
        assert not (set(ports) & fixed)


def test_direct_dp_detokenizer_bypasses_router_subprocess(monkeypatch, fake_port_checks):
    monkeypatch.setenv("SGLANG_DIRECT_DP_DETOKENIZER", "1")
    args = _make_server_args(detokenizer_worker_num=6, attn_dp_size=24, tp_size=24, nnodes=6)
    pa = sa.PortArgs.init_new(args)

    spawned = []

    class FakeProc:
        def __init__(self, target, args=(), kwargs=None):
            self.target = target
            self.args = args
            self.kwargs = kwargs or {}
            self.pid = 1000 + len(spawned)

        def start(self):
            spawned.append((self.target, self.args, self.kwargs))

    monkeypatch.setattr(eng.mp, "Process", FakeProc)
    monkeypatch.setattr(eng, "get_serving", lambda: SimpleNamespace(detokenizer_worker_num=6))
    monkeypatch.setattr(eng, "get_observability", lambda: SimpleNamespace(enable_metrics=True))

    dummy_fn = lambda sa_, pa_: None
    procs, names = eng.Engine._launch_detokenizer_subprocesses(args, pa, dummy_fn)
    assert len(procs) == 6
    assert names == [f"detokenizer_{i}" for i in range(6)]
    assert "detokenizer_router" not in names
    bound_endpoints = [call_args[1].detokenizer_ipc_name for _, call_args, _ in spawned]
    assert tuple(bound_endpoints) == pa.detokenizer_ipc_names
    # Original port_args was not mutated.
    assert pa.detokenizer_ipc_name == pa.detokenizer_ipc_names[0]

    # When disabled, MultiDetokenizerRouter is still launched as before.
    spawned.clear()
    monkeypatch.setenv("SGLANG_DIRECT_DP_DETOKENIZER", "0")
    pa_off = sa.PortArgs.init_new(args)
    procs_off, names_off = eng.Engine._launch_detokenizer_subprocesses(args, pa_off, dummy_fn)
    assert len(procs_off) == 7
    assert names_off[-1] == "detokenizer_router"


@pytest.mark.parametrize(
    "env_overrides,arg_overrides",
    [
        ({"SGLANG_DIRECT_DP_DETOKENIZER": "0"}, {}),
        ({"SGLANG_DIRECT_DP_DETOKENIZER": "1"}, {"enable_dp_attention": False, "attn_dp_size": 1}),
        ({"SGLANG_DIRECT_DP_DETOKENIZER": "1"}, {"detokenizer_worker_num": 1}),
        ({"SGLANG_DIRECT_DP_DETOKENIZER": "1"}, {"detokenizer_worker_num": 33, "attn_dp_size": 32}),
        ({"SGLANG_DIRECT_DP_DETOKENIZER": "1"}, {"ep_join_mode": "scale"}),
        ({"SGLANG_DIRECT_DP_DETOKENIZER": "1"}, {"ep_join_mode": "recover"}),
        ({"SGLANG_DIRECT_DP_DETOKENIZER": "1"}, {"elastic_ep_backend": "mooncake"}),
        ({"SGLANG_DIRECT_DP_DETOKENIZER": "1"}, {"skip_tokenizer_init": True}),
        ({"SGLANG_DIRECT_DP_DETOKENIZER": "1"}, {"use_ray": True}),
        ({"SGLANG_DIRECT_DP_DETOKENIZER": "1", "SGLANG_RUST_SERVER": "1"}, {}),
    ],
)
def test_direct_dp_detokenizer_fallbacks_when_ineligible(monkeypatch, env_overrides, arg_overrides):
    monkeypatch.delenv("SGLANG_RUST_SERVER", raising=False)
    for k, v in env_overrides.items():
        monkeypatch.setenv(k, v)
    args = _make_server_args(**arg_overrides)
    assert not sa.direct_dp_detokenizer_enabled(args)


def test_direct_dp_detokenizer_live_zmq_roundtrip(monkeypatch):
    zmq = pytest.importorskip("zmq")
    from decoupled_engine.srt.managers.io_struct import FreezeGCReq, sock_recv, sock_send
    from decoupled_engine.srt.utils.network import get_zmq_socket

    ctx = zmq.Context()
    pulls, pushes = [], []
    try:
        # Bind 2 detokenizer TCP PULL sockets directly (simulating node 0 detokenizer_0/1).
        endpoints = []
        for _ in range(2):
            s = ctx.socket(zmq.PULL)
            port = s.bind_to_random_port("tcp://127.0.0.1")
            pulls.append(s)
            endpoints.append(f"tcp://127.0.0.1:{port}")

        # 4 DP ranks connect directly to endpoints[dp_rank % 2] (no MultiDetokenizerRouter).
        for dp_rank in range(4):
            p = get_zmq_socket(ctx, zmq.PUSH, endpoints[dp_rank % 2], False)
            pushes.append(p)
            sock_send(p, (dp_rank, f"rid_{dp_rank}"))
            sock_send(p, FreezeGCReq(gc_threshold=None))

        received = [[], []]
        for idx, pull in enumerate(pulls):
            pull.setsockopt(zmq.RCVTIMEO, 2000)
            for _ in range(4):
                received[idx].append(sock_recv(pull))

        # Detokenizer 0 got DP ranks 0, 2 + FreezeGCReq; Detokenizer 1 got DP ranks 1, 3 + FreezeGCReq.
        for idx, expected_ranks in ((0, {0, 2}), (1, {1, 3})):
            data_msgs = [m for m in received[idx] if isinstance(m, tuple)]
            gc_msgs = [m for m in received[idx] if isinstance(m, FreezeGCReq)]
            assert {r for r, _ in data_msgs} == expected_ranks
            assert len(gc_msgs) == 2
    finally:
        for s in pushes + pulls:
            s.close(linger=0)
        ctx.term()
