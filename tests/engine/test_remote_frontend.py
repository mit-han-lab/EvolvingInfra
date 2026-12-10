# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: Apache-2.0
"""Remote frontends: tokenizer workers of an engine over several hosts that run on another host
(srt/entrypoints/remote_frontend.py, SGLANG_REMOTE_FRONTENDS).

Needs the engine (``decoupled_engine``); skips without it.
"""
import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest

pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.entrypoints import remote_frontend as rf  # noqa: E402
from decoupled_engine.srt.managers import multi_tokenizer_mixin as mtm  # noqa: E402
from decoupled_engine.srt.managers.io_struct import TokenizerWorkerRegistrationReq  # noqa: E402


def test_a_remote_frontend_takes_the_schedulers_fields_of_node0s_server_info():
    info = {"max_req_input_len": 1048000, "max_total_num_tokens": 9, "startup_time": {"a": 1},
            "status": "ready", "model_path": "/m", "port": 30000}
    assert rf.scheduler_info_from_server_info(info) == {
        "status": "ready", "max_total_num_tokens": 9, "max_req_input_len": 1048000, "startup_time": {"a": 1}}
    with pytest.raises(ValueError):
        rf.scheduler_info_from_server_info({"model_path": "/m"})


def test_a_remote_worker_takes_its_outputs_on_a_tcp_socket_of_its_host():
    # The bind takes the port (ZMQ's wildcard), not a pick made seconds before it.
    assert rf.worker_output_endpoint("10.1.2.3") == "tcp://10.1.2.3:*"
    assert rf.worker_output_endpoint("fd00::7") == "tcp://[fd00::7]:*"


def test_workers_starting_together_on_one_host_bind_distinct_ports_and_stamp_them():
    zmq = pytest.importorskip("zmq")
    ctx = zmq.Context()
    socks = [ctx.socket(zmq.PULL) for _ in range(8)]
    try:
        endpoints = []
        for s in socks:
            endpoint = rf.worker_output_endpoint("127.0.0.1")
            s.bind(endpoint)
            endpoints.append(rf.bound_endpoint(endpoint, s))
        hosts_ports = [e.removeprefix("tcp://").rsplit(":", 1) for e in endpoints]
        assert {h for h, _ in hosts_ports} == {"127.0.0.1"}
        assert len({int(p) for _, p in hosts_ports}) == 8
        # Node 0's own workers' ipc endpoints are stamped as they are.
        assert rf.bound_endpoint("ipc:///tmp/w", socks[0]) == "ipc:///tmp/w"
    finally:
        for s in socks:
            s.close(linger=0)
        ctx.term()


@pytest.fixture
def node0(monkeypatch):
    """A stand-in for node 0's HTTP server (/server_info, /v1/loads); yields the paths it was asked."""
    paths = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            paths.append(self.path)
            code, body = 404, b"{}"
            if self.path.startswith("/server_info"):
                code, body = 200, json.dumps({"max_req_input_len": 7, "startup_time": {}, "port": 30000}).encode()
            elif self.path.startswith("/v1/loads"):
                code = 400 if "dp_rank=99" in self.path else 200
                body = json.dumps({"loads": [{"dp_rank": 0, "num_running_reqs": 3}]}).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("SGLANG_REMOTE_FRONTEND_OF", f"http://127.0.0.1:{server.server_port}/")
    try:
        yield paths
    finally:
        server.shutdown()


def test_a_remote_frontend_reads_node0(node0):
    assert not rf.node0_url().endswith("/")
    assert rf.fetch_scheduler_info(rf.node0_url()) == {"max_req_input_len": 7, "startup_time": {}}
    status, content_type, body = rf.fetch_node0_loads("include=core")
    assert (status, content_type) == (200, "application/json")
    assert json.loads(body)["loads"][0]["num_running_reqs"] == 3
    assert node0[-1] == "/v1/loads?include=core"
    assert rf.fetch_node0_loads("dp_rank=99")[0] == 400  # node 0's answer, errors included


def test_a_remote_frontend_starts_its_workers_as_node0_does(node0, monkeypatch):
    # Through node 0's run_http_workers (its options: the workers' health-check timeout, SO_REUSEPORT,
    # HTTP/2), once the workers' args are in shared memory with node 0's TCP endpoint as their router.
    from decoupled_engine.srt import plugins, runtime_context
    from decoupled_engine.srt import server_args as sa
    from decoupled_engine.srt.entrypoints import engine, http_server
    from decoupled_engine.srt.parser import template_detection

    calls = []

    def write_args(port_args, server_args, scheduler_info):
        calls.append(("args", port_args.tokenizer_worker_ipc_name, scheduler_info))
        return SimpleNamespace(unlink=lambda: calls.append("unlink"))

    monkeypatch.setenv("SGLANG_REMOTE_FRONTEND_IP", "10.0.0.2")
    monkeypatch.setattr(engine, "_set_envs_and_config", lambda server_args: calls.append("envs"))
    monkeypatch.setattr(plugins, "load_plugins", lambda: None)
    monkeypatch.setattr(template_detection, "resolve_auto_parsers", lambda server_args: None)
    monkeypatch.setattr(runtime_context, "publish", lambda server_args, role: calls.append(role))
    monkeypatch.setattr(runtime_context, "get_serving", lambda: SimpleNamespace(tokenizer_worker_num=4, port=30500))
    monkeypatch.setattr(sa.PortArgs, "init_new", staticmethod(lambda server_args: SimpleNamespace(
        tokenizer_worker_tcp_name="tcp://10.0.0.1:30240", tokenizer_worker_ipc_name="ipc:///tmp/w")))
    monkeypatch.setattr(mtm, "write_data_for_multi_tokenizer", write_args)
    monkeypatch.setattr(http_server, "set_uvicorn_logging_configs", lambda server_args: None)
    monkeypatch.setattr(http_server, "run_http_workers", lambda: calls.append("serve"))
    rf.run_remote_frontend(SimpleNamespace(resolve_once=lambda: None, check_server_args=lambda: None))
    assert calls == ["envs", "tokenizer", ("args", "tcp://10.0.0.1:30240", {"max_req_input_len": 7, "startup_time": {}}),
                     "serve", "unlink"]


def test_v1_loads_of_a_remote_frontend_are_node0s(node0):
    fastapi = pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from decoupled_engine.srt.entrypoints import v1_loads

    app = fastapi.FastAPI()
    app.include_router(v1_loads.router)
    app.dependency_overrides[v1_loads._get_tokenizer_manager] = lambda: None  # no snapshots of its own
    response = TestClient(app).get("/v1/loads", params={"include": "core", "dp_rank": 2})
    assert response.status_code == 200 and response.json()["loads"][0]["num_running_reqs"] == 3
    assert node0[-1] == "/v1/loads?dp_rank=2&include=core"


def test_node0s_router_takes_remote_workers_as_it_takes_local_ones(monkeypatch):
    # The forward loop over the remote workers' TCP socket: a registration adds the worker's TCP
    # output address (pause/continue broadcasts reach it), a request goes on to the scheduler.
    registration = TokenizerWorkerRegistrationReq(worker_ipc_name="tcp://10.0.0.2:41000")
    request = SimpleNamespace(rid="r1")
    queue, read_from, sent = [registration, request], [], []

    async def recv(sock):
        read_from.append(sock)
        if not queue:
            raise asyncio.CancelledError
        return queue.pop(0)

    async def send(sock, obj):
        sent.append((sock, obj))

    monkeypatch.setattr(mtm, "async_sock_recv", recv)
    monkeypatch.setattr(mtm, "async_sock_send", send)
    router = object.__new__(mtm.MultiTokenizerRouter)
    router.receive_from_worker, router.send_to_scheduler, router.all_worker_ipcs = "local", "scheduler", set()
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(router.router_worker_obj("remote"))
    assert set(read_from) == {"remote"}
    assert router.all_worker_ipcs == {"tcp://10.0.0.2:41000"}
    assert sent == [("scheduler", request)]
