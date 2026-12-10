# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""The KV event bridge binds OS-assigned loopback ports and reports the endpoints it bound in its
ready stats; a bind failure is logged with ZMQ's errno and message."""
import asyncio
import json
import socket
from types import SimpleNamespace

import pytest

pytest.importorskip("msgpack")
zmq = pytest.importorskip("zmq")

from evolving_infra.router.indexer import kv_event_bridge as kb  # noqa: E402

WILDCARD = "tcp://127.0.0.1:*"


def bridge_args(stats_file, downstream):
    return SimpleNamespace(upstream_pub="tcp://127.0.0.1:9", upstream_replay="tcp://127.0.0.1:9",
                           downstream_pub=downstream, downstream_replay=downstream, topic="",
                           replay_timeout_s=30.0, replay_max_retries=16, hwm=100, max_replays=16,
                           stats_file=stats_file)


def test_bridges_bind_os_assigned_loopback_ports_and_report_them(tmp_path):
    stats = [tmp_path / f"bridge-{i}-stats.json" for i in range(2)]

    async def main():
        bridges = [kb.Bridge(bridge_args(s, WILDCARD)) for s in stats]
        tasks = [asyncio.create_task(b.run()) for b in bridges]
        try:
            for s in stats:
                for _ in range(500):
                    if s.exists() and json.loads(s.read_text())["state"] == "ready":
                        break
                    await asyncio.sleep(0.01)
            return [json.loads(s.read_text()) for s in stats]
        finally:
            for b in bridges:
                b.stop.set()
            await asyncio.gather(*tasks)

    reported = asyncio.run(main())
    assert [r["state"] for r in reported] == ["ready", "ready"]
    endpoints = [r[k] for r in reported for k in ("downstream_pub", "downstream_replay")]
    hosts_ports = [e.removeprefix("tcp://").rsplit(":", 1) for e in endpoints]
    assert {h for h, _ in hosts_ports} == {"127.0.0.1"}
    assert all(p.isdigit() for _, p in hosts_ports) and len({p for _, p in hosts_ports}) == 4


def test_a_bind_failure_is_logged_with_zmqs_errno_and_message(tmp_path, capsys):
    holder = socket.socket()
    holder.bind(("127.0.0.1", 0))
    holder.listen(1)
    taken = f"tcp://127.0.0.1:{holder.getsockname()[1]}"

    async def main():
        await kb.Bridge(bridge_args(tmp_path / "stats.json", taken)).run()

    try:
        with pytest.raises(zmq.ZMQError):
            asyncio.run(main())
    finally:
        holder.close()
    fatal = [json.loads(line) for line in capsys.readouterr().out.splitlines() if '"event": "fatal"' in line]
    assert len(fatal) == 1
    assert fatal[0]["errno"] == zmq.EADDRINUSE and "in use" in fatal[0]["reason"].lower()
    assert json.loads((tmp_path / "stats.json").read_text())["state"] == "failed"
