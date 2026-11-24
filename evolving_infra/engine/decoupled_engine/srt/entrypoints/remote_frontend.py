# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: Apache-2.0
"""Remote frontend: tokenizer workers of an engine over several hosts, run on another host.

An engine over several hosts (``--nnodes > 1`` with DP attention) serves its frontend from node 0:
the HTTP server, the tokenizer workers, the detokenizers and the DP controller. The tokenizer workers
carry most of that CPU and memory, on a host whose ranks every expert-parallel step waits for. A
remote frontend runs more tokenizer workers for the same engine on another host:

- it takes node 0's engine arguments (so the same ``--dist-init-addr`` and so the same PortArgs
  endpoints), with this host's ``--port`` and ``--tokenizer-worker-num``;
- ``SGLANG_REMOTE_FRONTEND_OF`` is node 0's HTTP URL and ``SGLANG_REMOTE_FRONTEND_IP`` this host's
  IP;
- node 0 runs with ``SGLANG_REMOTE_FRONTENDS=1``, so its MultiTokenizerRouter also listens on
  ``PortArgs.tokenizer_worker_tcp_name``.

Each worker registers with node 0's router over TCP and sends its requests there, as node 0's own
workers do over IPC. Node 0's detokenizers push a request's outputs to the TCP socket its worker
stamped on the request (``http_worker_ipc``). ``/v1/loads`` is answered from node 0's.

    python -m decoupled_engine.launch_remote_frontend <node 0's engine arguments> \\
        --port <port> --tokenizer-worker-num <workers>
"""

import json
import logging
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Optional, Tuple

from decoupled_engine.srt.environ import envs

logger = logging.getLogger(__name__)

# The scheduler's handshake fields (Scheduler.get_init_info) that node 0's /server_info carries at
# its top level; a tokenizer worker reads max_req_input_len and startup_time.
SCHEDULER_INFO_KEYS = (
    "status",
    "max_total_num_tokens",
    "max_req_input_len",
    "startup_time",
    "hicache_object_layout",
)


def node0_url() -> Optional[str]:
    """Node 0's HTTP URL in a remote frontend, else None."""
    url = envs.SGLANG_REMOTE_FRONTEND_OF.get()
    return url.rstrip("/") if url else None


def scheduler_info_from_server_info(info: Dict[str, Any]) -> Dict[str, Any]:
    """The scheduler fields of node 0's /server_info."""
    if "max_req_input_len" not in info:
        raise ValueError("node 0's /server_info has no max_req_input_len")
    return {key: info[key] for key in SCHEDULER_INFO_KEYS if key in info}


def fetch_scheduler_info(
    url: str, timeout_s: float = 3600.0, poll_s: float = 5.0
) -> Dict[str, Any]:
    """Node 0's scheduler fields, once node 0 serves (it may still be starting)."""
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            with urllib.request.urlopen(f"{url}/server_info", timeout=60) as resp:
                return scheduler_info_from_server_info(json.load(resp))
        except (OSError, ValueError) as e:
            if time.monotonic() > deadline:
                raise RuntimeError(f"node 0 at {url} did not serve /server_info") from e
            logger.info("Waiting for node 0 at %s: %s", url, e)
            time.sleep(poll_s)


def worker_output_endpoint(host_ip: str) -> str:
    """The TCP endpoint a remote tokenizer worker binds for its outputs: this host's IP with ZMQ's
    wildcard port, so that the bind itself takes a free port. A port picked before the bind (bind
    to 0, close, bind again after the tokenizer loads) can go to two workers that start together;
    the second bind then fails, and uvicorn stops every worker of the host. The worker stamps
    ``bound_endpoint`` on its requests for node 0's detokenizers to push to."""
    from decoupled_engine.srt.utils.network import is_valid_ipv6_address

    host = f"[{host_ip}]" if is_valid_ipv6_address(host_ip) else host_ip
    return f"tcp://{host}:*"


def bound_endpoint(endpoint: str, socket: Any) -> str:
    """The endpoint ``socket`` was bound to: ``endpoint`` itself, or for a wildcard port the
    address and port the bind took (ZMQ_LAST_ENDPOINT)."""
    if not endpoint.endswith(":*"):
        return endpoint
    import zmq

    return socket.getsockopt_string(zmq.LAST_ENDPOINT)


def fetch_node0_loads(query: str) -> Tuple[int, str, bytes]:
    """Node 0's /v1/loads for ``query``: (status, content type, body). A remote frontend's workers
    see no load snapshots of their own (node 0's MultiTokenizerRouter keeps them in node 0's
    shared memory). Blocking: call it off the event loop."""
    request = f"{node0_url()}/v1/loads" + (f"?{query}" if query else "")
    try:
        with urllib.request.urlopen(request, timeout=30) as resp:
            return resp.status, resp.headers.get("Content-Type", "application/json"), resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type", "application/json"), e.read()


def run_remote_frontend(server_args) -> None:
    """Serve ``--tokenizer-worker-num`` tokenizer workers for node 0's engine on ``--port``."""
    from decoupled_engine.srt.entrypoints.engine import _set_envs_and_config
    from decoupled_engine.srt.entrypoints.http_server import (
        run_http_workers,
        set_uvicorn_logging_configs,
    )
    from decoupled_engine.srt.managers.multi_tokenizer_mixin import (
        write_data_for_multi_tokenizer,
    )
    from decoupled_engine.srt.parser.template_detection import resolve_auto_parsers
    from decoupled_engine.srt.plugins import load_plugins
    from decoupled_engine.srt.runtime_context import get_serving, publish
    from decoupled_engine.srt.server_args import PortArgs

    url = node0_url()
    if url is None or not envs.SGLANG_REMOTE_FRONTEND_IP.get():
        raise ValueError(
            "A remote frontend needs SGLANG_REMOTE_FRONTEND_OF (node 0's HTTP URL) and "
            "SGLANG_REMOTE_FRONTEND_IP (this host's IP)"
        )
    server_args.resolve_once()
    # As node 0's main process does before it starts its workers (Engine._launch_subprocesses):
    # among others the Prometheus multiprocess directory every worker's /metrics writes to.
    _set_envs_and_config(server_args)
    load_plugins()
    server_args.check_server_args()
    resolve_auto_parsers(server_args)
    publish(server_args, role="tokenizer")
    if get_serving().tokenizer_worker_num < 2:
        raise ValueError("A remote frontend serves through --tokenizer-worker-num >= 2 workers")

    # Node 0's endpoints (this process binds none of them): the workers send to node 0's router
    # over TCP instead of the local IPC endpoint.
    port_args = PortArgs.init_new(server_args)
    if not port_args.tokenizer_worker_tcp_name:
        raise ValueError(
            "No remote-worker endpoint: a remote frontend needs --enable-dp-attention over "
            "--nnodes > 1 with --dist-init-addr"
        )
    port_args.tokenizer_worker_ipc_name = port_args.tokenizer_worker_tcp_name

    scheduler_info = fetch_scheduler_info(url)
    logger.info(
        "Remote frontend of %s: %d tokenizer workers on port %d, router %s",
        url,
        get_serving().tokenizer_worker_num,
        get_serving().port,
        port_args.tokenizer_worker_tcp_name,
    )
    args_shm = write_data_for_multi_tokenizer(port_args, server_args, scheduler_info)
    try:
        set_uvicorn_logging_configs(server_args)
        # Node 0's worker server, options and all. Among them the workers' health-check timeout
        # (SGLANG_UVICORN_WORKER_HEALTHCHECK_TIMEOUT): uvicorn's own 5 s kills a worker still
        # importing on a busy host, and every replacement after it, over and over.
        run_http_workers()
    finally:
        args_shm.unlink()
