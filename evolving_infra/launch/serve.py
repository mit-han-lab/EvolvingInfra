# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Start this host's part of the stack and keep it running.

Every host runs its engines (and, with the planner, a trace server). The first host also runs the
KV directory, the frontend, the router and the planner, once every engine answers /health.
"""
import importlib.util
import json
import os
from pathlib import Path
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request

from evolving_infra.launch import hardware
from evolving_infra.launch.layout import (
    FRONTEND_PORT,
    GATEWAY_PORT,
    INDEXER_PORT,
    INDEXER_QUERY_PORT,
    MOONCAKE_MASTER_PORT,
    MOONCAKE_METRICS_PORT,
    ROUTER_PORT,
    TRACE_PORT,
    workers,
)


def engine_python() -> str:
    """The interpreter with the engine: this one, or python3 (the engine's in the runtime image)."""
    return sys.executable if importlib.util.find_spec("decoupled_engine") else "python3"


def _cpu_numa_node_for_nic(device: str) -> int | None:
    """Return the CPU-bearing NUMA node of ``device`` (never a GPU-HBM-only NUMA node)."""
    primary = (device or "").split(",")[0].strip()
    if not primary:
        return None
    numa_path = Path(f"/sys/class/infiniband/{primary}/device/numa_node")
    try:
        nid = int(numa_path.read_text().strip())
    except (OSError, ValueError):
        return None
    if nid < 0:
        return None
    cpulist_path = Path(f"/sys/devices/system/node/node{nid}/cpulist")
    try:
        if not cpulist_path.read_text().strip():
            return None
    except OSError:
        return None
    return nid


def _argument_groups(args: list[str]) -> list[list[str]]:
    """Keep each option with its following values, including negative numbers."""
    groups = []
    for arg in args:
        if not groups or arg.startswith("--") or (arg.startswith("-") and arg[1:2].isalpha()):
            groups.append([arg])
        else:
            groups[-1].append(arg)
    return groups


def merge_args(base: list[str], overrides: list[str]) -> list[str]:
    """Replace options together with their values, keeping untouched groups."""
    replaced = {group[0].split("=", 1)[0] for group in _argument_groups(overrides)}
    return [arg for group in _argument_groups(base)
            if group[0].split("=", 1)[0] not in replaced for arg in group] + overrides


class Stack:
    def __init__(self, cfg: dict, hosts: list, rank: int, work_dir: Path):
        self.cfg, self.rank = cfg, rank
        self.ips = [hardware.address(h) for h in hosts]
        self.dir = work_dir
        (self.dir / "logs").mkdir(parents=True, exist_ok=True)
        gpus = hardware.gpu_count()
        per_worker = cfg.get("gpus_per_worker") or (gpus if len(hosts) > 1 else gpus // 2)
        if per_worker < 1:
            raise SystemExit(f"one host runs a prefill and a decode worker: it needs 2 GPUs or more, this one has {gpus}")
        if per_worker > gpus:
            raise SystemExit(f"gpus_per_worker is {per_worker}, but this host has {gpus} GPUs")
        total = (gpus // per_worker) * len(hosts)
        # Engine flags and variables per starting role (static P/D only, see config()), and the
        # hosts each of its workers spans.
        self.roles = cfg.get("roles") or {}
        self.workers = workers(self.ips, gpus, per_worker, cfg.get("prefill_workers") or total // 2,
                               dp_attention=bool(cfg.get("dp_attention")),
                               hosts={role: (r or {}).get("hosts_per_worker") for role, r in self.roles.items()})
        # The workers with an engine process on this host: node rank - w.host of each.
        self.mine = [w for w in self.workers if w.host <= rank < w.host + w.nodes]
        self.head = self.ips[0]
        self.remote = self.remote_frontends()
        self.planner = cfg.get("planner")  # None: off; a dict of planner arguments: on
        self.eagle = "--speculative-algorithm=EAGLE" in " ".join(cfg.get("engine_args", [])).replace("algorithm ", "algorithm=")
        # KV session retention needs a FULL-only or FULL+SWA cache tree; the engine preset decides the
        # same way per model. `retention: false` in the config turns it off in the router for the others.
        self.retention = cfg.get("retention", True)
        # The agent gateway for coding-agent harnesses runs only with a `gateway` section; its `host`
        # is the bind address (default 127.0.0.1: this host only).
        self.gateway = cfg.get("gateway")
        if self.gateway is not None and not isinstance(self.gateway, dict):
            raise SystemExit("gateway: give a mapping, e.g. {host: 0.0.0.0}")
        # Optional Mooncake Shared L2 pool across all nodes (replaces Python PeerKVServicer).
        mc_cfg = cfg.get("mooncake_l2")
        if mc_cfg is not None and not isinstance(mc_cfg, dict):
            raise SystemExit("mooncake_l2: give a mapping, e.g. {enabled: true, segment_gb_per_node: 640}")
        self.mooncake_l2 = mc_cfg if (mc_cfg and mc_cfg.get("enabled", True)) else None
        self.procs = []

    def remote_frontends(self) -> list:
        """(worker, host, port, tokenizer workers) of every remote frontend.

        A worker over several hosts serves its frontend from its first host: the HTTP server, the
        tokenizer workers, the detokenizers and the DP controller. The tokenizer workers carry most
        of its CPU and memory, on a host whose ranks every expert-parallel step waits for.
        ``roles.<role>.remote_frontends: {hosts: [...], workers: K, port: P}`` runs K more tokenizer
        workers on each listed host (by index; not the worker's own hosts), serving on port P there,
        for that role's worker. The router then sends the worker's requests to those hosts in turn;
        the worker's first host keeps its DP controller and detokenizers (its own tokenizer workers
        answer only health checks)."""
        out = []
        for role, spec in self.roles.items():
            spec = (spec or {}).get("remote_frontends")
            if not spec:
                continue
            ws = [w for w in self.workers if w.role == role]
            if len(ws) != 1 or ws[0].nodes < 2:
                raise SystemExit(f"roles.{role}.remote_frontends needs exactly one {role} worker over several hosts")
            w = ws[0]
            hosts = [int(h) for h in spec.get("hosts") or []]
            workers_per_host, port = int(spec.get("workers") or 0), int(spec.get("port") or 30500)
            if not hosts or workers_per_host < 2:
                raise SystemExit(f"roles.{role}.remote_frontends: give hosts and workers >= 2 per host")
            for h in hosts:
                if not 0 <= h < len(self.ips) or w.host <= h < w.host + w.nodes:
                    raise SystemExit(f"roles.{role}.remote_frontends: host {h} is not another host of the stack")
                taken = {p for v in self.workers if v.host <= h < v.host + v.nodes for p in v.ports(h - v.host)}
                if port in taken:
                    raise SystemExit(f"roles.{role}.remote_frontends: port {port} is a worker's port on host {h}")
                out.append((w, h, port, workers_per_host))
        return out

    def remote_url(self, h: int, port: int) -> str:
        return f"http://{self.ips[h]}:{port}"

    # ------------------------------------------------------------------------------------------ processes
    def start(self, name, argv, env=None):
        log = open(self.dir / "logs" / f"{name}.log", "w")
        proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                env={**os.environ, **(env or {})}, cwd=self.dir)
        self.procs.append((name, proc))
        print(f"started {name} (pid {proc.pid}), log {log.name}", flush=True)

    def stop(self, *_):
        for _, proc in self.procs:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
        deadline = time.time() + 30
        for _, proc in self.procs:
            try:
                proc.wait(max(0.1, deadline - time.time()))
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)

    def check(self):
        dead = [(name, proc.returncode) for name, proc in self.procs if proc.poll() is not None]
        if dead:
            raise RuntimeError("; ".join(f"{name} exited with {code}; see {self.dir}/logs/{name}.log"
                                         for name, code in dead))

    def wait(self, what, url, timeout):
        deadline = time.time() + timeout
        while time.time() < deadline:
            self.check()
            try:
                with urllib.request.urlopen(url, timeout=5) as r:
                    if r.status == 200:
                        return
            except OSError:
                pass
            time.sleep(5)
        raise TimeoutError(f"{what} not ready after {timeout} s ({url})")

    # ------------------------------------------------------------------------------------------ engines
    def engine_argv(self, w, nics, node=0):
        """The engine command of worker ``w`` on node ``node`` of its hosts."""
        cfg = self.cfg
        argv = [engine_python(), "-m", "decoupled_engine.launch_server",
                "--model-path", cfg["model"], "--served-model-name", cfg["served_model_name"],
                "--tp-size", str(w.gpus), "--base-gpu-id", str(w.base_gpu),
                "--host", "0.0.0.0", "--port", str(w.port), "--page-size", str(cfg["page_size"]),
                "--disaggregation-mode", "symmetric", "--disaggregation-transfer-backend", "mooncake",
                "--disaggregation-bootstrap-port", str(w.bootstrap_port),
                "--peer-kv-servicer-port", str(w.servicer_port),
                "--disaggregation-late-d-control-port", str(w.late_decode_port),
                "--kv-events-config", json.dumps({"publisher": "zmq", "endpoint": f"tcp://*:{w.events_port}",
                                                  "replay_endpoint": f"tcp://*:{w.replay_port}"}),
                "--enable-metrics", "--enable-cache-report", "--incremental-streaming-output"]
        if w.dp > 1:
            argv += ["--dp-size", str(w.dp), "--enable-dp-attention"]
        if w.nodes > 1:
            # One engine over the worker's hosts; the first serves HTTP for all DP ranks.
            argv += ["--nnodes", str(w.nodes), "--node-rank", str(node),
                     "--dist-init-addr", f"{w.ip}:{w.dist_init_port}"]
        if cfg.get("context_length"):
            argv += ["--context-length", str(cfg["context_length"])]
        if nics:
            argv += ["--disaggregation-ib-device", json.dumps({str(g): n for g, n in nics.items()})]
        if self.planner is not None:
            argv += ["--sched-trace-dir", str(self.dir / "traces" / w.name)]
        extra = self.config_engine_args(w)
        if self.mooncake_l2 is not None:
            mc = self.mooncake_l2
            mc_port = int(mc.get("master_port", MOONCAKE_MASTER_PORT))
            mc_metrics = int(mc.get("metrics_port", MOONCAKE_METRICS_PORT))
            mc_proto = str(mc.get("protocol", "rdma" if nics else "tcp"))
            linker_cfg = {
                "master_server_address": f"{self.head}:{mc_port}",
                "master_metrics_port": mc_metrics,
                "metadata_server": str(mc.get("metadata_server", "P2PHANDSHAKE")),
                "protocol": mc_proto,
                "device_name": json.dumps({str(g): n for g, n in nics.items()}) if nics else "",
                "global_segment_size": 0,
                "check_server": True,
                "whole_batch_load": bool(mc.get("whole_batch_load", True)),
            }
            if "--enable-unified-cache-external-linker" not in extra:
                argv += [
                    "--enable-unified-cache-external-linker",
                    "--unified-cache-external-linker-backend", "mooncake",
                    "--unified-cache-external-linker-config", json.dumps(linker_cfg),
                ]
        if not self.peer_kv(w) and "--disable-peer-kv" not in extra:
            argv.append("--disable-peer-kv")
        if w.nodes > 1:
            # The first host's frontend takes the requests and the per-step outputs of every DP rank on every host.
            # One tokenizer manager (a Python process, the engine's default) saturates there: 7 requests/s for a
            # 24-rank decode worker. Size it by the hosts, two tokenizer workers and one detokenizer worker per host,
            # unless the config sets them.
            given = {arg.split("=", 1)[0] for arg in extra if arg.startswith("--")}
            for option, count in (("--tokenizer-worker-num", 2 * w.nodes), ("--detokenizer-worker-num", w.nodes)):
                if option not in given:
                    argv += [option, str(count)]
        return argv + extra

    def config_engine_args(self, w) -> list:
        """The config's engine flags of every engine, then those of the worker's starting role."""
        role = self.roles.get(w.role) or {}
        return merge_args(list(self.cfg.get("engine_args", [])), list(role.get("engine_args", [])))

    def peer_kv(self, w) -> bool:
        """Whether worker ``w`` runs the peer KV servicer and the peer_kv reader (the engine preset's default).
        A decode worker with DP attention in a static split runs neither: its engine gets --disable-peer-kv and
        the router's map names no servicer of its ranks. It never prefills a P-leg, so it takes no pull, and no
        pull reads the turns it decoded (docs/placement.md); every rank would still do the servicer's work, and
        every step of its ranks waits for the slowest one. Every other worker runs both: one that may prefill (a
        prefill worker, any worker with the planner), a decode worker with decode host return (it serves the KV
        it decoded) and a decode worker without DP attention (a pull from any holder reads it). The config's
        engine flags decide when they give --disable-peer-kv or --enable-peer-kv-servicer."""
        flags = {arg.split("=", 1)[0] for arg in self.config_engine_args(w)}
        if "--disable-peer-kv" in flags:
            return False
        if "--enable-peer-kv-servicer" in flags:
            return True
        host_return = "--symmetric-pd-decode-host-return" in {
            arg.split("=", 1)[0] for arg in self.cfg.get("router_args", [])}
        return w.role == "prefill" or w.dp == 1 or self.planner is not None or host_return

    def engine_env(self, w) -> dict:
        """The variables of every engine, then those of the worker's starting role. A worker with
        remote frontends also takes their tokenizer workers on its first host (over TCP)."""
        role = self.roles.get(w.role) or {}
        env = {k: str(v) for k, v in {**(self.cfg.get("engine_env") or {}), **(role.get("engine_env") or {})}.items()}
        if any(v is w for v, *_ in self.remote):
            env["SGLANG_REMOTE_FRONTENDS"] = "1"
        return env

    def remote_frontend_argv(self, w, nics, port: int, workers_per_host: int) -> list:
        """The command of a remote frontend of ``w``: the worker's engine arguments (its first
        host's, for the same endpoints), with this host's port and tokenizer workers."""
        argv = self.engine_argv(w, nics, 0)
        argv[argv.index("decoupled_engine.launch_server")] = "decoupled_engine.launch_remote_frontend"
        head, tail = argv[:3], argv[3:]
        return head + merge_args(tail, ["--port", str(port), "--tokenizer-worker-num", str(workers_per_host)])

    def kv_instances(self) -> list:
        """One KV-directory instance per worker and DP rank: (instance id, worker, rank, bridge index).
        Without DP attention it is the worker's id 20001 + idx and bridge index idx."""
        return [(20001 + w.idx + 1000 * r, w, r, r * len(self.workers) + w.idx)
                for r in range(max(w.dp for w in self.workers)) for w in self.workers if r < w.dp]

    def kv_worker_map(self) -> list:
        """The router's --kv-worker-map: each KV-directory instance with its worker, its DP rank and that
        rank's peer KV servicer, so the router places, prices and pulls per (worker, DP rank). The ranks of a
        worker without a servicer (``peer_kv``) are listed without one: no pull reads from them.
        With Mooncake Shared L2 enabled, P ranks advertise a virtual pull endpoint so the router credits
        cluster-wide Shared L2 hits across all P ranks without running any Python PeerKVServicer."""
        return [{"id": iid, "url": w.url, "dp_rank": r,
                 **({"servicer": f"{w.rank_ip(r)}:{w.rank_servicer_port(r)}"}
                    if (self.peer_kv(w) or (self.mooncake_l2 is not None and w.role == "prefill"))
                    else {})}
                for iid, w, r, _ in self.kv_instances()]

    def check_ports(self):
        busy = []
        mine = [(port, w.name) for w in self.mine for port in w.ports(self.rank - w.host)]
        mine += [(port, f"remote frontend of {w.name}") for w, h, port, _ in self.remote if h == self.rank]
        if self.rank == 0 and self.mooncake_l2 is not None:
            mc = self.mooncake_l2
            mc_ports = [
                (int(mc.get("master_port", MOONCAKE_MASTER_PORT)), "mooncake_master rpc"),
                (int(mc.get("metrics_port", MOONCAKE_METRICS_PORT)), "mooncake_master metrics"),
            ]
            engine_ports = {p: owner for p, owner in mine}
            for port, owner in mc_ports:
                if port in engine_ports:
                    raise RuntimeError(
                        f"port {port} ({owner}) conflicts with {engine_ports[port]} on head host"
                    )
            mine += mc_ports
        for port, owner in mine:
            with socket.socket() as sock:
                try:
                    sock.bind(("0.0.0.0", port))
                except OSError:
                    busy.append(f"{port} ({owner})")
        if busy:
            raise RuntimeError("ports already in use on this host: " + ", ".join(busy))

    def start_mooncake_l2(self, nics: dict):
        """Start cluster-wide Mooncake Shared L2 master (head) + per-NIC DRAM segments (all nodes)."""
        mc = self.mooncake_l2
        if mc is None:
            return
        mc_port = int(mc.get("master_port", MOONCAKE_MASTER_PORT))
        mc_metrics = int(mc.get("metrics_port", MOONCAKE_METRICS_PORT))
        mc_proto = str(mc.get("protocol", "rdma" if nics else "tcp"))
        seg_gb = float(mc.get("segment_gb_per_node", 640.0))
        if self.rank == 0 and mc.get("head_segment_gb") is not None:
            seg_gb = float(mc["head_segment_gb"])

        if self.rank == 0:
            master_bin = shutil.which("mooncake_master") or "/opt/sglang/bin/mooncake_master"
            client_ttl = int(mc.get("client_ttl", mc.get("client_live_ttl_sec", 600)))
            master_argv = [
                master_bin,
                f"--rpc_port={mc_port}",
                f"--metrics_port={mc_metrics}",
                f"--allocation_strategy={mc.get('allocation_strategy', 'free_ratio_first')}",
                f"--eviction_high_watermark_ratio={mc.get('eviction_high_watermark_ratio', 0.85)}",
                f"--eviction_ratio={mc.get('eviction_ratio', 0.05)}",
                f"--rpc_thread_num={int(mc.get('rpc_thread_num', 64))}",
                f"--client_ttl={client_ttl}",
                f"--default_kv_lease_ttl={mc.get('default_kv_lease_ttl', '60000')}",
            ]
            if mc.get("default_kv_soft_pin_ttl") is not None:
                master_argv.append(
                    f"--default_kv_soft_pin_ttl={mc['default_kv_soft_pin_ttl']}"
                )
            if mc.get("allow_evict_soft_pinned_objects") is not None:
                allow = "true" if mc["allow_evict_soft_pinned_objects"] else "false"
                master_argv.append(f"--allow_evict_soft_pinned_objects={allow}")
            if mc.get("rpc_enable_tcp_no_delay", True):
                master_argv.append("--rpc_enable_tcp_no_delay=true")
            if mc.get("drop_log_memory", True):
                master_argv.append("--drop_log_memory=true")
            dyn_mode = mc.get("dynamic_replication_mode")
            if dyn_mode and dyn_mode != "off":
                master_argv += [
                    f"--dynamic_replication_mode={dyn_mode}",
                    f"--dynamic_replication_max_memory_replicas={int(mc.get('dynamic_replication_max_memory_replicas', 2))}",
                ]
            self.start("mooncake-master", master_argv)
            self.wait("mooncake_master", f"http://127.0.0.1:{mc_metrics}/metrics", 120)

        # Wait for head mooncake_master HTTP server from all nodes before mounting segments.
        if self.rank != 0:
            self.wait("mooncake_master", f"http://{self.head}:{mc_metrics}/metrics", 180)

        # Start one standalone C++ segment daemon per local NIC (or 1 without NICs)
        # so every node (both P and D) contributes NUMA-local DRAM outside engine GILs.
        # On rank 0, ``head_segment_gb`` may be reduced (or 0) to preserve host RAM
        # headroom for mooncake_master + router + indexer + frontend + w0.
        if seg_gb > 0:
            numactl = shutil.which("numactl")
            if nics and bool(mc.get("per_nic_segments", True)):
                nic_items = sorted(nics.items())
            else:
                unique_devs = list(
                    dict.fromkeys(
                        d.strip()
                        for v in (nics or {}).values()
                        for d in v.split(",")
                        if d.strip()
                    )
                )
                nic_items = [(0, ",".join(unique_devs))]
            per_seg_gb = seg_gb / max(1, len(nic_items))
            for g_idx, dev in nic_items:
                argv = [
                    engine_python(), "-m", "evolving_infra.launch.mooncake_segment",
                    "--master", f"{self.head}:{mc_port}",
                    "--host", self.ips[self.rank],
                    "--segment-gb", f"{per_seg_gb:.2f}",
                    "--protocol", mc_proto,
                    "--device", dev,
                    "--metadata-server", str(mc.get("metadata_server", "P2PHANDSHAKE")),
                ]
                numa_node = _cpu_numa_node_for_nic(dev)
                if numactl and numa_node is not None:
                    argv = [numactl, f"--membind={numa_node}", f"--cpunodebind={numa_node}"] + argv
                self.start(
                    f"mooncake-seg-{g_idx}",
                    argv,
                    {
                        "MC_MAX_MR_SIZE": str(4 << 30),
                        "MC_MS_AUTO_DISC": "0",
                        "MOONCAKE_LOCAL_HOSTNAME": self.ips[self.rank],
                    },
                )

        # Wait until at least one segment is visible on mooncake_master so engine warmup succeeds.
        deadline = time.time() + 180
        seg_url = f"http://{self.head}:{mc_metrics}/get_all_segments"
        while time.time() < deadline:
            self.check()
            try:
                with urllib.request.urlopen(seg_url, timeout=5) as r:
                    body = r.read().decode("utf-8", errors="ignore").strip()
                    if body:
                        print(f"host {self.rank}: mooncake_l2 segments active", flush=True)
                        return
            except OSError:
                pass
            time.sleep(2)
        raise TimeoutError(f"mooncake_l2 segments not registered after 180 s ({seg_url})")

    def start_engines(self):
        self.check_ports()
        nics = hardware.nic_map()
        if self.mooncake_l2 is not None:
            self.start_mooncake_l2(nics)
        env = {"SGLANG_HOST_IP": self.ips[self.rank],
               "WITH_NVIDIA_PEERMEM": "1" if hardware.peer_memory() else "0",
               **({"MC_MAX_MR_SIZE": str(4 << 30),
                   "MC_MS_AUTO_DISC": "0",
                   "MOONCAKE_LOCAL_HOSTNAME": self.ips[self.rank]}
                  if self.mooncake_l2 is not None else {})}
        print(f"host {self.rank}: {self.ips[self.rank]}, RDMA {nics or 'none'}, "
              f"peer memory {env['WITH_NVIDIA_PEERMEM']}", flush=True)
        for w in self.mine:
            self.start(f"engine-{w.name}", self.engine_argv(w, nics, self.rank - w.host),
                       {**env, **self.engine_env(w)})
        for w, h, port, workers_per_host in self.remote:
            if h == self.rank:
                # It waits for the worker's first host to serve, then registers with its router.
                self.start(f"frontend-{w.name}", self.remote_frontend_argv(w, nics, port, workers_per_host),
                           {**env, **self.engine_env(w), "SGLANG_REMOTE_FRONTEND_OF": w.url,
                            "SGLANG_REMOTE_FRONTEND_IP": self.ips[self.rank]})
        if self.planner is not None:
            (self.dir / "traces").mkdir(exist_ok=True)
            self.start("trace-server", [sys.executable, "-m", "evolving_infra.planner", "serve-traces",
                                        "--root", str(self.dir / "traces"), "--port", str(TRACE_PORT)])

    # ------------------------------------------------------------------------------------------ head services
    def write(self, name, value):
        path = self.dir / name
        path.write_text(json.dumps(value, indent=1))
        return str(path)

    def indexer_config(self, cpus: int | None = None) -> dict:
        """Build the KV-directory indexer config, scaling threads and query adapters with host CPUs."""
        cfg = self.cfg
        ncpu = (os.cpu_count() or 8) if cpus is None else cpus
        return {
            "model_name": cfg["served_model_name"], "block_size": cfg["page_size"], "eagle": self.eagle,
            "indexer_port": INDEXER_PORT, "query_port": INDEXER_QUERY_PORT,
            "threads": min(16, max(4, ncpu // 8)),
            "query_processes": min(32, max(8, ncpu // 4)),
            # Each worker's event bridge binds OS-assigned loopback ports (router/indexer/services.py).
            "workers": [{"instance_id": iid, "events_endpoint": f"tcp://{w.rank_ip(r)}:{w.events_port + r}",
                         "replay_endpoint": f"tcp://{w.rank_ip(r)}:{w.replay_port + r}"}
                        for iid, w, r, _ in self.kv_instances()],
            **(cfg.get("indexer") or {})}

    def start_services(self):
        cfg, head, ws = self.cfg, self.head, self.workers
        page, model, cid = cfg["page_size"], cfg["model"], "default"
        indexer = self.write("indexer.json", self.indexer_config())
        shutil.rmtree(self.dir / "indexer", ignore_errors=True)
        self.start("indexer", [sys.executable, "-m", "evolving_infra.router.indexer", "--config", indexer,
                               "--output", str(self.dir / "indexer")])
        callback = f"http://{head}:{ROUTER_PORT}/symmetric_pd/events"
        frontend = self.write("frontend.json", {
            "node_id": "t0", "config_id": cid, "model_path": model,
            "tokenize_endpoint": f"{ws[0].url}/tokenize",
            "targets": {f"{w.url}/generate": cid for w in ws},
            "page_size": page, "context_length": cfg.get("context_length") or 1048576, "hash_mode": "dynamo",
            "is_eagle": self.eagle, "cache_salt": None, "callback_targets": [callback],
            "public_url": f"http://{head}:{FRONTEND_PORT}",  # workers fetch uploaded images from here
            **(cfg.get("frontend") or {})})  # e.g. image_config and body limits for image input
        self.start("frontend", [sys.executable, "-m", "evolving_infra.router.frontend", "--config", frontend,
                                "--host", "0.0.0.0", "--port", str(FRONTEND_PORT)])
        prepared = self.write("prepared.json", {
            "callback_url": callback, "max_inflight": 4096,
            "contracts": {cid: {"page_size": page, "is_eagle": self.eagle, "model_path": model,
                                "cache_namespace": None,
                                **({"image_config": cfg["frontend"]["image_config"]}
                                   if (cfg.get("frontend") or {}).get("image_config") else {})}}})
        ready = self.dir / "indexer" / "ready.json"
        for _ in range(120):
            self.check()
            if ready.exists():
                break
            time.sleep(2)
        query = json.loads(ready.read_text())["query_url"]
        argv = ["sgl-router", "--host", "0.0.0.0", "--port", str(ROUTER_PORT),
                "--model-id", cfg["served_model_name"],
                "--tokenizer-path", cfg.get("tokenizer") or f"{model}/tokenizer.json",
                "--policy", "symmetric_pd", "--request-timeout-secs", "3600", "--stale-request-timeout-secs", "3600",
                "--kv-indexer-url", query, "--kv-worker-map", json.dumps(self.kv_worker_map())]
        router_args = list(cfg.get("router_args", []))
        argv += self.router_worker_args(router_args)
        if not self.retention:
            argv.append("--symmetric-pd-no-kv-session-retention")
        env = {"EVOLVING_INFRA_PREPARED_CONFIG": prepared}
        if self.planner is not None:
            token = self.dir / "role-token"
            token.write_text(secrets.token_urlsafe(32))
            token.chmod(0o600)
            argv.append("--symmetric-pd-external-role-control")
            env["EVOLVING_INFRA_ROLE_CONTROL_TOKEN_FILE"] = str(token)
        self.start("router", argv + router_args, env)
        self.wait("router", f"http://127.0.0.1:{ROUTER_PORT}/readyz", 600)
        if self.gateway is not None:
            self.start("gateway", self.gateway_argv())
            self.wait("gateway", f"{self.gateway_url(local=True)}/gateway/stats", 60)
        if self.planner is not None:
            self.start_planner(token)

    def router_worker_args(self, router_args: list) -> list:
        """The router's ``--symmetric-pd-worker`` of every worker. A worker with remote frontends
        takes its requests there, not on its first host: they serve its decode legs, in turn (one
        engine behind several URLs), unless the config chooses the D-leg otherwise."""
        argv = []
        for w in self.workers:
            p = int(w.role == "prefill")
            fronts = [self.remote_url(h, port) for v, h, port, _ in self.remote if v is w]
            for url, (can_p, can_d) in [(u, (0, 1)) for u in fronts] or [(w.url, (p, 1 - p))]:
                argv += ["--symmetric-pd-worker", f"{url},{w.bootstrap_port},{can_p},{can_d}"]
        if self.remote and not any(a.split("=", 1)[0] == "--symmetric-pd-d-select" for a in router_args):
            argv += ["--symmetric-pd-d-select", "round-robin"]
        return argv

    def gateway_argv(self) -> list:
        return ([sys.executable, "-m", "evolving_infra.router.gateway", "--router-url",
                 f"http://127.0.0.1:{ROUTER_PORT}", "--host", self.gateway.get("host", "127.0.0.1"),
                 "--port", str(GATEWAY_PORT)] + ([] if self.retention else ["--no-retention"]))

    def gateway_url(self, local=False) -> str:
        """The gateway's URL; bound to every interface it is reached at the first host's address
        (``local``: at 127.0.0.1)."""
        host = self.gateway.get("host", "127.0.0.1")
        if host == "0.0.0.0":
            host = "127.0.0.1" if local else self.head
        return f"http://{host}:{GATEWAY_PORT}"

    def start_planner(self, token):
        args = dict(self.planner)
        args.update(
            router_url=f"http://127.0.0.1:{ROUTER_PORT}", role_control_token_file=str(token),
            run_dir=str(self.dir / "planner"), scratch_dir=str(self.dir / "planner-scratch"),
            hosts=[{"index": h, "ip": ip} for h, ip in enumerate(self.ips)],
            workers=[{"node": f"node{w.idx}", "idx": w.idx, "name": w.name, "host": w.host, "ip": w.ip,
                      "url": w.url, "trace_url": f"http://{w.ip}:{TRACE_PORT}", "initial_role": w.role}
                     for w in self.workers])
        self.start("planner", [sys.executable, "-m", "evolving_infra.planner", "control",
                               "--config", self.write("planner.json", args)])

    # ------------------------------------------------------------------------------------------ run
    def run(self):
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
        try:
            self.start_engines()
            if self.rank == 0:
                for w in self.workers:
                    self.wait(f"engine {w.name}", f"{w.url}/health", 3600)
                for w, h, port, _ in self.remote:
                    self.wait(f"remote frontend of {w.name} on host {h}", f"{self.remote_url(h, port)}/health", 900)
                self.start_services()
                print(f"ready: http://{self.head}:{ROUTER_PORT}/v1 ({len(self.workers)} workers, "
                      f"{sum(w.role == 'prefill' for w in self.workers)}P"
                      f"{sum(w.role == 'decode' for w in self.workers)}D)", flush=True)
                self.write("stack.json", {  # what a client needs; benchmarks/replay/run_trie.py stack=<this dir>
                    "router_url": f"http://{self.head}:{ROUTER_PORT}",
                    # for clients without agent identities; only with a `gateway` section
                    **({"gateway_url": self.gateway_url()} if self.gateway is not None else {}),
                    "tokenizer_url": f"http://{self.head}:{FRONTEND_PORT}",
                    "model": self.cfg["served_model_name"], "model_path": self.cfg["model"],
                    "page_size": self.cfg["page_size"], "config_id": "default", "retention": self.retention,
                    "gpus": sum(w.gpus for w in self.workers), "workers": len(self.workers),
                    "prefill_workers": sum(w.role == "prefill" for w in self.workers)})
                (self.dir / "READY").write_text(f"http://{self.head}:{ROUTER_PORT}\n")
            while True:
                self.check()
                time.sleep(5)
        finally:
            self.stop()
