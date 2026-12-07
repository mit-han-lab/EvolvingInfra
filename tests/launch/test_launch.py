# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""The launcher's layout, NIC detection and generated commands (no GPUs needed)."""
import json
from pathlib import Path

import pytest

from evolving_infra.launch import hardware, serve
from evolving_infra.launch.__main__ import config, parse
from evolving_infra.launch.layout import workers

TOPO = """\
\x1b[4m\tGPU0\tGPU1\tGPU2\tGPU3\tNIC0\tNIC1\tNIC2\tNIC3\tCPU Affinity\tNUMA Affinity
GPU0\t X \tNV18\tNV18\tNV18\tNODE\tNODE\tSYS\tSYS\t0-71\t0
GPU1\tNV18\t X \tNV18\tNV18\tNODE\tNODE\tSYS\tSYS\t0-71\t0
GPU2\tNV18\tNV18\t X \tNV18\tSYS\tSYS\tNODE\tNODE\t72-143\t1
GPU3\tNV18\tNV18\tNV18\t X \tSYS\tSYS\tNODE\tNODE\t72-143\t1
NIC0\tNODE\tNODE\tSYS\tSYS\t X \tPIX\tSYS\tSYS
NIC1\tNODE\tNODE\tSYS\tSYS\tPIX\t X \tSYS\tSYS

Legend:

NIC Legend:

  NIC0: mlx5_0
  NIC1: mlx5_1
  NIC2: mlx5_2
  NIC3: mlx5_3
"""
NICS = ["mlx5_0", "mlx5_1", "mlx5_2", "mlx5_3"]


def test_each_gpu_gets_its_closest_nics():
    assert hardware.parse_topology(TOPO, NICS) == {
        0: ["mlx5_0", "mlx5_1"], 1: ["mlx5_0", "mlx5_1"], 2: ["mlx5_2", "mlx5_3"], 3: ["mlx5_2", "mlx5_3"]}
    assert hardware.parse_topology(TOPO, ["mlx5_2"])[0] == ["mlx5_2"], "only active NICs"


def test_active_nics_prefer_infiniband(tmp_path):
    for dev, link, state in [("mlx5_0", "InfiniBand", "4: ACTIVE"), ("mlx5_1", "InfiniBand", "1: DOWN"),
                             ("mlx5_bond_0", "Ethernet", "4: ACTIVE")]:
        port = tmp_path / dev / "ports" / "1"
        port.mkdir(parents=True)
        (port / "state").write_text(state)
        (port / "link_layer").write_text(link)
    assert hardware.active_nics(tmp_path) == ["mlx5_0"]


def test_layout():
    one = workers(["10.0.0.1"], 8, 4, 1)
    assert [(w.role, w.base_gpu, w.port, w.servicer_port, w.bootstrap_port) for w in one] == [
        ("prefill", 0, 30000, 18100, 8998), ("decode", 4, 31000, 19100, 9998)]
    assert len(set(one[0].ports()) | set(one[1].ports())) == len(one[0].ports()) + len(one[1].ports())
    nine = workers([f"10.0.0.{i}" for i in range(9)], 4, 4, 6)
    assert [w.role for w in nine].count("prefill") == 6 and {w.port for w in nine} == {30000}
    with pytest.raises(ValueError):
        workers(["10.0.0.1"], 4, 4, 1)  # one worker


def test_layout_with_decode_workers_over_several_hosts():
    ips = [f"10.0.0.{i}" for i in range(12)]
    out = workers(ips, 4, 4, 6, dp_attention=True, hosts={"decode": 6})
    assert [(w.role, w.host, w.gpus, w.dp, w.nodes) for w in out] == (
        [("prefill", h, 4, 4, 1) for h in range(6)] + [("decode", 6, 24, 24, 6)])
    d = out[-1]
    assert d.ips == tuple(ips[6:]) and d.base_gpu == 0 and d.port == 30000
    assert [d.rank_ip(r) for r in (0, 3, 4, 23)] == [ips[6], ips[6], ips[7], ips[11]]
    # Two 3-host decode workers on the same hosts.
    assert [(w.host, w.nodes) for w in workers(ips, 4, 4, 6, True, {"decode": 3})[6:]] == [(6, 3), (9, 3)]
    with pytest.raises(ValueError):
        workers(ips[:11], 4, 4, 6, True, {"decode": 6})  # 5 hosts left for a 6-host worker
    with pytest.raises(ValueError):
        workers(ips[:3], 4, 2, 1, True, {"decode": 2})  # host 0 half used by the prefill worker
    with pytest.raises(ValueError):
        workers(ips, 4, 4, 6, False, {"decode": 6})  # needs DP attention
    with pytest.raises(ValueError):  # DP8 prefill ranks cannot reach a decode worker with 4 ranks on its first host
        workers(ips, 4, 4, 2, True, {"prefill": 2, "decode": 3})


def test_each_node_of_a_worker_binds_the_ports_of_its_own_ranks():
    d = workers([f"10.0.0.{i}" for i in range(4)], 4, 4, 1, True, {"decode": 3})[1]
    nodes = [set(d.ports(n)) for n in range(3)]
    assert all(30000 in ports for ports in nodes), "the first host serves HTTP; the others answer health"
    assert set(range(30233, 30249)) <= nodes[0] and not set(range(30233, 30249)) & (nodes[1] | nodes[2])
    # DP rank r publishes on events_port + r and replays on events_port + 12 + r, on node r // 4.
    assert {5557 + r for r in range(4, 8)} | {5569 + r for r in range(4, 8)} <= nodes[1]
    assert not {5557 + r for r in range(4, 8)} & (nodes[0] | nodes[2])
    # TP rank r's pull-plane channels: bootstrap_port + 2r and + 2r + 1.
    assert {8998 + 2 * r + c for r in range(8, 12) for c in (0, 1)} <= nodes[2]
    one = workers(["10.0.0.1"], 8, 4, 1, True)[1]
    assert sorted(one.ports()) == sorted([31000, 22776] + list(range(5567, 5575)) + list(range(9998, 10006))
                                         + list(range(19100, 19104)))


@pytest.fixture
def stack(monkeypatch, tmp_path):
    monkeypatch.setattr(hardware, "gpu_count", lambda: 4)
    monkeypatch.setattr(hardware, "address", lambda host: f"10.0.0.{ord(host) - ord('a') + 1}")

    def make(argv, hosts=("a",), rank=0):
        return serve.Stack(config(parse(["serve", *argv])), list(hosts), rank, tmp_path)
    return make


def test_one_host_splits_its_gpus_into_one_p_and_one_d(stack):
    s = stack(["--model-path", "/models/GLM-5.2-NVFP4"])
    assert [(w.gpus, w.role) for w in s.workers] == [(2, "prefill"), (2, "decode")]
    argv = s.engine_argv(s.workers[1], {0: "mlx5_0", 2: "mlx5_2"})
    assert argv[argv.index("--base-gpu-id") + 1] == "2" and argv[argv.index("--tp-size") + 1] == "2"
    assert json.loads(argv[argv.index("--disaggregation-ib-device") + 1]) == {"0": "mlx5_0", "2": "mlx5_2"}
    assert "--sched-trace-dir" not in argv and argv[-1] == "--trust-remote-code"


def test_config_and_planner(stack):
    assert stack(["--config", "examples/gb300/glm52.yaml"]).planner is None, "off without --planner"
    s = stack(["--config", "examples/gb300/glm52.yaml", "--planner"], hosts=("a", "b"), rank=1)
    assert [(w.ip, w.gpus, w.role) for w in s.workers] == [("10.0.0.1", 4, "prefill"), ("10.0.0.2", 4, "decode")]
    assert s.eagle and s.planner == {"prefill_shape_prior": "glm52-gb300-tp4", "cold_start_max_wait_secs": 1}
    assert [w.name for w in s.mine] == ["w1"]
    argv = s.engine_argv(s.mine[0], {})
    assert "--speculative-algorithm=EAGLE" in argv and "--sched-trace-dir" in argv
    assert argv[argv.index("--context-length") + 1] == "1048576"


def test_the_gateway_runs_only_with_a_gateway_section(stack, tmp_path):
    assert stack(["--config", "examples/gb300/glm52-1node.yaml"]).gateway is None, "off without a section"
    s = stack(["--config", "examples/agents/glm52-1node.yaml"])
    argv = s.gateway_argv()
    assert argv[argv.index("--host") + 1] == "0.0.0.0" and s.gateway_url() == "http://10.0.0.1:30800"
    (tmp_path / "local.yaml").write_text("model: /m\ngateway: {}\n")
    s = stack(["--config", str(tmp_path / "local.yaml")])
    argv = s.gateway_argv()
    assert argv[argv.index("--host") + 1] == "127.0.0.1" and s.gateway_url() == "http://127.0.0.1:30800"


def test_own_index(monkeypatch):
    monkeypatch.setattr(hardware.socket, "gethostname", lambda: "rack02-node07")
    monkeypatch.setattr(hardware.socket, "getfqdn", lambda: "rack02-node07.cluster")
    assert hardware.own_index(["rack01-node03", "rack02-node07"]) == 1
    assert hardware.own_index(["rack01-node03.cluster", "rack02-node07.cluster"]) == 1


def test_one_node_config_replaces_flags_of_its_base(stack):
    s = stack(["--config", "examples/gb300/glm52-1node.yaml"])
    args = s.cfg["engine_args"]
    assert "--mem-fraction-static=0.92" in args and "--mem-fraction-static=0.80" not in args
    assert "--speculative-algorithm=EAGLE" in args and s.cfg["model"] == "/models/GLM-5.2-NVFP4"
    assert [(w.gpus, w.role) for w in s.workers] == [(2, "prefill"), (2, "decode")]


def test_h200_config_has_two_tp4_workers_per_node_without_eagle_or_retention(stack, monkeypatch):
    monkeypatch.setattr(hardware, "gpu_count", lambda: 8)
    s = stack(["--config", "examples/h200/dsv4-flash.yaml"], hosts=("a", "b"))
    assert [(w.ip, w.gpus, w.base_gpu) for w in s.workers] == [
        ("10.0.0.1", 4, 0), ("10.0.0.1", 4, 4), ("10.0.0.2", 4, 0), ("10.0.0.2", 4, 4)]
    assert len({(w.ip, p) for w in s.workers for p in w.ports()}) == sum(len(w.ports()) for w in s.workers)
    assert not s.eagle, "DSPARK is not EAGLE: the KV directory hashes plain token pages"
    assert not s.retention and s.cfg["page_size"] == 256
    assert stack(["--config", "examples/gb300/glm52.yaml"]).retention


def test_kimi_config_passes_its_tokenizer_environment_and_image_layout(stack, tmp_path):
    s = stack(["--config", "examples/gb300/kimi-k26.yaml"], hosts=("a", "b"))
    assert s.eagle and s.retention and s.cfg["tokenizer"].endswith("tokenizer.json")
    assert s.cfg["engine_env"]["SGLANG_PREFILL_STATE_PUSH_PORT"] == 26648
    assert s.cfg["frontend"]["image_config"]["layout_type"] == "kimi_k25"
    args = s.cfg["router_args"]
    assert "--forecast-push-port=26648" in args
    assert not any(a.startswith("--prefill-wait") for a in args), "the forecast wait is the default"
    files = [a.split("=", 1)[1] for a in args if "forecast/" in a]
    assert len(files) == 1 and all(f.startswith("/") and Path(f).is_file() for f in files), "full paths"


def test_paper_configs_pin_the_token_wait_without_the_global_queue():
    for path in ("examples/gb300/glm52.yaml", "examples/gb300/glm52-1node.yaml", "examples/h200/dsv4-flash.yaml",
                 "examples/agents/dsv4-flash.yaml", "examples/agents/glm52-1node.yaml",
                 "examples/gb300/v41-flash-6p6d-ep4.yaml", "examples/gb300/v41-flash-6p1d-ep24.yaml",
                 "examples/gb300/v41-flash-7p1d-ep20.yaml", "examples/gb300/v41-flash-5p1d-ep28.yaml"):
        args = config(parse(["serve", "--config", path]))["router_args"]
        assert "--prefill-wait=tokens" in args and "--global-queue=false" in args, path


def test_v41_configs_place_per_dp_rank_with_the_cost_function():
    # The preset picks the cost function when the worker map names servicers, which it does per DP rank;
    # no P selection is pinned, and the copy price and the rate are measured. The router refuses to start
    # with a flag of the hold queue or the cache-first rule beside the cost function (cli.rs check_cost_function).
    refused = ("--symmetric-pd-p-select", "--symmetric-pd-max-queue-wait-ms", "--symmetric-pd-max-uncached-tokens",
               "--symmetric-pd-decision-replay", "--symmetric-pd-cache-threshold", "--symmetric-pd-balance-")
    for path in ("examples/gb300/v41-flash-6p6d-ep4.yaml", "examples/gb300/v41-flash-6p1d-ep24.yaml",
                 "examples/gb300/v41-flash-7p1d-ep20.yaml", "examples/gb300/v41-flash-5p1d-ep28.yaml"):
        args = config(parse(["serve", "--config", path]))["router_args"]
        assert not [a for a in args if a.startswith(refused)], path
        assert "--copy-price=auto" in args and "--prefill-rate-tokens-per-s=auto" in args, path


def test_dp_attention_workers_publish_kv_events_per_rank(stack, tmp_path):
    (tmp_path / "dp.yaml").write_text("model: /m\npage_size: 256\ngpus_per_worker: 4\ndp_attention: true\n")
    s = stack(["--config", str(tmp_path / "dp.yaml")], hosts=("a", "b"))
    w = s.workers[0]
    assert (w.dp, w.events_port, w.replay_port) == (4, 5557, 5561)
    assert len(set(w.ports())) == len(w.ports()) and set(range(5557, 5565)) <= set(w.ports())
    argv = s.engine_argv(w, {})
    assert argv[argv.index("--dp-size") + 1] == "4" and "--enable-dp-attention" in argv
    events = json.loads(argv[argv.index("--kv-events-config") + 1])
    assert (events["endpoint"], events["replay_endpoint"]) == ("tcp://*:5557", "tcp://*:5561")
    # One KV-directory instance per worker and DP rank, every one mapped to its worker.
    instances = s.kv_instances()
    assert len(instances) == 8 and len({i for i, *_ in instances}) == 8 and len({k for *_, k in instances}) == 8
    assert sorted(r for _, x, r, _ in instances if x is w) == [0, 1, 2, 3]
    # Without DP attention each worker keeps one instance, id 20001 + idx, and one replay port.
    plain = stack(["--config", "examples/gb300/glm52.yaml"], hosts=("a", "b"))
    assert [(i, k) for i, _, _, k in plain.kv_instances()] == [(20001, 0), (20002, 1)]
    assert plain.workers[0].replay_port == plain.workers[0].events_port + 1


def test_the_worker_map_names_each_dp_rank_and_its_own_servicer(stack, tmp_path):
    # Two one-host DP4 prefill workers and a DP8 decode worker over two hosts.
    (tmp_path / "dp.yaml").write_text(
        "model: /m\npage_size: 256\ngpus_per_worker: 4\ndp_attention: true\nprefill_workers: 2\n"
        "roles:\n  decode: {hosts_per_worker: 2}\n")
    s = stack(["--config", str(tmp_path / "dp.yaml")], hosts=tuple("abcd"))
    entries = s.kv_worker_map()
    assert len(entries) == 16 and len({e["id"] for e in entries}) == 16
    # Every (prefill worker, DP rank) has its own servicer address: the one its rank binds (servicer port + TP rank).
    assert len({e["servicer"] for e in entries if "servicer" in e}) == 8
    p0 = sorted((e["dp_rank"], e["servicer"]) for e in entries if e["url"] == s.workers[0].url)
    assert p0 == [(r, f"10.0.0.1:{18100 + r}") for r in range(4)]
    # This static split's decode worker runs no servicer (Stack.peer_kv): its ranks are mapped without one.
    d = s.workers[-1]
    assert sorted(e["dp_rank"] for e in entries if e["url"] == d.url and "servicer" not in e) == list(range(8))
    # With decode host return it serves the KV it decoded: each rank's own servicer, on the rank's host.
    (tmp_path / "ret.yaml").write_text(
        (tmp_path / "dp.yaml").read_text() + "router_args: [--symmetric-pd-decode-host-return]\n")
    s = stack(["--config", str(tmp_path / "ret.yaml")], hosts=tuple("abcd"))
    d = s.workers[-1]
    dmap = {e["dp_rank"]: e["servicer"] for e in s.kv_worker_map() if e["url"] == d.url}
    assert dmap[3] == "10.0.0.3:18103" and dmap[4] == "10.0.0.4:18104" and dmap[7] == "10.0.0.4:18107"
    # Each node of the decode worker reserves the servicer ports its ranks bind.
    for node in range(d.nodes):
        host = d.ips[node]
        own = {int(addr.rsplit(":", 1)[1]) for addr in dmap.values() if addr.startswith(host + ":")}
        assert own and own <= set(d.ports(node))
    # Without DP attention: one entry per worker, rank 0, the worker's servicer port.
    plain = stack(["--config", "examples/gb300/glm52.yaml"], hosts=("a", "b"))
    assert plain.kv_worker_map() == [
        {"id": 20001, "url": "http://10.0.0.1:30000", "dp_rank": 0, "servicer": "10.0.0.1:18100"},
        {"id": 20002, "url": "http://10.0.0.2:30000", "dp_rank": 0, "servicer": "10.0.0.2:18100"}]


def test_a_static_dp_decode_worker_runs_no_peer_kv(stack, tmp_path):
    # Stage B: the EP24 decode worker never prefills a P-leg and no pull reads it, so its engine gets
    # --disable-peer-kv (no servicer and no reader on any of its 24 ranks); the prefill workers keep both.
    s = stack(["--config", "examples/gb300/v41-flash-6p1d-ep24.yaml"], hosts=tuple("abcdefghijkl"))
    d = s.workers[-1]
    assert not s.peer_kv(d) and all(s.peer_kv(w) for w in s.workers[:-1])
    assert all("--disable-peer-kv" in s.engine_argv(d, {}, node) for node in range(d.nodes))
    assert not any("--disable-peer-kv" in s.engine_argv(w, {}) for w in s.workers[:-1])
    # Without DP attention a decode worker keeps both: a pull from any holder reads it.
    plain = stack(["--config", "examples/gb300/glm52.yaml"], hosts=("a", "b"))
    assert all(plain.peer_kv(w) and "--disable-peer-kv" not in plain.engine_argv(w, {}) for w in plain.workers)
    # With the planner any worker may become a prefill worker; the config's own flags decide when given.
    (tmp_path / "dp.yaml").write_text("model: /m\npage_size: 256\ngpus_per_worker: 4\ndp_attention: true\n")
    s = stack(["--config", str(tmp_path / "dp.yaml")], hosts=("a", "b"))
    assert not s.peer_kv(s.workers[1]) and "--disable-peer-kv" in s.engine_argv(s.workers[1], {})
    s = stack(["--config", str(tmp_path / "dp.yaml"), "--planner"], hosts=("a", "b"))
    assert s.peer_kv(s.workers[1]) and "--disable-peer-kv" not in s.engine_argv(s.workers[1], {})
    (tmp_path / "srv.yaml").write_text(
        "base: dp.yaml\nroles:\n  decode: {engine_args: [--enable-peer-kv-servicer]}\n")
    s = stack(["--config", str(tmp_path / "srv.yaml")], hosts=("a", "b"))
    assert s.peer_kv(s.workers[1]) and "--disable-peer-kv" not in s.engine_argv(s.workers[1], {})
    (tmp_path / "off.yaml").write_text("base: dp.yaml\nroles:\n  prefill: {engine_args: [--disable-peer-kv]}\n")
    s = stack(["--config", str(tmp_path / "off.yaml")], hosts=("a", "b"))
    argv = s.engine_argv(s.workers[0], {})
    assert not s.peer_kv(s.workers[0]) and argv.count("--disable-peer-kv") == 1
    assert all("servicer" not in e for e in s.kv_worker_map())


def test_roles_give_each_starting_role_its_engine_settings(stack, tmp_path):
    (tmp_path / "r.yaml").write_text(
        "model: /m\ngpus_per_worker: 4\nengine_args: [--trust-remote-code, --max-running-requests=256]\n"
        "engine_env: {A: 1, B: 1}\nroles:\n  prefill: {engine_args: [--chunked-prefill-size=131072]}\n"
        "  decode: {engine_args: [--max-running-requests, '512'], engine_env: {B: 2}}\n")
    s = stack(["--config", str(tmp_path / "r.yaml")], hosts=("a", "b"))
    p, d = s.workers
    pa, da = s.engine_argv(p, {}), s.engine_argv(d, {})
    assert "--chunked-prefill-size=131072" in pa and "--max-running-requests=256" in pa
    assert da[da.index("--max-running-requests") + 1] == "512" and "--max-running-requests=256" not in da
    assert s.engine_env(p) == {"A": "1", "B": "1"} and s.engine_env(d) == {"A": "1", "B": "2"}
    with pytest.raises(SystemExit):
        stack(["--config", str(tmp_path / "r.yaml"), "--planner"])


def test_a_child_config_merges_the_roles_of_its_base(tmp_path):
    from evolving_infra.launch.__main__ import load
    (tmp_path / "base.yaml").write_text(
        "model: /m\nroles:\n  prefill: {engine_args: [--a=1, --b=1], engine_env: {X: 1}}\n"
        "  decode: {engine_args: [--d=1]}\n")
    (tmp_path / "top.yaml").write_text("base: base.yaml\nroles:\n  prefill: {engine_args: [--b=2], engine_env: {Y: 2}}\n")
    roles = load(tmp_path / "top.yaml")["roles"]
    assert roles["prefill"] == {"engine_args": ["--a=1", "--b=2"], "engine_env": {"X": 1, "Y": 2}}
    assert roles["decode"] == {"engine_args": ["--d=1"]}


def test_v41_6p6d_config_is_a_static_dp4_split(stack):
    # Two hosts here: one prefill worker instead of six.
    s = stack(["--config", "examples/gb300/v41-flash-6p6d-ep4.yaml", "--prefill-workers", "1"], hosts=("a", "b"))
    assert s.cfg["dp_attention"] and not s.retention and s.cfg["page_size"] == 256
    assert s.cfg["engine_env"]["SGLANG_V41_DECODE_TOKEN_BLACKLIST"] == 1
    assert s.cfg["engine_env"]["SGLANG_OPT_DSV41_BLOCKWISE_REJECTION"] == 1
    assert s.cfg["engine_env"]["SGLANG_OPT_DSV41_MERGE_INDEX_Q"] == 1
    assert s.cfg["engine_env"]["SGLANG_OPT_DSV41_MERGE_INDEX_WEIGHTS"] == 1
    assert s.cfg["engine_env"]["SGLANG_OPT_DSV41_DSPARK_MHC_FUSIONS"] == 1
    assert s.cfg["engine_env"]["SGLANG_OPT_DSV41_WQ_B_DEEPGEMM"] == 1
    assert "--pd-late-decode=off" in s.cfg["router_args"]
    assert "--kv-indexer-timeout-ms=1000" in s.cfg["router_args"]
    assert "--kv-indexer-timeout-ms-per-100k-tokens=100" in s.cfg["router_args"]
    ix_gb300 = s.indexer_config(cpus=144)
    assert ix_gb300["threads"] == 16 and ix_gb300["query_processes"] == 32
    ix_small = s.indexer_config(cpus=8)
    assert ix_small["threads"] == 4 and ix_small["query_processes"] == 8
    p, d = (s.engine_argv(w, {}) for w in s.workers)
    assert "--ep-num-redundant-experts=16" in p and "--eplb-rebalance-num-iterations=1000" in p
    assert "--ep-num-redundant-experts=4" in d and "--eplb-rebalance-num-iterations=10000" in d
    # Prefill steps up to 16,384 tokens per rank replay breakable graphs; decode caps SWA tails explicitly
    # at 5450 per rank to match its compact 3,072-token MegaMoE chunk size without shrinking FULL KV.
    assert "--swa-prefix-tails-from-pool" in p and "--swa-prefix-tails=7000" not in p
    assert "--swa-prefix-tails=5450" in d and "--chunked-prefill-size=12288" in d
    assert "--cuda-graph-backend-prefill=breakable" in p and "--cuda-graph-max-bs-prefill=16384" in p
    assert not any(a.startswith("--cuda-graph-backend-prefill") or a.startswith("--cuda-graph-max-bs-prefill")
                   for a in d)
    # Every prefill step fits those graphs: the DP ranks step together, so one rank's eager chunk would hold the
    # prompts of the other ranks for its whole step.
    value = lambda argv, name: int([a.split("=", 1)[1] for a in argv if a.startswith(name + "=")][-1])  # noqa: E731
    per_rank_chunk = value(p, "--chunked-prefill-size") // int(p[p.index("--dp-size") + 1])
    assert per_rank_chunk <= value(p, "--cuda-graph-max-bs-prefill")
    assert "--dp-size" in p and "--enable-dp-attention" in d
    assert all("--enable-request-time-stats-logging" in argv and "--speculative-algorithm=DSPARK" in argv
               for argv in (p, d))
    assert all("--enable-dp-attention-local-control-broadcast" in argv for argv in (p, d))
    prefill_env, decode_env = (s.engine_env(w) for w in s.workers)
    # Shared lossless kernel & host-path speedups enabled on both prefill and decode.
    for env in (prefill_env, decode_env):
        assert env["SGLANG_OPT_DEEPGEMM_COMPILED_DIMS_NK"] == "1"
        assert env["SGLANG_OPT_DSV41_ENGRAM_PERSISTENT_SMS"] == "32"
        assert env["SGLANG_OPT_DSV41_MHC_SINGLE_PASS_TF32"] == "1"
        assert env["SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH"] == "1"
        assert env["SGLANG_OPT_FAST_PULL_READ_PLAN"] == "1"
        assert env["SGLANG_OPT_FAST_OUTPUT_STREAMER"] == "1"
    # Both roles use unpaced Copy-Engine staged batch DMA for all DSv4 pool sizes (0 SMs during D2H).
    for env in (prefill_env, decode_env):
        assert env["SGLANG_HICACHE_WRITE_BACK_SM_COPY"] == "0"
        assert env["SGLANG_OPT_HICACHE_STAGED_BATCH_ALL_SIZES"] == "1"
        assert env["SGLANG_OPT_HICACHE_STAGED_PAGE_CHUNK"] == "256"
        assert env["SGLANG_OPT_HICACHE_ASYNC_WRITE_SUBMIT"] == "1"
        assert env["SGLANG_HICACHE_WRITE_PACE_BYTES"] == "0"
    tpot_parity_flags = (
        "SGLANG_OPT_DSV41_DECODE_GRAPH_HYGIENE",
        "SGLANG_OPT_DSV41_DSPARK_MEGA_ATTN",
        "SGLANG_OPT_DSV41_INDEXER_BF16_CLEANUP",
        "SGLANG_OPT_DSV41_MHC_COMBINE_NORM_ALL_M",
        "SGLANG_OPT_DSV41_DP_SAMPLING_ACCEPT_GRAPH",
        "SGLANG_OPT_DSV41_DECODE_ENGRAM_PREFETCH",
        "SGLANG_OPT_DP_LOCAL_DECODE_GRAPH_BUCKETING",
        "SGLANG_OPT_DECODE_NODE_REDUNDANT_ROW_REWRITE",
        "SGLANG_OPT_DEEPGEMM_MEGA_MOE_DECODE_TILES",
        "SGLANG_OPT_DSV41_DECODE_ALL_M_DEEPGEMM",
        "SGLANG_OPT_DSV41_HIGH_M_DEEPGEMM",
        "SGLANG_SYMMETRIC_SKIP_D_ROLE_KV_EVENTS",
    )
    assert all(decode_env[k] == "1" for k in tpot_parity_flags)
    assert decode_env["SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK"] == "3072"
    assert decode_env["SGLANG_OPT_DSV41_FINE_DECODE_BS_STEP"] == "4"
    assert decode_env["SGLANG_OPT_FINISH_RELEASE_MAX_PER_PASS"] == "1"
    assert decode_env["SGLANG_OPT_HICACHE_LOAD_BLOCK_QUOTA"] == "4"
    assert decode_env["SGLANG_OPT_LOCKSTEP_GC_INTERVAL"] == "500"
    assert prefill_env["SGLANG_OPT_LOCKSTEP_GC_INTERVAL"] == "500"
    assert not any(k in prefill_env for k in tpot_parity_flags)
    assert prefill_env["SGLANG_SYMMETRIC_PUBLISH_ASYNC_READBACK"] == "1"
    assert prefill_env["SGLANG_OPT_PUBLISH_READBACK_CACHE_GEN"] == "1"
    assert "SGLANG_SYMMETRIC_PUBLISH_ASYNC_READBACK" not in decode_env
    assert "SGLANG_OPT_PUBLISH_READBACK_CACHE_GEN" not in decode_env
    # A long prompt's chunks share each pass with the waiting prompts that fit; only prefill workers chunk prompts.
    assert prefill_env["SGLANG_PREFILL_CHUNK_SHARE"] == "0.5"
    assert prefill_env["SGLANG_OPT_PREFILL_CHUNK_SHARE_FAST_SKIP"] == "1"
    assert "SGLANG_PREFILL_CHUNK_SHARE" not in decode_env
    assert "SGLANG_OPT_PREFILL_CHUNK_SHARE_FAST_SKIP" not in decode_env
    # A chunked prompt is passed by at most a tenth of its own uncached tokens.
    assert prefill_env["SGLANG_PREFILL_CHUNK_SHARE_ALLOWANCE"] == "0.1"
    assert "SGLANG_PREFILL_CHUNK_SHARE_ALLOWANCE" not in decode_env
    # A peer pull's host pages are bound when the prefill engine takes the P-leg: the role that pulls.
    assert prefill_env["SGLANG_PEER_PULL_ALLOC_AT_ISSUE"] == "1"
    assert "SGLANG_PEER_PULL_ALLOC_AT_ISSUE" not in decode_env
    assert decode_env["SGLANG_DP_SYNC_AHEAD"] == "1"
    assert "SGLANG_DP_SYNC_AHEAD" not in prefill_env
    assert decode_env["SGLANG_DP_SYNC_AHEAD_TRANSPORT"] == "star"
    assert "SGLANG_DP_SYNC_AHEAD_TRANSPORT" not in prefill_env
    assert decode_env["SGLANG_SYMMETRIC_IMPORT_HEADROOM_TOKENS"] == "1048576"
    assert decode_env["SGLANG_SYMMETRIC_IMPORT_HEADROOM_SWA_TOKENS"] == "32768"
    assert decode_env["SGLANG_SYMMETRIC_IMPORT_HEADROOM_BUDGET_MS"] == "0.5"
    assert decode_env["SGLANG_SYMMETRIC_IMPORT_ADMITS_PER_PASS"] == "1"
    assert not any(k.startswith("SGLANG_SYMMETRIC_IMPORT_") for k in prefill_env)
    assert prefill_env["SGLANG_HICACHE_HOST_HEADROOM_TOKENS"] == "1048576"
    assert decode_env["SGLANG_HICACHE_HOST_HEADROOM_TOKENS"] == "2097152"
    assert decode_env["SGLANG_HICACHE_HOST_HEADROOM_TOKENS_PER_PASS"] == "262144"
    # Prefill defers export release into the same step's GPU forward shadow with FLUSH_SLACK_MAX_HOLD=0
    # and an 8M-token cap so every release drains immediately (0% prefix-hit loss); decode holds up to 8 flushes.
    assert prefill_env["SGLANG_OPT_DEFER_EXPORT_RELEASE"] == "1"
    assert prefill_env["SGLANG_FINISH_RELEASE_TOKENS_PER_PASS"] == "8388608"
    assert prefill_env["SGLANG_FLUSH_SLACK_MAX_HOLD"] == "0"
    assert decode_env["SGLANG_FINISH_RELEASE_TOKENS_PER_PASS"] == "131072"
    assert decode_env["SGLANG_FLUSH_SLACK_MAX_HOLD"] == "8"
    assert "SGLANG_OPT_DEFER_EXPORT_RELEASE" not in decode_env
    # DSpark's draft-to-verify glue switches: decode steps only.
    dspark_glue = ("SGLANG_OPT_DSV41_TARGET_VERIFY_METADATA_GLUE", "SGLANG_OPT_SKIP_GLUED_REPLAY_VIEW",
                   "SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE", "SGLANG_OPT_DSV41_DSPARK_MID_FOLD",
                   "SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS")
    assert all(decode_env[k] == "1" for k in dspark_glue)
    assert not any(k in prefill_env for k in dspark_glue)
    # The decode graphs drop DeepGEMM mega mHC's split-barrier memsets.
    assert decode_env["SGLANG_OPT_DROP_MEGA_MHC_BARRIER_MEMSETS"] == "1"
    assert "SGLANG_OPT_DROP_MEGA_MHC_BARRIER_MEMSETS" not in prefill_env
    with pytest.raises(SystemExit):
        stack(["--config", "examples/gb300/v41-flash-6p6d-ep4.yaml", "--planner"])


def test_a_decode_worker_over_several_hosts_runs_one_engine_per_host(stack, tmp_path):
    (tmp_path / "w.yaml").write_text(
        "model: /m\npage_size: 256\ngpus_per_worker: 4\ndp_attention: true\nprefill_workers: 2\n"
        "roles:\n  decode: {hosts_per_worker: 3, engine_args: [--ep-size=12]}\n")
    s = stack(["--config", str(tmp_path / "w.yaml")], hosts=tuple("abcde"), rank=3)
    d = s.workers[-1]
    assert [(w.role, w.gpus) for w in s.workers] == [("prefill", 4), ("prefill", 4), ("decode", 12)]
    assert s.mine == [d] and d.ips == ("10.0.0.3", "10.0.0.4", "10.0.0.5")
    argv = s.engine_argv(d, {}, 1)
    flag = lambda name: argv[argv.index(name) + 1]  # noqa: E731
    assert (flag("--nnodes"), flag("--node-rank"), flag("--dist-init-addr")) == ("3", "1", "10.0.0.3:30233")
    assert (flag("--tp-size"), flag("--dp-size"), flag("--base-gpu-id")) == ("12", "12", "0")
    assert "--ep-size=12" in argv and "--nnodes" not in s.engine_argv(s.workers[0], {})
    # Its frontend serves every rank of the three hosts: two tokenizer and one detokenizer worker per host.
    assert (flag("--tokenizer-worker-num"), flag("--detokenizer-worker-num")) == ("6", "3")
    assert "--tokenizer-worker-num" not in s.engine_argv(s.workers[0], {})
    (tmp_path / "set.yaml").write_text((tmp_path / "w.yaml").read_text().replace(
        "[--ep-size=12]", "[--ep-size=12, --tokenizer-worker-num=2]"))
    argv = stack(["--config", str(tmp_path / "set.yaml")], hosts=tuple("abcde")).engine_argv(d, {})
    assert "--tokenizer-worker-num=2" in argv and "--tokenizer-worker-num" not in argv
    assert flag("--detokenizer-worker-num") == "3"
    # One KV-directory instance per DP rank, each read from its rank's host.
    hosts = {r: d.rank_ip(r) for _, w, r, _ in s.kv_instances() if w is d}
    assert len(hosts) == 12 and hosts[3] == "10.0.0.3" and hosts[4] == "10.0.0.4" and hosts[11] == "10.0.0.5"
    (tmp_path / "plain.yaml").write_text((tmp_path / "w.yaml").read_text().replace("true", "false"))
    with pytest.raises(SystemExit):  # one engine over several hosts needs DP attention
        stack(["--config", str(tmp_path / "plain.yaml")], hosts=tuple("abcde"))


def test_a_worker_over_several_hosts_takes_its_requests_on_remote_frontends(stack, tmp_path):
    base = ("model: /m\npage_size: 256\ngpus_per_worker: 4\ndp_attention: true\nprefill_workers: 2\n"
            "roles:\n  decode: {hosts_per_worker: 3, engine_args: [--ep-size=12, --tokenizer-worker-num=2],\n"
            "           remote_frontends: {hosts: [1], workers: 5, port: 30500}}\n")
    (tmp_path / "r.yaml").write_text(base)
    s = stack(["--config", str(tmp_path / "r.yaml")], hosts=tuple("abcde"), rank=1)
    d = s.workers[-1]
    assert s.remote == [(d, 1, 30500, 5)]
    # Every engine of the worker takes remote tokenizer workers (its first host's router binds for them).
    assert s.engine_env(d)["SGLANG_REMOTE_FRONTENDS"] == "1"
    assert "SGLANG_REMOTE_FRONTENDS" not in s.engine_env(s.workers[0])
    # The frontend on host 1 runs the worker's first-host engine arguments with its own port and workers.
    argv = s.remote_frontend_argv(d, {}, 30500, 5)
    flag = lambda name: argv[argv.index(name) + 1]  # noqa: E731
    assert argv[2] == "decoupled_engine.launch_remote_frontend"
    assert (flag("--port"), flag("--tokenizer-worker-num")) == ("30500", "5")
    assert (flag("--node-rank"), flag("--dist-init-addr")) == ("0", "10.0.0.3:30233")
    assert "--ep-size=12" in argv and not any(a.startswith("--tokenizer-worker-num=") for a in argv)
    # The router sends the worker's requests to its remote frontends (decode legs, in turn), not to its first host.
    workers = s.router_worker_args([])
    regs = [workers[i + 1] for i, a in enumerate(workers) if a == "--symmetric-pd-worker"]
    assert regs == ["http://10.0.0.1:30000,8998,1,0", "http://10.0.0.2:30000,8998,1,0",
                    "http://10.0.0.2:30500,8998,0,1"]
    assert workers[-2:] == ["--symmetric-pd-d-select", "round-robin"]
    assert "--symmetric-pd-d-select" not in s.router_worker_args(["--symmetric-pd-d-select=score"])
    # Without the section nothing changes.
    (tmp_path / "plain.yaml").write_text(base.replace(",\n           remote_frontends: {hosts: [1], workers: 5, port: 30500}", ""))
    plain = stack(["--config", str(tmp_path / "plain.yaml")], hosts=tuple("abcde"))
    assert plain.remote == [] and "SGLANG_REMOTE_FRONTENDS" not in plain.engine_env(plain.workers[-1])
    assert "--symmetric-pd-d-select" not in plain.router_worker_args([])
    # Only other hosts of the stack, on a port none of their workers binds.
    for bad in ("hosts: [3]", "hosts: [7]", "port: 30000", "workers: 1"):
        key = bad.split(":")[0]
        good = {"hosts": "hosts: [1]", "port": "port: 30500", "workers": "workers: 5"}[key]
        (tmp_path / "bad.yaml").write_text(base.replace(good, bad))
        with pytest.raises(SystemExit):
            stack(["--config", str(tmp_path / "bad.yaml")], hosts=tuple("abcde"))


def test_v41_6p1d_config_is_one_ep24_decode_worker_over_six_nodes(stack):
    s = stack(["--config", "examples/gb300/v41-flash-6p1d-ep24.yaml"], hosts=tuple("abcdefghijkl"))
    assert [(w.role, w.gpus, w.nodes) for w in s.workers] == [("prefill", 4, 1)] * 6 + [("decode", 24, 6)]
    p, d = (s.engine_argv(w, {}) for w in (s.workers[0], s.workers[-1]))
    assert all(
        "--ep-placement-scope=node" in argv
        and "--ep-num-redundant-experts=16" in argv
        and "--ep-redundant-experts-mode=runtime" in argv
        for argv in (p, d)
    )
    assert "--ep-size=4" in p and "--ep-size=24" in d and "--ep-size=4" not in d
    assert "--max-running-requests=3072" in d and "--chunked-prefill-size=73728" in d
    assert "--swa-prefix-tails=5450" in d
    assert "--cuda-graph-backend-prefill=breakable" in p and "--cuda-graph-backend-prefill=breakable" not in d
    assert d[d.index("--nnodes") + 1] == "6" and "--enable-request-time-stats-logging" in d
    # The base's decode role sets 4 tokenizer workers, for a one-host decode worker. This worker spans 6 hosts; its
    # 40 serving tokenizer workers run on the 5 prefill hosts without the router (remote frontends, 8 each), and its
    # first host keeps 2 for health checks. The launcher still adds one detokenizer worker per host. Each prefill
    # worker takes every P-leg's prompt through 4 tokenizer workers of its own.
    assert "--tokenizer-worker-num=2" in d
    assert [a for a in p if a.startswith("--tokenizer-worker-num")] == ["--tokenizer-worker-num=4"]
    assert "--detokenizer-worker-num" not in p
    assert s.remote == [(s.workers[-1], h, 30500, 8) for h in range(1, 6)]
    assert d[d.index("--detokenizer-worker-num") + 1] == "6"
    with pytest.raises(SystemExit):
        stack(["--config", "examples/gb300/v41-flash-6p1d-ep24.yaml", "--planner"])


def test_v41_asymmetric_pd_ratio_configs_preserve_node_scoped_ep(stack):
    s75 = stack(["--config", "examples/gb300/v41-flash-7p1d-ep20.yaml"], hosts=tuple("abcdefghijkl"))
    assert [(w.role, w.gpus, w.nodes) for w in s75.workers] == [("prefill", 4, 1)] * 7 + [("decode", 20, 5)]
    d75 = s75.engine_argv(s75.workers[-1], {})
    assert "--ep-placement-scope=node" in d75 and "--ep-size=20" in d75
    assert "--max-running-requests=4480" in d75 and "--cuda-graph-max-bs-decode=224" in d75
    assert "--chunked-prefill-size=61440" in d75 and "--detokenizer-worker-num=20" in d75
    assert s75.remote == [(s75.workers[-1], h, 30500, 10) for h in range(1, 7)]

    s57 = stack(["--config", "examples/gb300/v41-flash-5p1d-ep28.yaml"], hosts=tuple("abcdefghijkl"))
    assert [(w.role, w.gpus, w.nodes) for w in s57.workers] == [("prefill", 4, 1)] * 5 + [("decode", 28, 7)]
    d57 = s57.engine_argv(s57.workers[-1], {})
    assert "--ep-placement-scope=node" in d57 and "--ep-size=28" in d57
    assert "--max-running-requests=3584" in d57 and "--cuda-graph-max-bs-decode=128" in d57
    assert "--chunked-prefill-size=86016" in d57 and "--detokenizer-worker-num=28" in d57
    assert s57.remote == [(s57.workers[-1], h, 30500, 12) for h in range(1, 5)]


def test_v41_workers_keep_the_engram_tables_per_node_in_either_role(stack):
    # One copy per node in host memory whatever the worker spans: a node changes role without moving it.
    s = stack(["--config", "examples/gb300/v41-flash-6p1d-ep24.yaml"], hosts=tuple("abcdefghijkl"))
    for w in (s.workers[0], s.workers[-1]):
        env = s.engine_env(w)
        assert env["SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE"] == "1"
        assert env["SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT"] == "numa"


def test_a_config_keeps_the_router_flags_and_env_of_its_base(tmp_path):
    from evolving_infra.launch.__main__ import load
    (tmp_path / "base.yaml").write_text(
        "model: /m\nrouter_args: [--a=1, --b=2]\nengine_env: {X: 1, Y: 2}\nengine_args: [--e=1]\n")
    (tmp_path / "top.yaml").write_text(
        "base: base.yaml\nrouter_args: [--b=3, --c]\nengine_env: {Y: 5}\n")
    cfg = load(tmp_path / "top.yaml")
    assert cfg["router_args"] == ["--a=1", "--b=3", "--c"]
    assert cfg["engine_env"] == {"X": 1, "Y": 5}
    assert cfg["engine_args"] == ["--e=1"]


@pytest.mark.parametrize("key", ["engine_args", "router_args"])
@pytest.mark.parametrize(("base_args", "child_args", "expected"), [
    (["--size", "64", "--keep"], ["--size", "128"], ["--keep", "--size", "128"]),
    (["--size", "64", "--keep"], ["--size=128"], ["--keep", "--size=128"]),
    (["--size=64", "--keep"], ["--size", "128"], ["--keep", "--size", "128"]),
    (["--sizes", "1", "2", "--keep", "unchanged"], ["--sizes", "3", "4"],
     ["--keep", "unchanged", "--sizes", "3", "4"]),
    (["--offset", "-1", "--keep"], ["--offset", "-2"], ["--keep", "--offset", "-2"]),
    (["-tp", "4", "--keep"], ["-tp=8"], ["--keep", "-tp=8"]),
    (["--enable", "--keep", "64"], ["--enable"], ["--keep", "64", "--enable"]),
    (["--keep", "64"], ["--size", "64"], ["--keep", "64", "--size", "64"]),
])
def test_config_overrides_replace_whole_options(tmp_path, key, base_args, child_args, expected):
    (tmp_path / "base.yaml").write_text(f"model: /m\n{key}: {json.dumps(base_args)}\n")
    top = tmp_path / "top.yaml"
    top.write_text(f"base: base.yaml\n{key}: {json.dumps(child_args)}\n")
    assert config(parse(["serve", "--config", str(top)]))[key] == expected


def test_config_overrides_survive_multiple_inheritance_levels(tmp_path):
    (tmp_path / "base.yaml").write_text("model: /m\nengine_args: [--size, '64', --keep]\n")
    (tmp_path / "middle.yaml").write_text("base: base.yaml\nengine_args: [--size=128]\n")
    top = tmp_path / "top.yaml"
    top.write_text("base: middle.yaml\nengine_args: [--size, '256']\n")
    assert config(parse(["serve", "--config", str(top)]))["engine_args"] == ["--keep", "--size", "256"]


@pytest.mark.parametrize("key", ["engine_args", "router_args"])
def test_relative_file_values_get_full_paths_in_both_option_forms(tmp_path, monkeypatch, key):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a.json").write_text("{}")
    (tmp_path / "b.json").write_text("{}")
    (tmp_path / "top.yaml").write_text(
        f"model: /m\n{key}: [--first=a.json, --second, b.json, --name, missing.json, --size, '64']\n")
    assert config(parse(["serve", "--config", "top.yaml"]))[key] == [
        f"--first={tmp_path / 'a.json'}", "--second", str(tmp_path / "b.json"),
        "--name", "missing.json", "--size", "64"]


def test_mooncake_master_passes_client_ttl_default_and_override(tmp_path):
    from unittest import mock
    from evolving_infra.launch.__main__ import load
    from evolving_infra.launch.serve import Stack

    cfg = load(Path(__file__).resolve().parents[2] / "examples/gb300/v41-flash-memv2.yaml")
    assert cfg["mooncake_l2"]["client_ttl"] == 600

    def _master_argv(mc_cfg):
        started = []
        with (
            mock.patch("evolving_infra.launch.hardware.gpu_count", return_value=4),
            mock.patch("evolving_infra.launch.hardware.address", side_effect=lambda h: h),
            mock.patch("evolving_infra.launch.serve._cpu_numa_node_for_nic", return_value=None),
            mock.patch.object(Stack, "wait", return_value=None),
            mock.patch.object(
                Stack,
                "start",
                side_effect=lambda name, argv, env=None: started.append((name, list(argv))),
            ),
            mock.patch("urllib.request.urlopen") as m_open,
        ):
            m_open.return_value.__enter__.return_value.read.return_value = b"seg0"
            s = Stack(mc_cfg, [f"10.0.0.{i + 1}" for i in range(12)], rank=0, work_dir=tmp_path)
            s.start_mooncake_l2({0: "mlx5_0"})
        return dict(started)["mooncake-master"]

    assert "--client_ttl=600" in _master_argv(cfg)

    cfg_override = {**cfg, "mooncake_l2": {**cfg["mooncake_l2"], "client_ttl": 300}}
    assert "--client_ttl=300" in _master_argv(cfg_override)

    cfg_default = {**cfg, "mooncake_l2": {k: v for k, v in cfg["mooncake_l2"].items() if k != "client_ttl"}}
    assert "--client_ttl=600" in _master_argv(cfg_default)

