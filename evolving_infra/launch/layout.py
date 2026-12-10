# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Where every worker and service runs, and on which ports."""
from dataclasses import dataclass

ROUTER_PORT = 30900
GATEWAY_PORT = 30800  # agent gateway: identities for coding-agent harnesses (router/gateway)
FRONTEND_PORT = 28100
INDEXER_PORT, INDEXER_QUERY_PORT = 8090, 8091
TRACE_PORT = 18500
MOONCAKE_MASTER_PORT = 50051
MOONCAKE_METRICS_PORT = 50052  # avoid w0 DP2 symmetric ReaderPlane port 9003 (8998 + 2*2 + 1)


EVENTS_STRIDE = 10  # KV-event ports per worker on a host (PUB and replay of every DP rank)
DIST_INIT_OFFSET = 233  # a worker over several hosts meets at its HTTP port + this on its first host


@dataclass(frozen=True)
class Worker:
    idx: int          # global, 0..n-1
    host: int         # index into the host list (the first of its hosts)
    local: int        # index on its host
    ip: str           # its (first) host's address: HTTP, rendezvous
    gpus: int         # tensor parallel size, over all its hosts
    role: str         # starting role: "prefill" or "decode"
    dp: int = 1       # DP-attention ranks; each publishes its own KV events
    ips: tuple = ()   # every host's address, in node-rank order, for a worker over several hosts

    @property
    def name(self) -> str:
        return f"w{self.idx}"

    @property
    def nodes(self) -> int:
        """Hosts the worker spans; each runs one engine process with `--node-rank`."""
        return max(1, len(self.ips))

    def rank_ip(self, dp_rank: int) -> str:
        """The host of a DP rank: rank r runs on node r // (DP ranks per node)."""
        return self.ips[dp_rank * self.nodes // self.dp] if self.nodes > 1 else self.ip

    @property
    def dist_init_port(self) -> int:  # the engine derives its ZMQ ports from it (up to + 13)
        return self.port + DIST_INIT_OFFSET

    @property
    def base_gpu(self) -> int:
        return self.local * self.gpus

    @property
    def port(self) -> int:
        return 30000 + 1000 * self.local

    @property
    def bootstrap_port(self) -> int:  # two ports per GPU from here
        return 8998 + 1000 * self.local

    @property
    def servicer_port(self) -> int:  # one port per GPU from here, at its TP rank
        return 18100 + 1000 * self.local

    def rank_servicer_port(self, dp_rank: int) -> int:
        """The peer-KV servicer of DP rank ``dp_rank`` (on ``rank_ip``): the port of
        its attention-TP rank 0, TP rank ``dp_rank * (gpus // dp)``."""
        return self.servicer_port + dp_rank * (self.gpus // self.dp)

    @property
    def events_port(self) -> int:  # KV events of DP rank r on events_port + r
        return 5557 + EVENTS_STRIDE * self.local

    @property
    def replay_port(self) -> int:  # their replay channels, after the event ports
        return self.events_port + self.dp

    @property
    def late_decode_port(self) -> int:  # the link over which a prefill worker binds its decode worker
        return 21776 + 1000 * self.local

    def ports(self, node: int = 0) -> list:
        """Every port this worker binds on its host, or on node `node` of its hosts: the ranks
        of a node keep their global index (TP rank r at bootstrap_port + 2r, DP rank r at
        events_port + r), and every node answers on the HTTP port."""
        per_node = self.gpus // self.nodes
        tp = range(node * per_node, (node + 1) * per_node)
        dp = [r for r in range(self.dp) if r * self.nodes // self.dp == node]
        first = [self.late_decode_port] if node == 0 else []
        if node == 0 and self.nodes > 1:
            first += list(range(self.dist_init_port, self.dist_init_port + 14 + max(0, self.nodes - 1)))
        return ([self.port] + first
                + [self.events_port + r for r in dp] + [self.replay_port + r for r in dp]
                + [self.bootstrap_port + 2 * r + c for r in tp for c in (0, 1)]
                + [self.servicer_port + r for r in tp])

    @property
    def url(self) -> str:
        return f"http://{self.ip}:{self.port}"


def workers(ips: list, gpus_per_host: int, gpus_per_worker: int, prefill: int, dp_attention: bool = False,
            hosts: dict = None) -> list:
    """Workers host by host; the first ``prefill`` start as P, the others as D. With
    ``dp_attention`` every GPU of a worker is one DP-attention rank. ``hosts`` maps a role to the
    hosts each of its workers spans (default 1): such a worker takes every GPU of that many hosts,
    starting on a host of its own, and needs ``dp_attention``."""
    per_host = gpus_per_host // gpus_per_worker
    if per_host < 1:
        raise ValueError(f"{gpus_per_worker} GPUs per worker but {gpus_per_host} GPUs on a host")
    dp = gpus_per_worker if dp_attention else 1
    if 2 * dp > EVENTS_STRIDE:
        raise ValueError(f"{dp} DP ranks per worker need {2 * dp} KV-event ports, the layout has {EVENTS_STRIDE}")
    spans = {role: int((hosts or {}).get(role) or 1) for role in ("prefill", "decode")}
    if max(spans.values()) > 1 and not dp_attention:
        raise ValueError("a worker over several hosts needs dp_attention")
    # A prefill rank sends its publications to a decode rank on the decode worker's first host (pull plane).
    owner_dp = spans["prefill"] * gpus_per_host if spans["prefill"] > 1 else gpus_per_worker
    first_host = gpus_per_host if spans["decode"] > 1 else gpus_per_worker
    if dp_attention and owner_dp > first_host:
        raise ValueError(f"a prefill worker's {owner_dp} DP ranks exceed the {first_host} a decode worker has on its "
                         "first host, where each prefill rank reaches the decode worker")
    out, h, local = [], 0, 0

    def add(role: str) -> bool:
        nonlocal h, local
        span = spans[role]
        if span == 1:
            if h == len(ips):
                return False
            out.append(Worker(len(out), h, local, ips[h], gpus_per_worker, role, dp))
            h, local = (h + 1, 0) if local + 1 == per_host else (h, local + 1)
            return True
        if local:
            raise ValueError(f"{role} workers span {span} hosts: the workers before them must fill whole hosts")
        if h + span > len(ips):
            return False
        gpus = span * gpus_per_host
        out.append(Worker(len(out), h, 0, ips[h], gpus, role, gpus, tuple(ips[h:h + span])))
        h += span
        return True

    while len(out) < prefill and add("prefill"):
        pass
    while len(out) >= prefill and add("decode"):
        pass
    if h < len(ips):
        raise ValueError(f"{len(ips) - h} of {len(ips)} hosts left over: a prefill worker spans "
                         f"{spans['prefill']} hosts, a decode worker {spans['decode']}")
    if len(out) < 2:
        raise ValueError("P/D needs at least two workers")
    if not 1 <= prefill < len(out):
        raise ValueError(f"--prefill-workers must be between 1 and {len(out) - 1}, got {prefill}")
    return out
