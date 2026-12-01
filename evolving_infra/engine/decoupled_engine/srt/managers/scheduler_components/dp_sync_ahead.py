"""The DP-attention MLP sync of a decode pass, gathered one pass ahead
(SGLANG_DP_SYNC_AHEAD).

Why. With DP attention every pass starts with a CPU collective over all ranks
(``dp_attn.prepare_mlp_sync_batch_raw``: token counts, graph votes, modes), so
no rank can launch before the slowest rank finished the host work of the
previous pass. Host work comes in bursts on single ranks: an import's prealloc,
a finish's checkpoint and host backup (4-9 ms each). Over 24 ranks almost every
pass has one, and every rank waits for it. In the per-pass scheduler records of
an EP24 decode worker at 1024 concurrent requests, the median rank waits 8.8 ms
per pass for the last one, 70% of it imports and finishes, while the GPU idles.
DeepInfer (``deepinfer/worker/worker.py`` @a679bb8, zero-overhead scheduling)
has no such collective: each rank's host runs ahead of its GPU, so a burst is
absorbed by the work the GPU has queued. This gives EI's ranks that freedom;
no DeepInfer code is used.

What. When a pass is formed, each rank starts gathering the rows of its next
pass right away: an asynchronous all-gather on a dedicated gloo group, which
gloo's own threads run, so the scheduler thread neither waits for it nor hands
the GIL to another Python thread. The next formation takes the gathered rows
instead of syncing. The row is an upper bound of the next batch: this pass's
requests plus the imports ready to merge (``dp_attn.sync_ahead_row``).
Finishes and retractions only shrink a batch, and the next pass merges no more
than its row allows. Decode passes pad every rank to the group's max (DP
padding MAX_LEN), so a rank that runs fewer rows than it sent costs padding
only. A rank's host work between two formations (launch, previous result,
imports) then happens after it sent its row, so it delays no other rank unless
that rank is a full pass behind.

Fallback. A pass whose gathered rows show prefill work, a health check, an
extend batch or a non-decode mode on any rank drops them and syncs as before.
The rows are the same on every rank, so every rank decides alike, and every
rank sends ahead after the same passes (decode passes that launch, decided
from gathered rows), so the collective order is the same on every rank.

Scope: the overlap loop of a scheduler with DP attention (MLP sync), one
attention TP/CP rank per DP rank, rows on a CPU (gloo) group, no two-batch
overlap, no elastic WORLD gather, no DP spec prefill coordination.
"""

from __future__ import annotations

import atexit
import logging
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import time
from typing import Any, Callable, Optional, Tuple

import torch

from decoupled_engine.srt.environ import envs
from decoupled_engine.srt.model_executor.forward_batch_info import ForwardMode

logger = logging.getLogger(__name__)

# MLPSyncBatchInfo._get_local_tensor columns.
_COL_EXTEND = 3
_COL_MODE = 5
_COL_HEALTH_CHECK = 9
_COL_PREFILL_WORK = 11

_STAR_HDR = struct.Struct("<II")
_STAR_RANK_HDR = struct.Struct("<I")
_STAR_ACK = b"OK\x00\x00"
_STAR_SOCK_BUF_BYTES = 262144
_STAR_CONNECT_TIMEOUT_S = 60.0
_STAR_HUB_SCRIPT = str(Path(__file__).with_name("_dp_sync_star_hub.py"))


def _parse_host_from_addr(addr: Optional[str]) -> Optional[str]:
    if not addr:
        return None
    s = addr.strip()
    if not s:
        return None
    if s.startswith("["):
        end = s.find("]")
        host = s[1:end] if end != -1 else s[1:]
    elif ":" in s:
        host = s.rsplit(":", 1)[0]
    else:
        host = s
    if not host or host in ("0.0.0.0", "::", "*"):
        return None
    return host


def _resolve_star_advertise_host(scheduler) -> str:
    server_args = getattr(scheduler, "server_args", None)
    if server_args is not None:
        host = _parse_host_from_addr(getattr(server_args, "dist_init_addr", None))
        if host is not None:
            return host
        if getattr(server_args, "nnodes", 1) > 1:
            return socket.gethostbyname(socket.gethostname())
    return "127.0.0.1"


def _tune_star_socket(sock: socket.socket) -> None:
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError:
        pass
    for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
        try:
            sock.setsockopt(socket.SOL_SOCKET, opt, _STAR_SOCK_BUF_BYTES)
        except OSError:
            pass


def _recv_exact_into(sock: socket.socket, buf: bytearray, n: int) -> None:
    mv = memoryview(buf)
    got = 0
    while got < n:
        r = sock.recv_into(mv[got:n])
        if r == 0:
            raise RuntimeError("DP sync ahead star: hub closed connection unexpectedly")
        got += r


class _TCPStarWork:
    """Async wait handle for one in-flight O(1) 2-hop TCP star all-gather."""

    __slots__ = ("_client", "_global_flat", "_seq", "_expected_total")

    def __init__(
        self,
        client: "_TCPStarClient",
        global_flat: torch.Tensor,
        seq: int,
        expected_total: int,
    ) -> None:
        self._client = client
        self._global_flat = global_flat
        self._seq = seq
        self._expected_total = expected_total

    def wait(self) -> None:
        self._client.finish_gather(self._global_flat, self._seq, self._expected_total)


class _TCPStarClient:
    """Persistent TCP_NODELAY client to ``_dp_sync_star_hub.py``."""

    def __init__(
        self,
        sock: socket.socket,
        num_ranks: int,
        rank: int,
        hub_proc: Optional[subprocess.Popen] = None,
    ) -> None:
        self._sock = sock
        self._num_ranks = num_ranks
        self._rank = rank
        self._hub_proc = hub_proc
        self._seq = 0
        self._recv_buf = bytearray()
        self._closed = False

    @classmethod
    def connect(
        cls,
        host: str,
        port: int,
        num_ranks: int,
        rank: int,
        hub_proc: Optional[subprocess.Popen] = None,
        timeout_s: float = _STAR_CONNECT_TIMEOUT_S,
    ) -> "_TCPStarClient":
        deadline = time.monotonic() + timeout_s
        last_err: Optional[OSError] = None
        sock: Optional[socket.socket] = None
        while time.monotonic() < deadline:
            try:
                sock = socket.create_connection((host, port), timeout=10.0)
                break
            except OSError as e:
                last_err = e
                time.sleep(0.02)
        if sock is None:
            raise RuntimeError(
                f"DP sync ahead star: rank {rank} failed to connect to {host}:{port}: {last_err}"
            )
        _tune_star_socket(sock)
        sock.settimeout(timeout_s)
        sock.sendall(_STAR_RANK_HDR.pack(rank))
        ack_buf = bytearray(len(_STAR_ACK))
        _recv_exact_into(sock, ack_buf, len(_STAR_ACK))
        if bytes(ack_buf) != _STAR_ACK:
            sock.close()
            raise RuntimeError(f"DP sync ahead star: unexpected handshake ack {bytes(ack_buf)!r}")
        sock.settimeout(None)
        return cls(sock, num_ranks=num_ranks, rank=rank, hub_proc=hub_proc)

    def start_gather(self, global_flat: torch.Tensor, row: torch.Tensor) -> _TCPStarWork:
        row_bytes = row.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        nbytes = len(row_bytes)
        seq = self._seq
        self._seq = (seq + 1) & 0xFFFFFFFF
        self._sock.sendall(_STAR_HDR.pack(seq, nbytes) + row_bytes)
        return _TCPStarWork(self, global_flat, seq, self._num_ranks * nbytes)

    def finish_gather(
        self, global_flat: torch.Tensor, expected_seq: int, expected_total: int
    ) -> None:
        need = _STAR_HDR.size + expected_total
        if len(self._recv_buf) < need:
            self._recv_buf = bytearray(need)
        _recv_exact_into(self._sock, self._recv_buf, need)
        resp_seq, total_bytes = _STAR_HDR.unpack_from(self._recv_buf, 0)
        if resp_seq != expected_seq or total_bytes != expected_total:
            raise RuntimeError(
                f"DP sync ahead star: rank {self._rank} got (seq={resp_seq}, bytes={total_bytes}), "
                f"expected (seq={expected_seq}, bytes={expected_total})"
            )
        dst = global_flat.view(torch.uint8)
        src = torch.frombuffer(
            self._recv_buf, dtype=torch.uint8, count=total_bytes, offset=_STAR_HDR.size
        )
        dst.copy_(src)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._sock.close()
        except OSError:
            pass
        if self._hub_proc is not None:
            proc = self._hub_proc
            self._hub_proc = None
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=2.0)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass


def _spawn_star_hub(num_ranks: int, bind_host: str) -> Tuple[subprocess.Popen, int]:
    proc = subprocess.Popen(
        [sys.executable, _STAR_HUB_SCRIPT, str(num_ranks), bind_host, str(os.getpid())],
        stdout=subprocess.PIPE,
        text=True,
        close_fds=True,
    )
    assert proc.stdout is not None
    port_line = proc.stdout.readline().strip()
    proc.stdout.close()
    if not port_line:
        rc = proc.wait(timeout=2.0)
        raise RuntimeError(f"DP sync ahead star: hub exited early (rc={rc}) before printing port")
    return proc, int(port_line)


def rows_allow_pass_ahead(rows: torch.Tensor) -> bool:
    """Whether gathered rows let the pass run without a sync: every rank decode
    or idle, none with prefill work, an extend batch or a health check."""
    r = rows.reshape(rows.shape[0], -1)
    modes = r[:, _COL_MODE]
    return (
        not bool(r[:, _COL_PREFILL_WORK].any())
        and not bool(r[:, _COL_HEALTH_CHECK].any())
        and not bool(r[:, _COL_EXTEND].any())
        and bool(
            ((modes == ForwardMode.DECODE.value) | (modes == ForwardMode.IDLE.value)).all()
        )
    )


class DPSyncAhead:
    """Rows sent at one pass's formation, taken at the next one."""

    def __init__(
        self,
        start: Callable[[torch.Tensor, torch.Tensor], Any],
        num_ranks: int,
        rank: int,
        closer: Optional[Callable[[], None]] = None,
    ) -> None:
        # start(global_flat, row) begins gathering every rank's row into
        # global_flat (rank order) and returns a handle with wait().
        self._start = start
        self.num_ranks = num_ranks
        self.rank = rank
        self._closer = closer
        self._pending: Optional[Tuple[Any, torch.Tensor, int]] = None
        self.passes_ahead = 0
        self.passes_synced = 0
        self._t_log = time.monotonic()

    def close(self) -> None:
        if self._closer is not None:
            closer, self._closer = self._closer, None
            closer()

    @classmethod
    def over_group(cls, group: torch.distributed.ProcessGroup) -> "DPSyncAhead":
        """Rows gathered by an asynchronous all-gather on ``group`` (gloo)."""

        def start(global_flat: torch.Tensor, row: torch.Tensor):
            return torch.distributed.all_gather_into_tensor(
                global_flat, row, group=group, async_op=True
            )

        return cls(
            start,
            num_ranks=torch.distributed.get_world_size(group),
            rank=torch.distributed.get_rank(group),
        )

    @classmethod
    def over_tcp_star(
        cls,
        bootstrap_group: torch.distributed.ProcessGroup,
        advertise_host: str = "127.0.0.1",
    ) -> "DPSyncAhead":
        """Rows gathered by an O(1) 2-hop TCP_NODELAY star via a standalone hub
        process on rank 0's host. Bootstraps the hub address over ``bootstrap_group``."""
        ranks = torch.distributed.get_process_group_ranks(bootstrap_group)
        num_ranks = len(ranks)
        rank = torch.distributed.get_rank(bootstrap_group)
        hub_proc: Optional[subprocess.Popen] = None
        addr_box = [None]
        try:
            if rank == 0:
                if advertise_host == "127.0.0.1":
                    bind_host = "127.0.0.1"
                elif ":" in advertise_host:
                    bind_host = "::"
                else:
                    bind_host = "0.0.0.0"
                hub_proc, port = _spawn_star_hub(num_ranks, bind_host)
                addr_box[0] = (advertise_host, port)
            torch.distributed.broadcast_object_list(
                addr_box, src=ranks[0], group=bootstrap_group
            )
            host, port = addr_box[0]
            client = _TCPStarClient.connect(
                host=host,
                port=port,
                num_ranks=num_ranks,
                rank=rank,
                hub_proc=hub_proc,
            )
        except Exception:
            if hub_proc is not None and hub_proc.poll() is None:
                try:
                    hub_proc.terminate()
                    hub_proc.wait(timeout=2.0)
                except Exception:
                    try:
                        hub_proc.kill()
                    except Exception:
                        pass
            raise
        atexit.register(client.close)
        if rank == 0:
            logger.info(
                "DP sync ahead: on (tcp_star), %d ranks via %s:%d",
                num_ranks,
                host,
                port,
            )
        return cls(
            client.start_gather,
            num_ranks=num_ranks,
            rank=rank,
            closer=client.close,
        )

    @classmethod
    def for_loop(cls, scheduler) -> Optional["DPSyncAhead"]:
        """Armed by the overlap loop when SGLANG_DP_SYNC_AHEAD is on and the
        scheduler's sync fits the scope above; None otherwise."""
        if not envs.SGLANG_DP_SYNC_AHEAD.get():
            return None
        from decoupled_engine.srt.layers.dp_attention import world_dp_gather_enabled
        from decoupled_engine.srt.layers.moe.utils import is_tbo_enabled
        from decoupled_engine.srt.managers.scheduler_components.dp_attn import (
            should_skip_scheduler_all_gather,
        )
        from decoupled_engine.srt.runtime_context import get_parallel, get_schedule

        parallel = get_parallel()
        why = None
        if not scheduler.require_mlp_sync:
            why = "no MLP sync (DP attention off)"
        elif parallel.num_dp_ranks <= 1 or should_skip_scheduler_all_gather(
            parallel.num_dp_ranks
        ):
            why = "no cross-rank gather"
        elif parallel.attn_tp_size != 1 or parallel.attn_cp_size != 1:
            why = "attention TP/CP > 1"
        elif world_dp_gather_enabled():
            why = "elastic WORLD gather"
        elif is_tbo_enabled():
            why = "two-batch overlap"
        elif envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION.get():
            why = "DP spec prefill coordination"
        elif not getattr(scheduler.dp_attn_adapter, "offload_tags", None) and (
            get_schedule().disable_overlap_schedule
            or envs.SGLANG_NCCL_ALL_GATHER_IN_OVERLAP_SCHEDULER_SYNC_BATCH.get()
        ):
            # prepare_mlp_sync_batch_raw's choice of the device group.
            why = "the sync runs on the device group"
        if why is not None:
            logger.warning("SGLANG_DP_SYNC_AHEAD is set but off: %s", why)
            return None
        transport = (envs.SGLANG_DP_SYNC_AHEAD_TRANSPORT.get() or "gloo").strip().lower()
        if transport == "star":
            advertise_host = _resolve_star_advertise_host(scheduler)
            return cls.over_tcp_star(
                parallel.tp_group.cpu_group, advertise_host=advertise_host
            )
        if transport != "gloo":
            raise ValueError(
                f"Unknown SGLANG_DP_SYNC_AHEAD_TRANSPORT={transport!r}; expected 'gloo' or 'star'"
            )
        ranks = torch.distributed.get_process_group_ranks(parallel.tp_group.cpu_group)
        # Every rank of the engine reaches the loop start, so every rank creates
        # the group here, in the same order relative to other groups.
        group = torch.distributed.new_group(ranks=ranks, backend="gloo")
        if torch.distributed.get_process_group_ranks(group) != ranks:
            # Rows are read as DP ranks in the TP group's order.
            raise RuntimeError(
                "DP sync ahead: the gloo group orders its ranks unlike the TP group"
            )
        logger.info("DP sync ahead: on (gloo), %d ranks", len(ranks))
        return cls.over_group(group)

    @property
    def pending(self) -> bool:
        return self._pending is not None

    def send(self, row: torch.Tensor, bound: int) -> None:
        """Start gathering every rank's ``row``; ``bound`` is this rank's
        request count in it, the cap of its next batch."""
        if self._pending is not None:
            raise RuntimeError("DP sync ahead: rows already pending")
        buf = torch.empty((self.num_ranks, 1, row.numel()), dtype=row.dtype)
        self._pending = (self._start(buf.view(-1), row), buf, bound)

    def take(self) -> Optional[Tuple[torch.Tensor, int]]:
        """The rows sent at the previous formation and this rank's bound in
        them, once the gather completed; None if nothing was sent."""
        if self._pending is None:
            return None
        work, buf, bound = self._pending
        self._pending = None
        t0 = time.perf_counter()
        work.wait()
        from decoupled_engine.srt.managers.scheduler_components.phase_timers import PHASES

        if PHASES.enabled:
            PHASES.add("sync_ahead.take", (time.perf_counter() - t0) * 1e3)
        if int(buf[self.rank, 0, 0]) != bound:
            raise RuntimeError(
                f"DP sync ahead: row {self.rank} holds {int(buf[self.rank, 0, 0])} "
                f"requests, this rank sent {bound}"
            )
        now = time.monotonic()
        if self.rank == 0 and now - self._t_log >= 60.0:
            self._t_log = now
            logger.info(
                "DP sync ahead: %d passes on rows sent ahead, %d synced",
                self.passes_ahead,
                self.passes_synced,
            )
        return buf, bound
