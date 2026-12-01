# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Pure-stdlib O(1) 2-hop TCP star hub for SGLANG_DP_SYNC_AHEAD.

Run directly as a tiny standalone subprocess (no torch / engine imports) so the
coordinator has zero Python GIL contention with DP rank 0's scheduler thread.

Protocol (little-endian):
  1. Handshake: each rank connects and sends ``<I`` (rank in 0..num_ranks-1).
     Once all ``num_ranks`` ranks register, the hub replies ``b"OK\\x00\\x00"``
     to every rank and enters the gather/broadcast loop.
  2. Each step ``seq`` (uint32, wrapping mod 2**32):
     - Each rank sends ``<II`` (seq, nbytes) followed by ``nbytes`` raw bytes.
     - Once all ``num_ranks`` payloads arrive for ``seq``, the hub broadcasts
       ``<II`` (seq, num_ranks * nbytes) followed by the concatenated payloads
       in rank order ``0..num_ranks-1`` to every rank (remote ranks first).
"""

from __future__ import annotations

import ctypes
import os
import selectors
import signal
import socket
import struct
import sys
from typing import List, Optional

_HDR = struct.Struct("<II")
_RANK_HDR = struct.Struct("<I")
_ACK = b"OK\x00\x00"
_SOCK_BUF_BYTES = 262144
_HANDSHAKE_TIMEOUT_S = 300.0


def _arm_parent_death_signal(parent_pid: Optional[int]) -> None:
    if not sys.platform.startswith("linux"):
        return
    try:
        libc = ctypes.CDLL("libc.so.6")
        pr_set_pdeathsig = 1
        libc.prctl(pr_set_pdeathsig, signal.SIGTERM)
    except OSError:
        return
    if parent_pid is not None and os.getppid() != parent_pid:
        sys.exit(0)


def _tune_socket(sock: socket.socket) -> None:
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError:
        pass
    for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
        try:
            sock.setsockopt(socket.SOL_SOCKET, opt, _SOCK_BUF_BYTES)
        except OSError:
            pass


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        r = sock.recv_into(mv[got:])
        if r == 0:
            raise EOFError("peer closed during handshake")
        got += r
    return bytes(buf)


def run_hub(num_ranks: int, bind_host: str = "0.0.0.0") -> int:
    if num_ranks <= 0:
        raise ValueError(f"num_ranks must be positive, got {num_ranks}")

    family = socket.AF_INET6 if ":" in bind_host else socket.AF_INET
    listener = socket.socket(family, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind((bind_host, 0))
    listener.listen(max(128, num_ranks * 4))
    listener.settimeout(_HANDSHAKE_TIMEOUT_S)
    port = listener.getsockname()[1]

    # Signal the bound port to rank 0 via stdout (single line).
    sys.stdout.write(f"{port}\n")
    sys.stdout.flush()

    ordered_socks: List[Optional[socket.socket]] = [None] * num_ranks
    sel = selectors.DefaultSelector()
    try:
        connected = 0
        while connected < num_ranks:
            conn, _ = listener.accept()
            conn.settimeout(_HANDSHAKE_TIMEOUT_S)
            _tune_socket(conn)
            (rank,) = _RANK_HDR.unpack(_recv_exact(conn, _RANK_HDR.size))
            if rank < 0 or rank >= num_ranks or ordered_socks[rank] is not None:
                conn.close()
                raise RuntimeError(f"invalid or duplicate rank {rank} for num_ranks={num_ranks}")
            ordered_socks[rank] = conn
            connected += 1

        listener.close()
        listener = None

        socks: List[socket.socket] = [s for s in ordered_socks if s is not None]
        # Send to higher ranks first: local ranks 0..3 share node 0 (loopback),
        # while remote ranks sit behind NIC transit time.
        broadcast_socks = list(reversed(socks))
        for s in socks:
            s.settimeout(None)
        for s in broadcast_socks:
            s.sendall(_ACK)

        for rank, s in enumerate(socks):
            sel.register(s, selectors.EVENT_READ, data=rank)

        rbufs = [bytearray() for _ in range(num_ranks)]
        slots: List[Optional[bytes]] = [None] * num_ranks
        received = 0
        cur_seq = 0
        cur_nbytes = -1

        while True:
            events = sel.select()
            for key, _ in events:
                rank = key.data
                sock = key.fileobj
                try:
                    chunk = sock.recv(65536)
                except OSError:
                    return 0
                if not chunk:
                    return 0
                rb = rbufs[rank]
                rb.extend(chunk)
                while len(rb) >= _HDR.size:
                    r_seq, r_nbytes = _HDR.unpack_from(rb, 0)
                    frame_len = _HDR.size + r_nbytes
                    if len(rb) < frame_len:
                        break
                    if r_seq != cur_seq:
                        raise RuntimeError(
                            f"DP sync star hub: rank {rank} sent seq {r_seq}, expected {cur_seq}"
                        )
                    if cur_nbytes == -1:
                        cur_nbytes = r_nbytes
                    elif r_nbytes != cur_nbytes:
                        raise RuntimeError(
                            f"DP sync star hub: rank {rank} sent {r_nbytes}B, expected {cur_nbytes}B"
                        )
                    if slots[rank] is not None:
                        raise RuntimeError(
                            f"DP sync star hub: duplicate frame from rank {rank} for seq {cur_seq}"
                        )
                    slots[rank] = bytes(rb[_HDR.size : frame_len])
                    del rb[:frame_len]
                    received += 1
                    if received == num_ranks:
                        out = _HDR.pack(cur_seq, num_ranks * cur_nbytes) + b"".join(slots)  # type: ignore[arg-type]
                        try:
                            for dst in broadcast_socks:
                                dst.sendall(out)
                        except OSError:
                            return 0
                        slots = [None] * num_ranks
                        received = 0
                        cur_nbytes = -1
                        cur_seq = (cur_seq + 1) & 0xFFFFFFFF
    except (EOFError, BrokenPipeError, ConnectionResetError, KeyboardInterrupt):
        return 0
    finally:
        sel.close()
        if listener is not None:
            try:
                listener.close()
            except OSError:
                pass
        for s in ordered_socks:
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass


def main(argv: List[str]) -> int:
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    if len(argv) < 2:
        sys.stderr.write("usage: _dp_sync_star_hub.py <num_ranks> [bind_host] [parent_pid]\n")
        return 2
    num_ranks = int(argv[1])
    bind_host = argv[2] if len(argv) >= 3 else "0.0.0.0"
    parent_pid = int(argv[3]) if len(argv) >= 4 else None
    _arm_parent_death_signal(parent_pid)
    return run_hub(num_ranks, bind_host)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
