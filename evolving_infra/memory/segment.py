# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Standalone C++ Mooncake Shared L2 DRAM segment daemon.

Runs outside every engine's Python GIL so all 12 nodes (both Prefill and Decode)
contribute pinned Host DRAM into one cluster-wide Mooncake Shared L2 pool served
purely by hardware RDMA NICs (0.0 ms interference on Decode or Prefill steps).
"""
from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import time

# Cap every Mooncake DMA-BUF / RDMA MR strictly below 4 GiB (Linux 6.17 guard).
os.environ.setdefault("MC_MAX_MR_SIZE", str(4 << 30))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [mooncake_segment] %(message)s",
)
logger = logging.getLogger("mooncake_segment")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--master", required=True, help="mooncake_master RPC host:port")
    p.add_argument("--host", required=True, help="local IP advertised to peers")
    p.add_argument(
        "--segment-gb",
        type=float,
        required=True,
        help="pinned host DRAM segment size in GiB contributed by this daemon",
    )
    p.add_argument("--protocol", default="rdma", choices=["rdma", "tcp"])
    p.add_argument("--device", default="", help="comma-separated RDMA NIC name(s)")
    p.add_argument(
        "--metadata-server",
        default="P2PHANDSHAKE",
        help="Mooncake TransferEngine metadata server (default: P2PHANDSHAKE)",
    )
    p.add_argument(
        "--local-buffer-mb",
        type=int,
        default=16,
        help="local staging buffer in MiB (default: 16)",
    )
    p.add_argument(
        "--retries",
        type=int,
        default=60,
        help="setup retry attempts while waiting for mooncake_master",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    # Import torch first so libcudart is loaded before mooncake.store on CUDA nodes.
    try:
        import torch  # noqa: F401
    except Exception:
        pass
    from mooncake.store import MooncakeDistributedStore

    segment_bytes = int(round(args.segment_gb * (1 << 30)))
    local_buf_bytes = max(1, args.local_buffer_mb) * (1 << 20)
    if segment_bytes <= 0:
        raise ValueError(f"--segment-gb must be positive, got {args.segment_gb}")

    stop_requested = False

    def _handle_signal(signum, _frame):
        nonlocal stop_requested
        logger.info("Received signal %d, shutting down segment daemon", signum)
        stop_requested = True

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    store = MooncakeDistributedStore()
    rc = -1
    for attempt in range(1, args.retries + 1):
        if stop_requested:
            return 0
        rc = store.setup(
            args.host,
            args.metadata_server,
            segment_bytes,
            local_buf_bytes,
            args.protocol,
            args.device,
            args.master,
        )
        if rc == 0:
            break
        logger.warning(
            "MooncakeDistributedStore.setup failed rc=%d (attempt %d/%d); retrying in 2s",
            rc,
            attempt,
            args.retries,
        )
        time.sleep(2.0)

    if rc != 0:
        logger.error("Failed to mount Mooncake segment after %d attempts (rc=%d)", args.retries, rc)
        return 1

    logger.info(
        "Mounted %.2f GiB Shared L2 segment on host=%s device=%r protocol=%s -> master=%s",
        segment_bytes / (1 << 30),
        args.host,
        args.device,
        args.protocol,
        args.master,
    )
    while not stop_requested:
        time.sleep(1.0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
