# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""A scheduler's load-snapshot write never waits for a reader's file lock.

The SHM load-snapshot file has one flock for all of a node's DP ranks (the writers) and the readers in other
processes (DataParallelController on dispatch, TokenizerManager for /v1/loads). On V4.1-Flash prefill (GB300 1P1D,
CC 512 sessions) a reader held LOCK_SH for ~0.6 s every ~5.5 s, and all four DP ranks waited in
ShmLoadSnapshotWriter.write() from their result processing with the GPU idle: 6-9% of the prefill worker's time.
The writer now takes the lock non-blocking and leaves a snapshot to the rank's next publish when the lock is busy.

Needs the engine (``decoupled_engine``); CPU only. A second open file description of the SHM file stands for the
reader in another process (flock locks conflict across descriptions, also within one process).
"""
import fcntl
import os
import threading

from decoupled_engine.srt.managers.load_snapshot import (
    LoadSnapshot,
    ShmLoadSnapshotReader,
    ShmLoadSnapshotWriter,
)


def _publish_in_thread(writer, snapshot):
    """write() on a thread, so a write that waits for the lock cannot hang the test."""
    done, out = threading.Event(), {}

    def run():
        out["ok"] = writer.write(snapshot)
        done.set()

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t, done, out


def test_write_leaves_the_snapshot_to_the_next_publish_while_a_reader_holds_the_lock(tmp_path):
    path = str(tmp_path / "loads.shm")
    writer = ShmLoadSnapshotWriter(path, dp_size=2, dp_rank=1)
    reader = ShmLoadSnapshotReader(path, dp_size=2)
    assert writer.write(LoadSnapshot(dp_rank=1, num_waiting_reqs=3)) is True
    assert reader.read(1).num_waiting_reqs == 3

    stalled_reader = os.open(path, os.O_RDONLY)
    fcntl.flock(stalled_reader, fcntl.LOCK_SH)
    try:
        t, done, out = _publish_in_thread(writer, LoadSnapshot(dp_rank=1, num_waiting_reqs=7))
        returned = done.wait(timeout=2.0)
    finally:
        fcntl.flock(stalled_reader, fcntl.LOCK_UN)  # also lets a waiting writer finish
        os.close(stalled_reader)
    t.join(timeout=5.0)
    assert returned, "write() waited for the reader's lock"
    assert out["ok"] is False
    assert (writer.busy_skips, writer.writes) == (1, 1)
    # The slot still holds the last written snapshot, whole.
    assert reader.read(1).num_waiting_reqs == 3

    # The next publish writes the state current then.
    assert writer.write(LoadSnapshot(dp_rank=1, num_waiting_reqs=9)) is True
    assert reader.read(1).num_waiting_reqs == 9
    # Rank 0's slot was never written.
    assert [(s.dp_rank, s.num_waiting_reqs) for s in reader.read_all()] == [(1, 9)]


def test_a_writer_holding_the_lock_does_not_stall_another_rank(tmp_path):
    path = str(tmp_path / "loads.shm")
    rank0 = ShmLoadSnapshotWriter(path, dp_size=2, dp_rank=0)
    rank1 = ShmLoadSnapshotWriter(path, dp_size=2, dp_rank=1)
    fcntl.flock(rank0.fd, fcntl.LOCK_EX)  # rank 0 mid-write
    try:
        t, done, out = _publish_in_thread(rank1, LoadSnapshot(dp_rank=1, num_running_reqs=4))
        returned = done.wait(timeout=2.0)
    finally:
        fcntl.flock(rank0.fd, fcntl.LOCK_UN)
    t.join(timeout=5.0)
    assert returned and out["ok"] is False
    assert rank1.write(LoadSnapshot(dp_rank=1, num_running_reqs=5)) is True
    assert ShmLoadSnapshotReader(path, dp_size=2).read(1).num_running_reqs == 5
