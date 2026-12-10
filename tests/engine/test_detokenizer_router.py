# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: Apache-2.0
"""MultiDetokenizerRouter: the detokenizer worker each scheduler output goes to
(srt/managers/multi_tokenizer_mixin.py, detokenizer_worker_num > 1).

Needs the engine (``decoupled_engine``); skips without it.
"""
import hashlib
import zlib
from collections import Counter
from types import SimpleNamespace

import pytest

pytest.importorskip("decoupled_engine")

from decoupled_engine.srt.managers import multi_tokenizer_mixin as mtm  # noqa: E402


def _router(n=6):
    router = object.__new__(mtm.MultiDetokenizerRouter)
    router.ipc_name_list = [f"ipc:///tmp/detokenizer-{i}" for i in range(n)]
    router.num_workers = n
    return router


def test_all_outputs_of_one_rid_go_to_one_detokenizer():
    router = _router()
    for rid in ("opx_3f2a", "opx_77c1", "rid_0"):
        picks = {router._pick_for(ipc, rid) for ipc in ("tcp://10.0.0.2:41000", "tcp://10.0.0.3:35207",
                                                        "ipc:///tmp/w0", None)}
        assert len(picks) == 1


def test_one_tokenizer_workers_requests_spread_over_all_detokenizers():
    # Pinned by tokenizer worker, one of 6 detokenizers took 15 of a c=3072 run's 42 workers
    # (remote workers are named tcp://<host>:<random port>), ran at 1.27 cores and held first
    # tokens 3-5 s. By rid, every worker's requests spread evenly.
    router = _router()
    rids = [f"opx_{hashlib.sha256(str(i).encode()).hexdigest()}" for i in range(6000)]  # like the client's
    counts = Counter(router._pick_for("tcp://10.0.0.2:41000", rid) for rid in rids)
    assert set(counts) == set(router.ipc_name_list)
    assert max(counts.values()) < 1150 and min(counts.values()) > 850


def test_an_output_without_a_rid_goes_by_its_tokenizer_worker():
    router = _router()
    ipc = "tcp://10.0.0.2:41000"
    assert router._pick_for(ipc, None) == router.ipc_name_list[zlib.crc32(ipc.encode()) % 6]


def test_a_batch_goes_out_grouped_by_the_detokenizer_of_each_items_rid(monkeypatch):
    # _send_batch keys its split (_split_batch_by_key, unchanged here: it keeps each item's own
    # http_worker_ipc) by detokenizer; the key is now the rid's, so one worker's items may part.
    router = _router()
    rids = [f"opx_{i:04d}" for i in range(24)]
    ipcs = [f"tcp://10.0.0.{2 + i % 3}:4100{i % 3}" for i in range(24)]
    batch = SimpleNamespace(rids=rids, http_worker_ipcs=ipcs)
    sent = []

    def split(output, keys):
        groups = {}
        for i, k in enumerate(keys):
            groups.setdefault(k, []).append(i)
        return [(k, [(rids[i], ipcs[i]) for i in idx]) for k, idx in groups.items()]

    monkeypatch.setattr(mtm, "_split_batch_by_key", split)
    monkeypatch.setattr(router, "_send", lambda target, out: sent.append((target, out)), raising=False)
    router._send_batch(batch)
    assert sorted(item for _, out in sent for item in out) == sorted(zip(rids, ipcs))
    for target, out in sent:
        assert all(router._pick_for(None, rid) == target for rid, _ in out)
    assert len(sent) > 1
