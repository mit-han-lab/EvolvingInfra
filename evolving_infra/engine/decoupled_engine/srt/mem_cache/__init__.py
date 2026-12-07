# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: Apache-2.0
"""Canonical bridge redirecting ``decoupled_engine.srt.mem_cache`` to ``evolving_infra/memory``.

EvolvingInfra decouples KV memory management (Mooncake Shared L2 GPUDirect RDMA,
unified radix cache, agent-aware branch retention, SWA checkpointing/replay, and
host dedup pools) into the top-level ``evolving_infra/memory/`` package. Setting
``__path__`` here gives every internal ``decoupled_engine.srt.mem_cache.*`` import
direct zero-overhead resolution to that single source of truth with zero duplication.
"""

from pathlib import Path

_MEMORY_DIR = Path(__file__).resolve().parents[4] / "memory"
if not _MEMORY_DIR.is_dir():
    raise ImportError(
        f"Decoupled memory package directory not found at {_MEMORY_DIR}. "
        "Ensure evolving_infra/memory/ is present alongside evolving_infra/engine/."
    )

__path__ = [str(_MEMORY_DIR)]
