# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""EvolvingInfra decoupled Shared KV Memory package.

Single source of truth for:
- Cluster-wide Mooncake GPUDirect IB RDMA Shared L2 (``storage/mooncake_store/``)
- Standalone C++ Mooncake segment daemon (``evolving_infra.memory.segment``)
- Unified radix cache, SWA checkpointing/replay, and D->P delta output sharing
  (``unified_radix_cache.py``, ``unified_cache/``)
- Agent-aware branch retention (``unified_cache/session_ref_tracker.py``, ``retention_order.py``)
- Host-memory dedup pools and paged/SWA allocators (``pool_host/``, ``allocator/``)

When ``decoupled_engine`` is importable, submodule imports under
``evolving_infra.memory.<sub...>`` (except the standalone ``segment`` daemon)
alias directly to the exact same ``sys.modules`` object as
``decoupled_engine.srt.mem_cache.<sub...>`` so registries, ``isinstance`` checks,
and test monkeypatches remain 100% consistent.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys

_PREFIX = __name__ + "."
_ENGINE_PREFIX = "decoupled_engine.srt.mem_cache."
_STANDALONE_SUBMODULES = frozenset({"segment"})


class _CanonicalMemoryAliasLoader(importlib.abc.Loader):
    def __init__(self, target_name: str) -> None:
        self._target_name = target_name

    def create_module(self, spec):
        mod = importlib.import_module(self._target_name)
        sys.modules[spec.name] = mod
        return mod

    def exec_module(self, module) -> None:
        return None


class _CanonicalMemoryAliasFinder(importlib.abc.MetaPathFinder):
    def __init__(self) -> None:
        self._resolving: set[str] = set()

    def find_spec(self, fullname: str, path=None, target=None):
        del path, target
        if not fullname.startswith(_PREFIX) or fullname in self._resolving:
            return None
        sub = fullname[len(_PREFIX) :]
        if sub.split(".", 1)[0] in _STANDALONE_SUBMODULES:
            return None
        if importlib.util.find_spec("decoupled_engine") is None:
            return None
        engine_name = _ENGINE_PREFIX + sub
        self._resolving.add(fullname)
        try:
            target_spec = importlib.util.find_spec(engine_name)
        finally:
            self._resolving.discard(fullname)
        if target_spec is None:
            return None
        return importlib.machinery.ModuleSpec(
            name=fullname,
            loader=_CanonicalMemoryAliasLoader(engine_name),
            origin=target_spec.origin,
            is_package=target_spec.submodule_search_locations is not None,
        )


def _install_alias_finder() -> None:
    if not any(isinstance(f, _CanonicalMemoryAliasFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _CanonicalMemoryAliasFinder())


_install_alias_finder()
