"""``torch.utils.cpp_extension.load`` behind a lock that dead processes release,
with every build written once.

torch guards a JIT build with a ``lock`` file and waits while it exists, so a
process killed mid-build leaves every later loader spinning forever. The flock
here is released by the kernel when its holder dies; under it, a leftover torch
lock can only be stale and is removed before loading.

A built .so must not be rewritten while other processes have it mapped. The
linker deletes its output before writing it, and on NFS a process that had the
old file mapped dies of SIGBUS at its next page-in of it (a decode rank, 15 min
after a sibling rank's load relinked the .so). torch's ``load`` runs ninja on
every call, and ninja relinks more often than the code changes:
- ninja 1.12 logs a build's start time as its outputs' mtime, so the first run
  after a fresh build relinks the .so once;
- another checkout of the same code changes the source path in build.ninja and
  rebuilds everything.
So each build gets its own directory, named by what it is built from (source
and local header contents, flags, toolchain, torch, Python, machine). Only the
first process builds there, through torch; later ones import the finished .so
directly, without ninja. A broken build is removed and rebuilt as before.
"""

from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import logging
import os
import platform
import re
import shutil
import socket
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence

import torch

logger = logging.getLogger(__name__)

# Written into a build directory once its .so was built and imported.
_COMPLETE_MARKER = ".decoupled_engine.complete"
# `#include "x"`: searched next to the including file first, so these are the
# local headers ninja tracked through its depfiles.
_LOCAL_INCLUDE = re.compile(rb'^[ \t]*#[ \t]*include[ \t]*"([^"\n]+)"', re.MULTILINE)
# Environment that changes torch's compile or link commands.
_BUILD_ENV = ("CC", "CXX", "TORCH_CUDA_ARCH_LIST", "PYTORCH_ROCM_ARCH")


def _get_build_directory(name: str) -> Path:
    try:
        from torch.utils.cpp_extension import _get_build_directory

        return Path(_get_build_directory(name, False))
    except (ImportError, AttributeError):
        from torch.utils.cpp_extension import get_default_build_root

        root = os.environ.get("TORCH_EXTENSIONS_DIR") or get_default_build_root()
        if "TORCH_EXTENSIONS_DIR" not in os.environ:
            cu_str = (
                "cpu"
                if torch.version.cuda is None
                else f"cu{torch.version.cuda.replace('.', '')}"
            )
            py_str = (
                f"py{sys.version_info.major}{sys.version_info.minor}"
                f"{getattr(sys, 'abiflags', '')}"
            )
            root = os.path.join(root, f"{py_str}_{cu_str}")
        return Path(root) / name


def _source_closure(sources: Sequence[str]) -> list[tuple[str, bytes]]:
    """Each source (by file name) and each local header it includes, directly
    or through other local headers (by include spelling), with its contents.

    Paths are left out, so two checkouts of the same code share one build.
    """
    closure: list[tuple[str, bytes]] = []
    seen: set[Path] = set()
    pending = [(Path(source).name, Path(source)) for source in sources]
    while pending:
        label, path = pending.pop(0)
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        data = resolved.read_bytes()
        closure.append((label, data))
        for match in _LOCAL_INCLUDE.finditer(data):
            spelling = match.group(1).decode("utf-8", "surrogateescape")
            header = resolved.parent / spelling
            if header.is_file():
                pending.append((spelling, header))
    return closure


def _visible_device_archs() -> str:
    try:
        if torch.cuda.is_available():
            return repr(
                sorted(
                    {
                        torch.cuda.get_device_capability(i)
                        for i in range(torch.cuda.device_count())
                    }
                )
            )
    except Exception:  # noqa: BLE001 - a key input, not a requirement
        pass
    return ""


def _build_key(
    name: str,
    sources: Sequence[str],
    flags: Sequence[Any],
    with_cuda: bool | None,
) -> str:
    digest = hashlib.sha256()

    def add(*parts: Any) -> None:
        for part in parts:
            data = part if isinstance(part, bytes) else repr(part).encode()
            digest.update(len(data).to_bytes(8, "little"))
            digest.update(data)

    add(name, list(flags), with_cuda)
    for label, data in _source_closure(sources):
        add(label, data)
    add(
        torch.__version__,
        torch.version.cuda,
        getattr(torch.version, "hip", None),
        sys.implementation.cache_tag,
        platform.machine(),
    )
    for var in _BUILD_ENV:
        add(var, os.environ.get(var))
    device_code = with_cuda or (
        with_cuda is None and any(s.endswith((".cu", ".cuh")) for s in sources)
    )
    if device_code and "TORCH_CUDA_ARCH_LIST" not in os.environ:
        # torch compiles for the visible devices' architectures then.
        add(_visible_device_archs())
    return digest.hexdigest()[:16]


def _is_recoverable_load_error(
    exc: BaseException, name: str, build_directory: Path
) -> bool:
    message = str(exc).lower()
    current = exc.__cause__ or exc.__context__
    while current is not None:
        message += f"\n{current}".lower()
        current = current.__cause__ or current.__context__

    if any(
        marker in message
        for marker in (
            "error building extension",
            "error compiling objects for extension",
            "ninja",
            "nvcc",
            "gcc",
            "g++",
            "fatal error:",
            "compilation terminated",
        )
    ):
        return False

    if not any(
        marker in message
        for marker in (str(build_directory / f"{name}.so").lower(), f"{name}.so")
    ):
        return False

    return any(
        marker in message
        for marker in (
            "undefined symbol",
            "cannot open shared object file",
            "no such file or directory",
            "file too short",
            "invalid elf header",
            "wrong elf class",
            "elf load command",
            "dlopen",
            "version `glibcxx",
        )
    )


@contextmanager
def _extension_build_lock(build_directory: Path) -> Iterator[None]:
    """Serialize builds and discard PyTorch lock files left by dead processes."""
    build_directory.parent.mkdir(parents=True, exist_ok=True)
    lock_path = build_directory.parent / f".{build_directory.name}.decoupled_engine.lock"
    with lock_path.open("a+") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            torch_lock_path = build_directory / "lock"
            if torch_lock_path.exists():
                logger.warning(
                    "Removing stale PyTorch extension lock for %s at %s",
                    build_directory.name,
                    torch_lock_path,
                )
                torch_lock_path.unlink(missing_ok=True)
            build_directory.mkdir(parents=True, exist_ok=True)
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _import_built_module(name: str, build_directory: Path) -> Any:
    """Import ``<name>.so`` from a finished build, as torch's load does at its end."""
    path = build_directory / f"{name}.so"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _mark_complete(build_directory: Path, key: str) -> None:
    marker = build_directory / _COMPLETE_MARKER
    tmp = build_directory / f"{_COMPLETE_MARKER}.{socket.gethostname()}.{os.getpid()}"
    tmp.write_text(f"{key} {socket.gethostname()} {os.getpid()}\n")
    os.replace(tmp, marker)


def load_extension_with_recovery(
    name: str,
    sources: Sequence[str],
    extra_cflags: Sequence[str] | None = None,
    extra_cuda_cflags: Sequence[str] | None = None,
    extra_ldflags: Sequence[str] | None = None,
    with_cuda: bool | None = None,
    verbose: bool = False,
) -> Any:
    from torch.utils.cpp_extension import load

    load_kwargs = {
        "name": name,
        "sources": list(sources),
        "extra_cflags": None if extra_cflags is None else list(extra_cflags),
        "extra_cuda_cflags": (
            None if extra_cuda_cflags is None else list(extra_cuda_cflags)
        ),
        "extra_ldflags": None if extra_ldflags is None else list(extra_ldflags),
        "with_cuda": with_cuda,
        "verbose": verbose,
    }
    key = _build_key(
        name,
        load_kwargs["sources"],
        [
            load_kwargs["extra_cflags"],
            load_kwargs["extra_cuda_cflags"],
            load_kwargs["extra_ldflags"],
        ],
        with_cuda,
    )
    build_directory = _get_build_directory(f"{name}-{key}")
    load_kwargs["build_directory"] = str(build_directory)

    def rebuild(exc: BaseException) -> Any:
        logger.warning(
            "Detected a stale or broken JIT extension for %s at %s (%s); clearing "
            "its cache and retrying once.",
            name,
            build_directory,
            exc,
        )
        sys.modules.pop(name, None)
        if build_directory.exists():
            shutil.rmtree(build_directory)
        build_directory.mkdir(parents=True)
        module = load(**load_kwargs)
        _mark_complete(build_directory, key)
        return module

    with _extension_build_lock(build_directory):
        if (build_directory / _COMPLETE_MARKER).exists():
            try:
                return _import_built_module(name, build_directory)
            except Exception as exc:
                if not _is_recoverable_load_error(exc, name, build_directory):
                    raise
                return rebuild(exc)
        try:
            module = load(**load_kwargs)
        except Exception as exc:
            if not _is_recoverable_load_error(exc, name, build_directory):
                raise
            return rebuild(exc)
        _mark_complete(build_directory, key)
        return module


__all__ = ["load_extension_with_recovery"]
