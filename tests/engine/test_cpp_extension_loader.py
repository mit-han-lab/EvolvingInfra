"""The JIT extension loader builds each source state once and never rewrites a
finished build.

A decode rank died of SIGBUS when a sibling rank's load re-ran ninja, which
relinked the .so the rank had mapped (on NFS the old file was deleted). A
finished build must be imported without ninja, and two checkouts of the same
code must share one build.
"""

import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from decoupled_engine.srt.utils import cpp_extension_loader as loader

SOURCE = textwrap.dedent(
    """
    #include <pybind11/pybind11.h>
    #include "answer.h"
    PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("answer", &answer); }
    """
)
HEADER = '#include "value.h"\ninline int answer() { return VALUE; }\n'
VALUE = "#define VALUE 42\n"
FLAGS = [["-O1"], None, None]

LOAD = textwrap.dedent(
    """
    import sys
    from decoupled_engine.srt.utils.cpp_extension_loader import load_extension_with_recovery
    module = load_extension_with_recovery(
        name="ei_loader_probe", sources=[sys.argv[1]], extra_cflags=["-O1"], with_cuda=False
    )
    print(module.answer(), module.__file__)
    """
)


def _checkout(directory: Path) -> list[str]:
    directory.mkdir(parents=True)
    (directory / "ext.cpp").write_text(SOURCE)
    (directory / "answer.h").write_text(HEADER)
    (directory / "value.h").write_text(VALUE)
    return [str(directory / "ext.cpp")]


def test_key_ignores_paths_and_tracks_flags_and_local_headers(tmp_path):
    a = _checkout(tmp_path / "a")
    b = _checkout(tmp_path / "b")
    key = loader._build_key("ext", a, FLAGS, False)
    assert loader._build_key("ext", b, FLAGS, False) == key
    assert loader._build_key("ext", a, [["-O2"], None, None], False) != key
    # A header included through another local header.
    (tmp_path / "b" / "value.h").write_text("#define VALUE 7\n")
    assert loader._build_key("ext", b, FLAGS, False) != key


@pytest.mark.skipif(
    shutil.which("ninja") is None or shutil.which("c++") is None,
    reason="needs ninja and a C++ compiler",
)
def test_finished_build_is_imported_without_ninja(tmp_path):
    env = dict(os.environ, TORCH_EXTENSIONS_DIR=str(tmp_path / "extensions"))
    first = _checkout(tmp_path / "a")
    second = _checkout(tmp_path / "b")

    def load(sources: list[str]) -> Path:
        out = subprocess.run(
            [sys.executable, "-c", LOAD, sources[0]],
            env=env,
            capture_output=True,
            text=True,
            timeout=900,
        )
        assert out.returncode == 0, out.stderr[-4000:]
        answer, path = out.stdout.split()[-2:]
        assert answer == "42"
        return Path(path)

    so = load(first)
    built = so.stat()
    ninja_log = (so.parent / ".ninja_log").read_bytes()
    # A second process, then a second checkout of the same code: before the fix
    # the first re-ran ninja and relinked the .so (ninja 1.12 logs the build's
    # start time as its mtime), and the second rebuilt it for the new path.
    for sources in (first, second):
        assert load(sources) == so
    after = so.stat()
    assert (after.st_ino, after.st_mtime_ns) == (built.st_ino, built.st_mtime_ns)
    assert (so.parent / ".ninja_log").read_bytes() == ninja_log
