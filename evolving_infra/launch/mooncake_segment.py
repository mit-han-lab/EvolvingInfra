# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Compatibility shim for ``evolving_infra.memory.segment``.

The standalone C++ Mooncake Shared L2 DRAM segment daemon now lives in
``evolving_infra/memory/segment.py``. This module preserves
``python -m evolving_infra.launch.mooncake_segment`` and direct imports.
"""

import sys

from evolving_infra.memory.segment import logger, main, parse_args

__all__ = ["logger", "main", "parse_args"]

if __name__ == "__main__":
    sys.exit(main())
