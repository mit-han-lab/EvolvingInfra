# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: Apache-2.0
"""Launch a remote frontend: tokenizer workers on this host for an engine whose node 0 is elsewhere
(srt/entrypoints/remote_frontend.py).

    SGLANG_REMOTE_FRONTEND_OF=http://<node 0>:<port> SGLANG_REMOTE_FRONTEND_IP=<this host's IP> \\
    python -m decoupled_engine.launch_remote_frontend <node 0's engine arguments> \\
        --port <port> --tokenizer-worker-num <workers>
"""

import os
import sys

from decoupled_engine.srt.plugins import load_plugins
from decoupled_engine.srt.server_args import prepare_server_args
from decoupled_engine.srt.utils import kill_process_tree
from decoupled_engine.srt.utils.common import suppress_noisy_warnings

suppress_noisy_warnings()


def main(argv=None):
    load_plugins()
    server_args = prepare_server_args(sys.argv[1:] if argv is None else argv)

    from decoupled_engine.srt.entrypoints.remote_frontend import run_remote_frontend

    try:
        run_remote_frontend(server_args)
    finally:
        kill_process_tree(os.getpid(), include_parent=False)


if __name__ == "__main__":
    main()
