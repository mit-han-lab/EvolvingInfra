# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Exercise the supervisor's HTTP contract, including Dynamo's empty health body, and the
query adapters it starts."""
import http.server
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock
import urllib.error

from evolving_infra.router.indexer import services
from evolving_infra.router.indexer.services import request


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(503 if self.path == '/unhealthy' else 200)
        self.end_headers()
        if self.path == '/registration':
            self.wfile.write(b'{"registered":true}')
        elif self.path == '/invalid':
            self.wfile.write(b'not-json')

    def log_message(self, *args):
        pass


class HealthContract(unittest.TestCase):
    def test_empty_health_and_json_registration_with_failure_propagation(self):
        server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f'http://127.0.0.1:{server.server_port}'
        try:
            self.assertIsNone(request(base + '/health'))
            self.assertEqual(request(base + '/registration'), {'registered': True})
            with self.assertRaises(urllib.error.HTTPError):
                request(base + '/unhealthy')
            with self.assertRaises(ValueError):
                request(base + '/invalid')
        finally:
            server.shutdown()
            thread.join()
            server.server_close()


class QueryAdapters(unittest.TestCase):
    def test_the_query_adapters_share_the_query_port(self):
        output = Path(tempfile.mkdtemp()) / 'indexer'
        spawned = []

        class Child:
            def __init__(self, args, **kwargs):
                spawned.append(args)
                self.pid, self.returncode = len(spawned), None

            def poll(self):
                # The children stay up until the supervisor is ready, then one exits and ends the run.
                return 0 if (output / 'ready.json').exists() else None

            def terminate(self):
                pass

            def wait(self, timeout=None):
                return 0

        cfg = dict(model_name='m', block_size=64, eagle=False, indexer_port=8090, query_port=8091,
                   query_processes=3, workers=[dict(instance_id=1, events_endpoint='tcp://h:1', replay_endpoint='tcp://h:2',
                                                    bridge_pub_port=26100, bridge_replay_port=26101)])
        with mock.patch.object(services.subprocess, 'Popen', Child), \
                mock.patch.object(services, 'request', lambda url, body=None: {}):
            with self.assertRaises(RuntimeError):
                services.run(cfg, output)
        adapters = [args for args in spawned if 'evolving_infra.router.indexer.eagle_indexer_query' in args]
        self.assertEqual(len(adapters), 3)
        for args in adapters:
            self.assertEqual(args[args.index('--port') + 1], '8091')
            self.assertIn('--reuse-port', args)


if __name__ == '__main__':
    unittest.main()
