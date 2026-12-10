# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Exercise the supervisor's HTTP contract, including Dynamo's empty health body, and the
query adapters it starts."""
import http.server
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock
import urllib.error

from evolving_infra.router.indexer import services
from evolving_infra.router.indexer.services import request

BRIDGE = 'evolving_infra.router.indexer.kv_event_bridge'


def fake_children(output, spawned):
    """A Popen stand-in: each event bridge reports the endpoints it bound (the n-th child binds ports
    40000 + 2n and 40001 + 2n), and every child stays up until the supervisor is ready, then exits."""

    class Child:
        def __init__(self, args, **kwargs):
            spawned.append(args)
            self.pid, self.returncode = len(spawned), None
            if BRIDGE in args:
                n = len(spawned)
                Path(args[args.index('--stats-file') + 1]).write_text(json.dumps(dict(
                    state='ready', downstream_pub=f'tcp://127.0.0.1:{40000 + 2 * n}',
                    downstream_replay=f'tcp://127.0.0.1:{40001 + 2 * n}')))

        def poll(self):
            return 0 if (output / 'ready.json').exists() else None

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return 0

    return Child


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
        cfg = dict(model_name='m', block_size=64, eagle=False, indexer_port=8090, query_port=8091,
                   query_processes=3, workers=[dict(instance_id=1, events_endpoint='tcp://h:1', replay_endpoint='tcp://h:2')])
        with mock.patch.object(services.subprocess, 'Popen', fake_children(output, spawned)), \
                mock.patch.object(services, 'request', lambda url, body=None: {}):
            with self.assertRaises(RuntimeError):
                services.run(cfg, output)
        adapters = [args for args in spawned if 'evolving_infra.router.indexer.eagle_indexer_query' in args]
        self.assertEqual(len(adapters), 3)
        for args in adapters:
            self.assertEqual(args[args.index('--port') + 1], '8091')
            self.assertIn('--reuse-port', args)


class BridgePorts(unittest.TestCase):
    def test_bridges_bind_os_assigned_ports_and_the_indexer_gets_the_bound_endpoints(self):
        # A fixed bridge port (26100 + 2k) failed to bind when another process held it at start-up, and
        # the one dead bridge stopped the whole directory.
        output = Path(tempfile.mkdtemp()) / 'indexer'
        spawned, registered = [], []

        def fake_request(url, body=None):
            if url.endswith('/register'):
                registered.append(body)
            return {}

        cfg = dict(model_name='m', block_size=64, eagle=False, indexer_port=8090, query_port=8091, query_processes=1,
                   workers=[dict(instance_id=i, events_endpoint=f'tcp://h:{i}', replay_endpoint=f'tcp://h:{i + 1}')
                            for i in (1, 3)])
        with mock.patch.object(services.subprocess, 'Popen', fake_children(output, spawned)), \
                mock.patch.object(services, 'request', fake_request):
            with self.assertRaises(RuntimeError):
                services.run(cfg, output)
        bridges = [args for args in spawned if BRIDGE in args]
        self.assertEqual(len(bridges), 2)
        for args in bridges:
            self.assertEqual(args[args.index('--downstream-pub') + 1], 'tcp://127.0.0.1:*')
            self.assertEqual(args[args.index('--downstream-replay') + 1], 'tcp://127.0.0.1:*')
        self.assertEqual([(r['instance_id'], r['endpoint'], r['replay_endpoint']) for r in registered],
                         [(1, 'tcp://127.0.0.1:40002', 'tcp://127.0.0.1:40003'),
                          (3, 'tcp://127.0.0.1:40004', 'tcp://127.0.0.1:40005')])

    def test_a_bridge_that_failed_to_start_stops_the_supervisor_with_its_name(self):
        stats = Path(tempfile.mkdtemp()) / 'bridge-7-stats.json'
        stats.write_text(json.dumps(dict(state='failed', errors=1)))
        with self.assertRaisesRegex(RuntimeError, 'bridge-7-stats.json'):
            services.bridge_endpoints(stats, lambda: None)
        stats.write_text(json.dumps(dict(state='starting')))
        with self.assertRaises(TimeoutError):
            services.bridge_endpoints(stats, lambda: None, timeout_s=0.05, poll_s=0.01)


if __name__ == '__main__':
    unittest.main()
