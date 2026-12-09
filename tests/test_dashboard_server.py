"""Exercise local command authorization and lifecycle without running paid APIs."""
import http.client
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch, Mock

from scripts.dashboard_server import DashboardServer
from single_run import single_run_lock


class DashboardServerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / 'output').mkdir()
        (self.root / 'output/dashboard_pro.html').write_text('<html><head></head><body>card</body></html>')
        self.server = DashboardServer(('127.0.0.1', 0), self.root)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.tmp.cleanup()

    def request(self, method, path, headers=None):
        conn = http.client.HTTPConnection('127.0.0.1', self.server.server_port)
        conn.request(method, path, headers=headers or {})
        response = conn.getresponse()
        result = response.status, response.read().decode()
        conn.close()
        return result

    def auth(self):
        return {'Origin': self.server.origin, 'X-Runner-Token': self.server.token}

    def test_page_injects_ephemeral_token_without_changing_snapshot(self):
        code, html = self.request('GET', '/')
        self.assertEqual(code, 200)
        self.assertIn(self.server.token, html)
        self.assertNotIn(self.server.token, (self.root / 'output/dashboard_pro.html').read_text())
        self.assertEqual(self.request('GET', '/models/secret')[0], 404)
        self.assertEqual(self.request('GET', '/api/status', {'Host': 'attacker.example'})[0], 403)

    def test_current_and_retired_html_urls_serve_the_new_dashboard(self):
        for path in ('/dashboard_pro.html', '/output/dashboard_pro.html',
                     '/dashboard_latest.html', '/output/dashboard_latest.html'):
            with self.subTest(path=path):
                code, html = self.request('GET', path)
                self.assertEqual(code, 200)
                self.assertIn('<body>card</body>', html)
                self.assertIn(self.server.token, html)

    def test_version_changes_when_a_new_dashboard_is_built(self):
        page = self.root / 'output/dashboard_pro.html'
        page.write_text('<head><meta name="dashboard-version" content="' + 'a'*64 + '"></head>')
        self.assertEqual(json.loads(self.request('GET', '/api/version')[1])['version'], 'a'*64)
        page.write_text('<head><meta name="dashboard-version" content="' + 'b'*64 + '"></head>')
        self.assertEqual(json.loads(self.request('GET', '/api/version')[1])['version'], 'b'*64)
        self.assertEqual(self.request('GET', '/api/version', {'Host':'attacker.example'})[0], 403)

    def test_post_requires_host_origin_token_and_fixed_route(self):
        for headers in ({}, {'Origin': self.server.origin},
                        {**self.auth(), 'Origin': 'https://attacker.example'},
                        {**self.auth(), 'Host': 'attacker.example'}):
            self.assertEqual(self.request('POST', '/api/picks', headers)[0], 403)
        self.assertEqual(self.request('POST', '/api/arbitrary', self.auth())[0], 404)

    def test_command_start_duplicate_and_pipeline_busy(self):
        with single_run_lock(self.root / 'logs/run_daily.lock'):
            code, state = self.request('POST', '/api/picks', self.auth())
            self.assertEqual(code, 409)
            self.assertEqual(json.loads(state)['status'], 'busy')
        with patch('scripts.dashboard_server.threading.Thread') as worker:
            self.assertTrue(self.server.start_picks())
            self.assertFalse(self.server.start_picks())
            worker.assert_called_once()
        self.assertEqual(self.request('POST', '/api/picks', self.auth())[0], 409)

    def test_fixed_operator_action_rebuild_and_error_reporting(self):
        for code in (0, 75):
            with self.subTest(code=code), patch('scripts.dashboard_server.subprocess.run',
                                              side_effect=[Mock(returncode=code), Mock(returncode=0)]) as run:
                self.server.run_picks()
                self.assertEqual(run.call_args_list[0].args[0][-2:], ['-Action', 'PicksNow'])
                self.assertTrue(run.call_args_list[1].args[0][-1].endswith('build_dashboard.py'))
                self.assertEqual(self.server.state['status'], 'success' if code == 0 else 'error')
                self.assertEqual(self.request('GET', '/api/log')[0], 200)

    def test_rebuild_failure_and_launch_exception_are_visible(self):
        with patch('scripts.dashboard_server.subprocess.run',
                   side_effect=[Mock(returncode=0), Mock(returncode=1)]):
            self.server.run_picks()
        self.assertEqual(self.server.state['status'], 'error')
        with patch('scripts.dashboard_server.subprocess.run', side_effect=OSError('missing executable')):
            self.server.run_picks()
        self.assertIn('missing executable', self.server.state['message'])

    def test_launch_failure_still_rebuilds_and_retains_the_reason(self):
        with patch('scripts.dashboard_server.subprocess.run',
                   side_effect=[OSError('missing PowerShell'), Mock(returncode=0)]) as run:
            self.server.run_picks()
        self.assertEqual(run.call_count, 2)
        self.assertEqual(self.server.state['status'], 'error')
        self.assertIn('missing PowerShell', self.request('GET', '/api/log')[1])


if __name__ == '__main__':
    unittest.main()
