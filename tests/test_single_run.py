"""Real cross-process lock contention, exception/crash release and entry-point guard."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import run_daily
from single_run import AlreadyRunningError, single_run_lock


ROOT = Path(__file__).resolve().parents[1]


class SingleRunTests(unittest.TestCase):
    def child(self, path, crash=False):
        code = ('from single_run import single_run_lock\nimport os,sys\n'
                'with single_run_lock(sys.argv[1]):\n'
                ' print("LOCKED",flush=True)\n'
                + (' os._exit(2)\n' if crash else ' sys.stdin.readline()\n'))
        return subprocess.Popen([sys.executable, '-u', '-c', code, str(path)], cwd=ROOT,
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def test_real_process_blocks_second_run_and_releases_after_exit(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'daily.lock'
            child = self.child(path)
            try:
                self.assertEqual(child.stdout.readline().strip(), 'LOCKED')
                with self.assertRaises(AlreadyRunningError):
                    with single_run_lock(path):
                        self.fail('Second process acquired lock')
            finally:
                child.communicate('\n', timeout=10)
            with single_run_lock(path):
                self.assertTrue(path.exists())

    def test_crash_and_exception_do_not_leave_a_stale_owner(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'daily.lock'
            child = self.child(path, crash=True)
            child.communicate(timeout=10)
            self.assertEqual(child.returncode, 2)
            with self.assertRaisesRegex(ValueError, 'test'):
                with single_run_lock(path):
                    raise ValueError('test')
            with single_run_lock(path):
                pass

    def test_main_refuses_contention_before_calling_any_pipeline_steps(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'logs/run_daily.lock'
            with single_run_lock(path), patch.object(run_daily, 'SCRIPT_DIR', Path(tmp)), \
                    patch.object(run_daily, '_run_pipeline') as body:
                self.assertEqual(run_daily.main(), 75)
                body.assert_not_called()
            with patch.object(run_daily, 'SCRIPT_DIR', Path(tmp)), \
                    patch.object(run_daily, '_run_pipeline', return_value=0) as body:
                self.assertEqual(run_daily.main(), 0)
                body.assert_called_once()


if __name__ == '__main__':
    unittest.main()
