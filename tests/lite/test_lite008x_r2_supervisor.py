"""Small stdlib process fixtures only. Direct execution avoids unrelated conftest."""
import dataclasses
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments import lite008x_r2_supervisor as s

CACHE = Path(os.environ.get('LITE008X_R2_TEST_CACHE', str(Path.home()/'.cache/memorilla-lite/LITE-008X-R2-supervisor')))
CACHE.mkdir(parents=True, exist_ok=True)
RUN = Path(tempfile.mkdtemp(prefix='qualification-', dir=CACHE))
RESULTS = []

class SupervisorTests(unittest.TestCase):
    def case(self, name, code, expected='COMPLETED', sampler=s.sample, **limits):
        bound = dataclasses.replace(s.Limits(hard_seconds=2, soft_seconds=1, available_bytes=1), **limits)
        r = s.run([sys.executable, '-c', code], RUN/name, limits=bound, sampler=sampler)
        RESULTS.append(dict(name=name, state=r['state'], reason=r['reason'], raw=str(RUN/name/'result.json')))
        self.assertEqual(r['state'], expected, r)
        self.assertTrue(r['child_reaped'])
        self.assertFalse(r['live_group_survivors'])
        self.assertIsNotNone(r['wait4'])
        self.assertTrue((RUN/name/'result.json').is_file())
        return r

    def test_normal_short(self):
        r = self.case('normal_short', "print('short')")
        self.assertEqual([x['state'] for x in r['transitions']], ['PRECHECK','RUNNING','EXIT_DETECTED','FINALIZING','REAPED','COMPLETED'])

    def test_normal_long(self):
        r = self.case('normal_long', 'import time; time.sleep(.4)', soft_seconds=.1)
        self.assertTrue(r['soft_deadline_exceeded'])
        self.assertTrue(r['samples'])
        self.assertGreater(r['peak_vmhwm_bytes'], 0)

    def test_nonzero(self):
        r = self.case('nonzero', 'raise SystemExit(7)', 'FAILED')
        self.assertEqual(r['returncode'], 7)

    def test_hard_timeout(self):
        r = self.case('hard_timeout', 'import time; time.sleep(10)', 'TERMINATED_RESOURCE_LIMIT', hard_seconds=.15, soft_seconds=.1)
        self.assertEqual(r['reason'], 'hard_timeout')
        self.assertLess(r['wall_seconds'], 2)

    def test_simulated_rss(self):
        def high(pid):
            value = s.sample(pid)
            value['rss_bytes'] = 1073741825
            return value
        r = self.case('simulated_rss', 'import time; time.sleep(10)', 'TERMINATED_RESOURCE_LIMIT', sampler=high)
        self.assertEqual(r['reason'], 'rss')

    def test_active_telemetry_loss(self):
        def missing(pid):
            raise FileNotFoundError('injected active /proc loss')
        r = self.case('active_telemetry_loss', 'import time; time.sleep(10)', 'FAILED', sampler=missing)
        self.assertIn('active_telemetry_loss', r['reason'])

    def test_normal_disappearance(self):
        def missing_after_exit(pid):
            deadline = time.monotonic()+1
            while not s.exited(pid) and time.monotonic() < deadline:
                time.sleep(.002)
            raise FileNotFoundError('injected disappearance after confirmed exit')
        r = self.case('normal_disappearance', 'import time; time.sleep(.03)', sampler=missing_after_exit)
        self.assertIn('exit_telemetry_gap', r)

    def test_descendant_cleanup(self):
        # Leader exits before a sleeping grandchild; cleanup must still kill group.
        code = "import subprocess,sys,time; p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(10)']); print(p.pid,flush=True); time.sleep(.1)"
        r = self.case('descendant_cleanup', code, max_processes=2)
        pid = int((RUN/'descendant_cleanup/stdout-stderr.txt').read_text())
        path = Path(f'/proc/{pid}/stat')
        self.assertTrue(not path.exists() or path.read_text().rsplit(')',1)[1].split()[0] == 'Z')

    def test_descendant_forbidden(self):
        code = "import subprocess,sys,time; subprocess.Popen([sys.executable,'-c','import time; time.sleep(10)']); time.sleep(10)"
        r = self.case('descendant_forbidden', code, 'TERMINATED_RESOURCE_LIMIT')
        self.assertEqual(r['reason'], 'process_count')

    def test_teardown_grace(self):
        marker = RUN/'teardown-marker'
        def teardown(pid):
            if marker.exists() and s.exited(pid):
                # Deterministic analogue of R1 missing VmRSS after confirmed exit.
                raise KeyError('VmRSS')
            return s.sample(pid)
        code = "from pathlib import Path; import time; Path("+repr(str(marker))+ ").touch(); time.sleep(.025)"
        r = self.case('teardown_grace', code, sampler=teardown)
        self.assertTrue('exit_telemetry_gap' in r or any(x['state'] == 'EXIT_DETECTED' for x in r['transitions']))

    def test_publication_failure_cleanup(self):
        from unittest.mock import patch
        original = s.atomic_json
        def fail_running(path, value, **kwargs):
            if value.get('state') == 'RUNNING':
                raise OSError('injected publication failure')
            return original(path, value, **kwargs)
        with patch.object(s, 'atomic_json', fail_running):
            r = self.case('publication_failure_cleanup', 'import time; time.sleep(10)', 'FAILED')
        self.assertIn('publication_failure', r['reason'])

    def test_invalid_preflight(self):
        r = s.run([sys.executable, '-c', "raise Exception('must not spawn')"], RUN/'invalid_preflight', limits=s.Limits(rss_bytes=-1))
        self.assertEqual(r['state'], 'FAILED')
        self.assertNotIn('pid', r)
        RESULTS.append(dict(name='invalid_preflight', state=r['state'], raw=str(RUN/'invalid_preflight/result.json')))

    def test_interrupted_atomic_publication(self):
        path = RUN/'atomic.json'
        s.atomic_json(path, {'generation':1})
        # Actual process interruption between fsync and replace, not an exception mock.
        code = "from experiments.lite008x_r2_supervisor import atomic_json; import os; atomic_json("+repr(str(path))+", {'generation':2}, before_replace=lambda: os._exit(91))"
        r = self.case('interrupted_atomic_publication', code, 'FAILED')
        self.assertEqual(r['returncode'],91)
        self.assertEqual(json.loads(path.read_text()), {'generation':1})
        s.atomic_json(path, {'generation':3})
        self.assertEqual(json.loads(path.read_text()), {'generation':3})

if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(SupervisorTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    s.atomic_json(RUN/'qualification.json', dict(tests_run=result.testsRun, failures=len(result.failures), errors=len(result.errors), passed=result.wasSuccessful(), cases=RESULTS, raw_directory=str(RUN)))
    print('RAW_DIRECTORY='+str(RUN), flush=True)
    raise SystemExit(not result.wasSuccessful())
