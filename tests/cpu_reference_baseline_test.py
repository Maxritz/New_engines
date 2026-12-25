import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'tools' / 'cpu_reference_baseline.py'


class BaselineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ref = self.root / 'ref'
        self.ref.mkdir()
        subprocess.run(['git', 'init', '-q', str(self.ref)], check=True)
        subprocess.run(['git', '-C', str(self.ref), '-c', 'user.name=Test', '-c', 'user.email=test@example.invalid', 'commit', '--allow-empty', '-qm', 'fixture'], check=True)
        self.sha = subprocess.check_output(['git', '-C', str(self.ref), 'rev-parse', 'HEAD'], text=True).strip()
        self.model = self.root / 'fixture.gguf'
        self.model.write_bytes(b'synthetic fixture')
        self.build = self.root / 'build'
        self.build.mkdir()
        for name in ('cpu_isolated_baseline', 'llama_compare', 'long_context_llama_bench', 'continuous_llama_bench'):
            if os.name == 'nt':
                p = self.build / (name + '.cmd')
                p.write_text('@echo fixture\r\n')
            else:
                p = self.build / name
                p.write_text('#!/bin/sh\nprintf "fixture\\n"\n')
                p.chmod(0o755)
        self.output = self.root / 'results'

    def tearDown(self):
        self.tmp.cleanup()

    def run_tool(self, *extra):
        return subprocess.run([sys.executable, str(SCRIPT), '--model', str(self.model), '--build-dir', str(self.build),
            '--reference-source', str(self.ref), '--reference-commit', self.sha, '--output', str(self.output), *extra], capture_output=True, text=True)

    def test_records_and_refuses_overwrite(self):
        self.assertEqual(self.run_tool('--long-context', '256', '--continuous').returncode, 0)
        manifest = json.loads((self.output / 'manifest.json').read_text())
        self.assertEqual(manifest['reference_commit'], self.sha)
        self.assertEqual(manifest['model_sha256_before'], manifest['model_sha256_after'])
        self.assertEqual(len(manifest['results']), 7)
        self.assertTrue(all(r['exit_code'] == 0 for r in manifest['results'].values()))
        self.assertNotEqual(self.run_tool().returncode, 0)

    def test_failed_command_records_failure(self):
        if os.name == 'nt':
            (self.build / 'llama_compare.cmd').write_text('@exit /b 7\r\n')
        else:
            (self.build / 'llama_compare').write_text('#!/bin/sh\nexit 7\n')
        self.assertNotEqual(self.run_tool().returncode, 0)
        manifest = json.loads((self.output / 'manifest.json').read_text())
        self.assertEqual(manifest['results']['paired']['exit_code'], 7)

    def test_invalid_workload_and_dirty_reference(self):
        self.assertNotEqual(self.run_tool('--context', '64').returncode, 0)
        self.assertFalse(self.output.exists())
        (self.ref / 'untracked').write_text('dirty')
        self.assertNotEqual(self.run_tool().returncode, 0)
        self.assertFalse(self.output.exists())


if __name__ == '__main__':
    unittest.main()
