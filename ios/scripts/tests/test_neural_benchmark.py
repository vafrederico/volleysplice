import importlib.util
import json
from pathlib import Path
import plistlib
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('benchmark', Path(__file__).parents[1] / 'run-neural-benchmark.py')
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


class BenchmarkRunnerTests(unittest.TestCase):
    def run_case(self, platform, success=True, retain=False, retained_by_build=True, coverage_only=False, switches=True):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / 'private-source.mp4'
            source.touch()
            plan = root / 'original.xctestrun'
            target = 'VolleySpliceMacTests' if platform == 'macos' else 'VolleySpliceTests'
            plan.write_bytes(plistlib.dumps({target: {}, '__xctestrun_metadata__': {'FormatVersion': 1}}))
            original = plan.read_bytes()
            output = root / 'report.json'
            args = ['benchmark', '--platform', platform, '--xctestrun', str(plan),
                    '--source', str(source), '--source-index', 'recording-1', '--output', str(output)]
            if platform == 'simulator': args += ['--destination', 'test-device']
            if coverage_only: args += ['--maximum-coverage-only', '--seconds', '122']
            if not switches: args += ['--no-switches']
            retained = root / 'retained'
            if retain: args += ['--retain-outputs', str(retained)]

            def execute(command, stdout, **kwargs):
                temporary = Path(command[command.index('-xctestrun') + 1])
                self.assertEqual(temporary.parent, plan.parent)
                generated = plistlib.loads(temporary.read_bytes())
                self.assertEqual(set(generated), {target, '__xctestrun_metadata__'})
                self.assertEqual(generated[target]['EnvironmentVariables']['VOLLEYCUT_IOS_BENCHMARK_SOURCE'],
                                 str(source.resolve()))
                if retain:
                    self.assertEqual(generated[target]['EnvironmentVariables']['VOLLEYCUT_IOS_BENCHMARK_RETAIN'],
                                     str(retained.resolve()))
                self.assertEqual(command[command.index('-destination') + 1],
                                 'platform=macOS,arch=' + benchmark.platform.machine() if platform == 'macos' else 'id=test-device')
                env = generated[target]['EnvironmentVariables']
                if coverage_only: self.assertEqual(env['VOLLEYCUT_IOS_BENCHMARK_SECONDS'], '122.0')
                self.assertEqual(env['VOLLEYCUT_IOS_BENCHMARK_COVERAGE_ONLY'], str(int(coverage_only)))
                self.assertEqual(env['VOLLEYCUT_IOS_BENCHMARK_SWITCHES'], str(int(switches)))
                models = ['distilled-large-recall-v1']
                if not coverage_only: models.extend(['legacy', 'distilled-large-f1-v1'])
                for model in models:
                    row = {'modelId': model, 'switchesEnabled': switches}
                    stdout.write('NEURAL_PIPELINE_BENCHMARK ' + json.dumps(row) + '\n')
                    if retain and retained_by_build:
                        (retained / model).mkdir(parents=True)
                        (retained / model / 'analysis.json').write_text('{}')
                return subprocess.CompletedProcess(command, 0 if success else 1)

            with patch.object(sys, 'argv', args), patch.object(benchmark.subprocess, 'run', side_effect=execute), patch('builtins.print'):
                if success and (not retain or retained_by_build):
                    benchmark.main()
                    report_text = output.read_text()
                    report = json.loads(report_text)
                    self.assertEqual(report['platform'], platform)
                    self.assertNotIn(source.name, report_text)
                else:
                    with self.assertRaises(RuntimeError): benchmark.main()
                    self.assertFalse(output.exists())
            self.assertEqual(plan.read_bytes(), original)
            self.assertEqual(list(root.glob('*.xctestrun')), [plan])

    def test_simulator_target_is_preserved(self): self.run_case('simulator')
    def test_native_target_and_destination(self): self.run_case('macos')
    def test_coverage_without_switches(self):
        self.run_case('simulator', coverage_only=True, switches=False, retain=True)
    def test_xctest_failure_cannot_publish_success(self): self.run_case('macos', success=False)
    def test_retention_reaches_test_host(self): self.run_case('simulator', retain=True)
    def test_old_test_build_cannot_claim_retained_outputs(self):
        self.run_case('simulator', retain=True, retained_by_build=False)


if __name__ == '__main__': unittest.main()
