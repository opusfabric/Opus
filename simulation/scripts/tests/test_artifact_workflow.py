"""Regression checks for freshness, complete ranks, and paper window aggregation."""
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
HELPERS = ROOT / 'simulation/reconfig_backend/examples/helpers'
sys.path.insert(0, str(HELPERS))
from result_artifacts import complete, require_complete, require_baselines
from run_helper import _result

spec = importlib.util.spec_from_file_location('extract_windows', ROOT / 'simulation/scripts/fig4d/extract_windows.py')
windows = importlib.util.module_from_spec(spec)
spec.loader.exec_module(windows)


class Freshness(unittest.TestCase):
    def test_changed_table_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            table = Path(directory) / 'results.txt'
            table.write_text('old result')
            complete(table)
            require_complete(table)
            table.write_text('changed result')
            with self.assertRaises(RuntimeError):
                require_complete(table)

    def test_failed_rerun_invalidates_previous_result(self):
        with tempfile.TemporaryDirectory() as directory:
            table = Path(directory) / 'results.txt'
            table.write_text('previous completed result')
            complete(table)
            result = subprocess.run([sys.executable, str(HELPERS / 'run_helper.py'), directory,
                                     '--output', str(table)], capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            with self.assertRaises(RuntimeError):
                require_complete(table)

    def test_missing_ideal_and_provision_rejected(self):
        for ideal, provision in [(None, {'10 ms': 1}), (1, {})]:
            with self.assertRaises(RuntimeError):
                require_baselines(1, ideal, {'10 ms': 2}, provision, 'test')

    def test_partial_rank_completion_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / 'log'
            log.write_text('[info] sys[0] finished, 100 cycles, exposed communication 20 cycles.\n')
            with self.assertRaises(RuntimeError):
                _result(log, expected_ranks=2)


class PhaseWindows(unittest.TestCase):
    def fixture(self, directory, pp_start=20, omit_participant=False):
        lines = [f'sys[{rank}] finished, 100 cycles' for rank in range(8)]
        groups = {'1': [0, 1], '2': [2, 3], '3': [4, 5], '4': [6, 7]}
        for gid, members in groups.items():
            for offset, rank in enumerate(members):
                if omit_participant and rank == 1:
                    continue
                lines.append(f'OPUS_COMM {rank} 1 {offset * 2} {10 + offset} C {gid} {rank} {rank} 0 100')
        for src in range(4):
            dst = src + 4
            lines.append(f'OPUS_COMM {src} 2 {pp_start} 40 S -1 {src} {dst} 7 100')
            lines.append(f'OPUS_COMM {dst} 3 {pp_start + 5} 40 R -1 {src} {dst} 7 100')
        path = Path(directory) / 'log'
        path.write_text('\n'.join(lines) + '\n')
        return path, groups

    def test_slowest_participant_and_all_rails(self):
        with tempfile.TemporaryDirectory() as directory:
            path, groups = self.fixture(directory)
            result = windows.extract(path, groups, dp=2, tp=2, pp=2)
            self.assertEqual({r['rail'] for r in result}, {0, 1})
            self.assertEqual(len(result), 2)
            self.assertTrue(all(r['window_ms'] == 14 / 1e6 for r in result))

    def test_missing_participant_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path, groups = self.fixture(directory, omit_participant=True)
            with self.assertRaises(ValueError):
                windows.extract(path, groups, dp=2, tp=2, pp=2)

    def test_overlap_is_retained(self):
        with tempfile.TemporaryDirectory() as directory:
            path, groups = self.fixture(directory, pp_start=0)
            result = windows.extract(path, groups, dp=2, tp=2, pp=2)
            self.assertTrue(all(r['window_ms'] == -6 / 1e6 for r in result))


if __name__ == '__main__':
    unittest.main()
