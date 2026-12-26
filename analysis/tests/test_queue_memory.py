import os
from pathlib import Path
import runpy
import subprocess
import unittest
from unittest.mock import patch

from analysis.queue_memory import check_windows_headroom


@patch.dict(os.environ, VOLLEYCUT_MIN_WINDOWS_FREE_MIB="2048")
@patch("analysis.queue_memory.subprocess.run")
class QueueMemoryTests(unittest.TestCase):
    def test_unset_skips_probe_and_invalid_configuration_fails(self, run):
        del os.environ["VOLLEYCUT_MIN_WINDOWS_FREE_MIB"]
        check_windows_headroom()
        for value in ("", "0", "-1", "2.5", "2GiB"):
            os.environ["VOLLEYCUT_MIN_WINDOWS_FREE_MIB"] = value
            with self.assertRaises(ValueError):
                check_windows_headroom()
        run.assert_not_called()

    def test_recheck_each_launch_and_accept_exact_floor(self, run):
        run.return_value.stdout = "2097152\r\n"
        check_windows_headroom()
        run.return_value.stdout = "2097151"
        with self.assertRaisesRegex(RuntimeError, "2047 MiB free"):
            check_windows_headroom()
        self.assertEqual(run.call_count, 2)

    def test_unknown_headroom_blocks_launch(self, run):
        for value in ("", "unavailable", "-1", "1024\n4096"):
            run.return_value.stdout = value
            with self.assertRaisesRegex(RuntimeError, "Invalid Windows"):
                check_windows_headroom()
        for error in (FileNotFoundError(), subprocess.TimeoutExpired("probe", 15),
                      subprocess.CalledProcessError(1, "probe")):
            run.side_effect = error
            with self.assertRaisesRegex(RuntimeError, "Cannot check"):
                check_windows_headroom()


class ReuseQueueTests(unittest.TestCase):
    def test_memory_drop_blocks_next_child(self):
        script = Path(__file__).resolve().parents[2] / "scripts" / "run-neural-generalization-reuse-queue.py"
        queue = runpy.run_path(str(script))
        with patch.dict(os.environ, VOLLEYCUT_MIN_WINDOWS_FREE_MIB="2048"), \
                patch("pathlib.Path.open", unittest.mock.mock_open()), \
                patch("subprocess.run", side_effect=[
                    subprocess.CompletedProcess([], 0, stdout="3145728"),
                    subprocess.CompletedProcess([], 0),
                    subprocess.CompletedProcess([], 0, stdout="1048576"),
                ]) as run:
            with self.assertRaisesRegex(RuntimeError, "below"):
                queue["run_commands"]([["first"], ["second"]], Path("unused"), "synthetic")
        self.assertEqual(run.call_count, 3)
        self.assertEqual(run.call_args_list[1].args[0], ["first"])
