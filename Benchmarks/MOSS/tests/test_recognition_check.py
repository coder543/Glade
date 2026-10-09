import importlib.util
import json
import signal
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


spec = importlib.util.spec_from_file_location("recognition_check", Path(__file__).parents[1] / "recognition_check.py")
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)
GIB = 1024**3


class Process:
    pid = 12345

    def __init__(self, result=None):
        self.result = result

    def poll(self):
        return self.result

    def wait(self, timeout=None):
        if self.result is None:
            self.result = -signal.SIGTERM
        return self.result


class StorageGuardTests(unittest.TestCase):
    def arguments(self, root):
        return ["check", "--cli", "/unused/fake-cli", "--model", "/unused/fake-model",
                "--output", str(root), "--languages", "zh", "--reserve-gib", "1"]

    def test_low_space_prevents_starting_a_model(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch("sys.argv", self.arguments(directory)), \
                 patch.object(check.shutil, "disk_usage", return_value=SimpleNamespace(free=GIB//2)), \
                 patch.object(check.subprocess, "Popen") as start:
                with self.assertRaises(SystemExit):
                    check.main()
                start.assert_not_called()

    def test_space_loss_stops_only_the_started_process_group_and_records_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch("sys.argv", self.arguments(directory)), \
                 patch.object(check.shutil, "disk_usage", side_effect=[SimpleNamespace(free=2*GIB), SimpleNamespace(free=GIB//2)]), \
                 patch.object(check.subprocess, "Popen", return_value=Process()) as start, \
                 patch.object(check.os, "killpg") as stop:
                with self.assertRaises(SystemExit):
                    check.main()
                self.assertTrue(start.call_args.kwargs["start_new_session"])
                stop.assert_called_once_with(Process.pid, signal.SIGTERM)
                case = json.loads((Path(directory)/"qwen-check.json").read_text())["cases"][0]
                self.assertTrue(case["stopped_for_storage"])
                self.assertEqual(case["exit_code"], -signal.SIGTERM)
                self.assertNotIn("text", case)

    def test_success_records_the_transcript_without_stopping_a_process(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory)/"zh-qwen-recognized.txt").write_text("Verified fake transcript")
            with patch("sys.argv", self.arguments(directory)), \
                 patch.object(check.shutil, "disk_usage", return_value=SimpleNamespace(free=2*GIB)), \
                 patch.object(check.subprocess, "Popen", return_value=Process(0)), \
                 patch.object(check.os, "killpg") as stop:
                check.main()
                stop.assert_not_called()
                case = json.loads((Path(directory)/"qwen-check.json").read_text())["cases"][0]
                self.assertEqual(case["text"], "Verified fake transcript")


if __name__ == "__main__":
    unittest.main()
