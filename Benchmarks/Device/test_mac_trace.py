"""Model-free checks of the profiler/target shutdown protocol."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))
import mac_trace


class TraceFixture:
    def __init__(self, root, mode="success"):
        self.root, self.mode = root, mode
        self.events, self.processes = [], []
        self.local = root / "capture"
        self.output = root / "retained"
        self.binary = root / "fake-benchmark"
        self.binary.write_bytes(b"model-free benchmark fixture")
        self.confirmed = False
        self.sent_signal = False

    def temporary_directory(self, **_):
        self.local.mkdir()
        return str(self.local)

    def launch(self, command, **kwargs):
        fixture = self
        is_trace = command[0] == "xcrun"
        self.assertions(command, kwargs)

        class Process:
            pid = 102 if is_trace else 101
            returncode = None

            def poll(self):
                if self.returncode is not None:
                    return self.returncode
                if not is_trace and (fixture.output / "release").exists():
                    assert fixture.confirmed
                    if fixture.mode == "signal" and not fixture.sent_signal:
                        fixture.sent_signal = True
                        signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
                    if fixture.mode in {"target_exit", "cleanup_race"}:
                        self.returncode = 1
                        return self.returncode
                    if fixture.mode != "trace_ends":
                        marker = fixture.local / "measurement-finished"
                        if not marker.exists():
                            fixture.events.append("measured")
                            (fixture.output / "benchmark.json").write_text("{}")
                            marker.touch()
                if is_trace and fixture.mode == "trace_ends":
                    self.returncode = 0
                return self.returncode

            def send_signal(self, value):
                assert is_trace and value == signal.SIGINT
                assert fixture.processes[0].returncode is None
                assert (fixture.local / "measurement-finished").exists()
                assert not (fixture.local / "trace-finished").exists()
                fixture.events.append("profiler-stopped")
                self.returncode = 0

            def wait(self, timeout):
                if not is_trace and self.returncode is None:
                    assert (fixture.local / "trace-finished").exists()
                    assert "profiler-stopped" in fixture.events
                    fixture.events.append("target-released")
                    self.returncode = 0
                return self.returncode

            def terminate(self):
                fixture.events.append("terminate-profiler" if is_trace else "terminate-target")
                self.returncode = -15
                if is_trace and fixture.mode == "cleanup_race":
                    raise ProcessLookupError

            def kill(self):
                self.returncode = -9

        process = Process()
        self.processes.append(process)
        if is_trace:
            (self.local / "placement.trace").mkdir()
        else:
            (self.output / "ready").touch()
        return process

    def assertions(self, command, kwargs):
        assert "PRIVATE_CREDENTIAL" not in kwargs["env"]
        if command[0] == "xcrun":
            assert command[command.index("--time-limit") + 1] == "60s"
        else:
            assert "--measurement-finished-file" in command
            assert "--trace-finished-file" in command
            assert command[command.index("--runs") + 1] == "1"

    def run_command(self, command, **_):
        if command[0] == "rsync":
            assert "target-released" in self.events
            assert Path(command[-2]) == self.local / "placement.trace"
            self.events.append("copied")
            if self.mode == "copy_failure":
                raise subprocess.CalledProcessError(1, command)
        else:
            assert command[:3] == ["xcrun", "xctrace", "export"]
            assert Path(command[command.index("--input") + 1]) == self.local / "placement.trace"
            Path(command[command.index("--output") + 1]).write_text("<fixture/>")
        return subprocess.CompletedProcess(command, 0)

    def notification(self):
        fixture = self

        class Notification:
            name = "model-free-readiness"

            def wait(self, _process, _log):
                assert not (fixture.output / "release").exists()
                if fixture.mode == "not_ready":
                    raise RuntimeError("Recording did not start")
                fixture.confirmed = True
                return 0.01

            def close(self):
                fixture.events.append("notification-closed")

        return Notification()

    def execute(self, extra_arguments=()):
        arguments = ["trace", "--binary", str(self.binary), "--model", str(self.root / "model"),
                     "--output", str(self.output)]
        arguments += list(extra_arguments)
        original_handler = signal.getsignal(signal.SIGTERM)
        try:
            with patch.object(sys, "argv", arguments), \
                 patch.object(mac_trace, "RecordingStarted", self.notification), \
                 patch.object(mac_trace.tempfile, "mkdtemp", self.temporary_directory), \
                 patch.object(mac_trace.subprocess, "Popen", self.launch), \
                 patch.object(mac_trace.subprocess, "run", self.run_command), \
                 patch.object(mac_trace.time, "sleep", lambda _: None), \
                 patch.dict(mac_trace.os.environ, {"PRIVATE_CREDENTIAL": "fixture-secret"}), \
                 contextlib.redirect_stdout(io.StringIO()), \
                 contextlib.redirect_stderr(io.StringIO()):
                mac_trace.main(default_codec_batch=8)
        finally:
            assert signal.getsignal(signal.SIGTERM) == original_handler


class MacTraceTests(unittest.TestCase):
    def test_asr_audio_uses_the_same_readiness_and_shutdown_protocol(self):
        with tempfile.TemporaryDirectory() as path:
            fixture = TraceFixture(Path(path))
            audio = fixture.root / "speech.wav"
            fixture.execute(["--audio", str(audio), "--encoder-concurrency", "1"])
            capture = json.loads((fixture.output / "capture.json").read_text())
            command = capture["command"]
            self.assertEqual(command[command.index("--audio") + 1], str(audio))
            self.assertEqual(command[command.index("--encoder-concurrency") + 1], "1")
            self.assertEqual(fixture.events[:4],
                             ["measured", "profiler-stopped", "target-released", "copied"])

    def test_profiler_detaches_before_target_exits(self):
        with tempfile.TemporaryDirectory() as path:
            fixture = TraceFixture(Path(path))
            fixture.execute()
            self.assertEqual(fixture.events[:4],
                             ["measured", "profiler-stopped", "target-released", "copied"])
            self.assertFalse(fixture.local.exists())
            capture = json.loads((fixture.output / "capture.json").read_text())
            self.assertEqual(capture["executable_sha256"],
                             hashlib.sha256(fixture.binary.read_bytes()).hexdigest())
            self.assertIn("--codec-batch", capture["command"])

    def test_failed_readiness_never_releases_measurement(self):
        with tempfile.TemporaryDirectory() as path:
            fixture = TraceFixture(Path(path), "not_ready")
            with self.assertRaisesRegex(RuntimeError, "did not start"):
                fixture.execute()
            self.assertFalse((fixture.output / "release").exists())
            self.assertLess(fixture.events.index("terminate-profiler"),
                            fixture.events.index("terminate-target"))

    def test_early_profiler_exit_releases_waiting_target_by_cleanup(self):
        with tempfile.TemporaryDirectory() as path:
            fixture = TraceFixture(Path(path), "trace_ends")
            with self.assertRaisesRegex(RuntimeError, "ended before"):
                fixture.execute()
            self.assertIn("terminate-target", fixture.events)
            self.assertTrue((fixture.local / "placement.trace").exists())

    def test_target_exit_and_cleanup_race_keep_original_error(self):
        for mode in ["target_exit", "cleanup_race"]:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as path:
                fixture = TraceFixture(Path(path), mode)
                with self.assertRaisesRegex(RuntimeError, "measurement-finished"):
                    fixture.execute()
                self.assertIn("terminate-profiler", fixture.events)

    def test_sigterm_cleans_both_children_and_restores_handler(self):
        with tempfile.TemporaryDirectory() as path:
            fixture = TraceFixture(Path(path), "signal")
            with self.assertRaises(KeyboardInterrupt):
                fixture.execute()
            self.assertLess(fixture.events.index("terminate-profiler"),
                            fixture.events.index("terminate-target"))

    def test_failed_archive_preserves_local_capture(self):
        with tempfile.TemporaryDirectory() as path:
            fixture = TraceFixture(Path(path), "copy_failure")
            with self.assertRaises(subprocess.CalledProcessError):
                fixture.execute()
            self.assertTrue((fixture.local / "placement.trace").exists())
            self.assertTrue(all(p.returncode == 0 for p in fixture.processes))


if __name__ == "__main__":
    unittest.main()
