"""Model-free regressions for wireless placement capture and dual scopes."""
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import run_device
from run_device import device_trace_command, nemotron_expected_calls, parakeet_expected_calls, APP, WATCH_APP

class DeviceTraceTests(unittest.TestCase):
    def test_custom_signed_identity_is_forwarded_to_preparation_preflight(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            arguments = ['run_device.py', '--device', 'device', '--model', 'model',
                         '--audio', 'speech.wav', '--app-identifier', 'example.Benchmark',
                         '--trace', str(root/'run.trace'), '--output', str(root/'report')]
            with patch('sys.argv', arguments), patch('run_device.subprocess.run', side_effect=StopIteration) as execute:
                with self.assertRaises(StopIteration):
                    run_device.main()
            command = execute.call_args.args[0]
            self.assertIn('--prepare-only', command)
            self.assertEqual(command[command.index('--app-identifier')+1], 'example.Benchmark')

    @patch('run_device.trace_device_identifier', side_effect=lambda device: device)
    def test_capture_owns_app_launch_and_preserves_model_arguments(self, _resolve_device):
        for template in ['Logging', 'Core AI']:
            arguments = ['--run-benchmark','--model','qualified','--output','unique.json']
            command = device_trace_command('device', template, 'options.json', 'run.trace', 'ready', arguments)
            self.assertNotIn('--all-processes', command)
            self.assertNotIn('--attach', command)
            self.assertEqual(command[command.index('--launch')+1:],['--',APP,*arguments])
            self.assertIn('--notify-tracing-started', command)
            self.assertEqual(command[command.index('--device') + 1], 'device')

    @patch('run_device.trace_device_identifier', side_effect=lambda device: device)
    def test_watch_capture_uses_the_watch_app_and_preserves_head_selection(self, _resolve_device):
        arguments = ['--run-benchmark','--model','hybrid','--decoding','ctc']
        command = device_trace_command('watch','Logging','options.json','watch.trace','ready',arguments,WATCH_APP)
        self.assertEqual(command[command.index('--launch')+1:],['--',WATCH_APP,*arguments])
        self.assertNotIn(APP, command)

    def test_quality_and_preview_encoder_calls_are_both_required(self):
        timings = {'quality_encoder': [0] * 18, 'preview_encoder': [0] * 108,
                   'quality_subsampling': [0] * 18, 'preview_subsampling': [0] * 108}
        self.assertEqual(nemotron_expected_calls(timings, True), {
            'Nemotron encoder': 18, 'Nemotron preview encoder': 108, 'Nemotron subsampling': 126})
        self.assertEqual(nemotron_expected_calls({'encoder': [0], 'subsampling': [0]}, False),
                         {'Nemotron encoder': 1, 'Nemotron subsampling': 1})

    def test_each_phonon_encoder_section_must_be_captured(self):
        self.assertEqual(parakeet_expected_calls({'encoder_stage_boundaries': [0, 4, 8, 12, 16, 20, 24]}, 37),
                         {**{f'encoder_{i}': 37 for i in range(6)}, 'subsampling': 37})
        self.assertEqual(parakeet_expected_calls({}, 2), {'encoder': 2, 'subsampling': 2})
        self.assertEqual(parakeet_expected_calls({'fused_subsampling': True}, 2), {'encoder': 2})

if __name__ == '__main__':
    unittest.main()
