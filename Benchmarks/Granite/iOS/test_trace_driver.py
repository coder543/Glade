"""Model-free regressions for wireless placement capture and dual scopes."""
import unittest
from run_device import phone_trace_command, nemotron_expected_calls, APP

class PhoneTraceTests(unittest.TestCase):
    def test_capture_owns_app_launch_and_preserves_model_arguments(self):
        for template in ['Logging', 'Core AI']:
            arguments = ['--run-granite-benchmark','--model','qualified','--output','unique.json']
            command = phone_trace_command('device', template, 'options.json', 'run.trace', 'ready', arguments)
            self.assertNotIn('--all-processes', command)
            self.assertNotIn('--attach', command)
            self.assertEqual(command[command.index('--launch')+1:],['--',APP,*arguments])
            self.assertIn('--notify-tracing-started', command)
            self.assertEqual(command[command.index('--device') + 1], 'device')

    def test_quality_and_preview_encoder_calls_are_both_required(self):
        timings = {'quality_encoder': [0] * 18, 'preview_encoder': [0] * 108,
                   'quality_subsampling': [0] * 18, 'preview_subsampling': [0] * 108}
        self.assertEqual(nemotron_expected_calls(timings, True), {
            'Nemotron encoder': 18, 'Nemotron preview encoder': 108, 'Nemotron subsampling': 126})
        self.assertEqual(nemotron_expected_calls({'encoder': [0], 'subsampling': [0]}, False),
                         {'Nemotron encoder': 1, 'Nemotron subsampling': 1})

if __name__ == '__main__':
    unittest.main()
