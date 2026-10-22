"""Model-free checks for selecting the measured recording, not a longer warmup."""
import unittest
from analyze_signposts import recording_scope


class RecordingScopeTests(unittest.TestCase):
    def test_full_recording_warmup_does_not_replace_the_measured_run(self):
        warmup = dict(stage='Warmup', start=0, end=500)
        first = dict(stage='Run 1', start=600, end=800)
        second = dict(stage='Run 2', start=900, end=1200)
        self.assertEqual(recording_scope([warmup, first, second]), second)

    def test_warmup_without_a_measured_recording_is_incomplete(self):
        with self.assertRaisesRegex(AssertionError, 'no measured recording'):
            recording_scope([dict(stage='Warmup', start=0, end=500)])

    def test_direct_graph_capture_without_a_recording_scope_remains_supported(self):
        self.assertIsNone(recording_scope([]))


if __name__ == '__main__':
    unittest.main()
