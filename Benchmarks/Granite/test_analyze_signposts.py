import unittest
from analyze_signposts import recording_scope


class RecordingSelectionTests(unittest.TestCase):
    def test_index_uses_chronological_measured_recordings(self):
        a = dict(stage='Run 1', start=3, end=9)
        b = dict(stage='Run 1', start=12, end=15)
        warmup = dict(stage='Warmup', start=0, end=100)
        self.assertEqual(recording_scope([b, warmup, a], 0), a)
        self.assertEqual(recording_scope([b, warmup, a], 1), b)
        self.assertEqual(recording_scope([b, warmup, a]), a)
        self.assertIsNone(recording_scope([]))

    def test_index_never_silently_selects_another_recording(self):
        for index in [-1, 0, 2]:
            with self.assertRaises(ValueError):
                recording_scope([], index)
        for index in [-1, 1, 2]:
            with self.assertRaises(ValueError):
                recording_scope([dict(stage='Run 1', start=2, end=3)], index)
        with self.assertRaises(AssertionError):
            recording_scope([dict(stage='Warmup', start=0, end=1)])


if __name__ == '__main__':
    unittest.main()
