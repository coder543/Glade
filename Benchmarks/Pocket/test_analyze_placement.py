import unittest

from analyze_placement import validate_stage_counts


class PlacementCountTests(unittest.TestCase):
    def test_complete_capture(self):
        validate_stage_counts(
            {"language/prefill": {"calls": 1}, "language/decode": {"calls": 8}},
            {"language/prefill": 1, "language/decode": 8})

    def test_missing_entire_stage(self):
        with self.assertRaisesRegex(RuntimeError, "missed"):
            validate_stage_counts(
                {"language/prefill": {"calls": 1}},
                {"language/prefill": 1, "language/decode": 8})

    def test_extra_stage(self):
        with self.assertRaisesRegex(RuntimeError, "missed"):
            validate_stage_counts(
                {"language/prefill": {"calls": 1}, "codec/main": {"calls": 1}},
                {"language/prefill": 1})

    def test_wrong_count(self):
        with self.assertRaisesRegex(RuntimeError, "missed"):
            validate_stage_counts(
                {"language/decode": {"calls": 7}}, {"language/decode": 8})

    def test_empty_capture(self):
        with self.assertRaisesRegex(RuntimeError, "missed"):
            validate_stage_counts({}, {})

    def test_host_timing_counters_do_not_require_graph_signposts(self):
        validate_stage_counts(
            {"language/decode": {"calls": 65}, "codec/batch_8": {"calls": 8}},
            {"language/decode": 65, "codec/batch_8": 8,
             "host/cache_append_in_place": 134, "host/codec_state": 8})

    def test_unknown_non_host_stage_is_not_silently_ignored(self):
        with self.assertRaisesRegex(RuntimeError, "missed"):
            validate_stage_counts(
                {"language/decode": {"calls": 65}},
                {"language/decode": 65, "other_graph/main": 1})


if __name__ == "__main__":
    unittest.main()
