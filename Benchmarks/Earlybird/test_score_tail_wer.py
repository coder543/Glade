import unittest
from score_tail_wer import score_tail


class TailScoringTests(unittest.TestCase):
    def test_prefix_errors_are_excluded(self):
        result = score_tail("bad old context new spoken words".split(),
                            "wrong prefix new spoken words".split(), 3)
        self.assertEqual(result["errors"], 0)
        self.assertEqual(result["referenceWords"], 3)

    def test_missing_tail_is_counted(self):
        result = score_tail("old context new spoken words".split(), "old context".split(), 2)
        self.assertEqual(result["counts"]["deletion"], 3)
        self.assertEqual(result["wer"], 1)

    def test_tail_substitution_and_trailing_insertion(self):
        result = score_tail("old context new spoken words".split(),
                            "old context new broken words extra".split(), 2)
        self.assertEqual(result["counts"]["substitution"], 1)
        self.assertEqual(result["counts"]["insertion"], 1)
        self.assertEqual(result["errors"], 2)

    def test_insertion_at_left_boundary_counts(self):
        result = score_tail("old new words".split(), "old extra new words".split(), 1)
        self.assertEqual(result["counts"]["insertion"], 1)

    def test_insertion_before_context_boundary_is_excluded(self):
        result = score_tail("old context new words".split(),
                            "old extra context new words".split(), 2)
        self.assertEqual(result["errors"], 0)

    def test_repeated_prefix_prefers_matching_suffix(self):
        result = score_tail("the old the new words".split(), "the new words".split(), 2)
        self.assertEqual(result["errors"], 0)

    def test_empty_hypothesis(self):
        result = score_tail("old new words".split(), [], 1)
        self.assertEqual(result["errors"], 2)

    def test_rejects_empty_scored_suffix(self):
        with self.assertRaises(ValueError):
            score_tail(["word"], [], 1)


if __name__ == "__main__":
    unittest.main()
