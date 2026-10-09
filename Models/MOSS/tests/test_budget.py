import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from budget import AdaptiveBudget, BudgetPolicy, Planner, partition_text, kv_cache_bytes


class BudgetTests(unittest.TestCase):
    def test_default_counts_positions_not_parallel_codes(self):
        policy = BudgetPolicy()
        self.assertEqual(policy.max_new_tokens, 5000)
        self.assertEqual(policy.target_positions - policy.termination_positions, 3750)
        self.assertLess(policy.target_positions, policy.split_positions)
        self.assertLess(policy.split_positions, policy.max_new_tokens)

    def test_partition_preserves_unicode_whitespace_and_punctuation(self):
        text = 'First sentence.  Second one!\n\nThird paragraph?\n\n最后一段。结束。'
        parts = partition_text(text, 3)
        self.assertGreater(len(parts), 1)
        self.assertEqual(''.join(parts), text)
        self.assertEqual(partition_text('one_indivisible_word', 2), ['one_indivisible_word'])

    def test_plans_only_next_dispatch_and_retains_output_order(self):
        text = ('An ordinary sentence with some words.\n\n' * 1000)
        planner = Planner(['Short input.', text])
        short = planner.next_batch(2)
        self.assertEqual(len(planner.pending), 2)
        planner.record(short[0], 90, True)
        batch = planner.next_batch(2)
        self.assertLessEqual(len(batch), 2)
        self.assertGreater(len(planner.pending), 1)
        self.assertEqual(''.join(u.text for u in sorted(planner.pending, key=lambda u: u.order)), text)
        self.assertTrue(all(len(u.text) <= planner.budget.split_characters for u in batch))

    def test_adapts_from_comparable_successes_and_ignores_tiny_outputs(self):
        budget = AdaptiveBudget()
        initial = budget.target_characters
        for _ in range(4):
            budget.observe(10, 500)
        self.assertEqual(initial, budget.target_characters)
        for chars, positions in [(2400, 2000), (3000, 2400), (3600, 3000)]:
            budget.observe(chars, positions)
        self.assertLess(budget.target_characters, initial)

    def test_failed_unit_does_not_discard_successful_neighbor(self):
        planner = Planner(['Words in an opening sentence. ' * 90, 'Words in another sentence. ' * 100])
        first, second = planner.pending
        planner.record(first, 1800, True)
        planner.record(second, 5000, False)
        self.assertEqual(planner.completed, [first])
        self.assertTrue(all(u.order[0] == 1 for u in planner.pending))
        self.assertEqual(''.join(u.text for u in planner.pending), second.text)
        self.assertEqual(planner.budget.observations, [(len(first.text), 1800, False)])

    def test_pathological_failure_does_not_poison_estimator(self):
        planner = Planner(['A complete sentence with several words. ' * 100])
        unit = planner.pending[0]
        planner.record(unit, 5000, False)
        original_cap = planner.budget.target_characters
        for child in list(planner.pending):
            planner.record(child, 1000, True)
        self.assertFalse(planner.pending)
        self.assertEqual(planner.budget.target_characters, original_cap)
        self.assertTrue(planner.events[-1]['pathological'])

    def test_true_overlength_recovery_trains_estimator_after_all_children(self):
        planner = Planner(['A complete sentence with several words. ' * 100])
        unit = planner.pending[0]
        planner.record(unit, 5000, False)
        children = list(planner.pending)
        planner.record(children[0], 3000, True)
        self.assertFalse(planner.budget.observations)
        planner.record(children[1], 3000, True)
        self.assertEqual(planner.budget.observations, [(len(unit.text), 6000, True)])

    def test_short_failure_retries_without_returning_partial_audio(self):
        planner = Planner(['Hello world.'])
        unit = planner.pending[0]
        for _ in range(2):
            planner.record(unit, 128, False)
        self.assertFalse(planner.completed)
        with self.assertRaisesRegex(RuntimeError, 'short-input'):
            planner.record(unit, 128, False)

    def test_cache_bound_includes_padded_prompts_and_both_kv_tensors(self):
        expected = 2 * 6400 * 2 * 36 * 8 * 128 * 2
        self.assertEqual(kv_cache_bytes([1000, 1300], [5000, 4500]), expected)


if __name__ == '__main__':
    unittest.main()
