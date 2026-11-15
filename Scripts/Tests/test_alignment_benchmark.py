import argparse
import contextlib
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location("alignment_benchmark", Path(__file__).parents[1] / "alignment_benchmark.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def w(text, start, end, estimated=False):
    return dict(text=text, start=start, end=end, estimated=estimated)


class AlignmentBenchmarkTests(unittest.TestCase):
    def test_missing_words_and_punctuation_outputs_cannot_improve_coverage_or_f1(self):
        gold = [w("First", 0, 1), w("second", 1, 2)]
        result = bench.summarize([bench.errors(gold, [w("First", 0, 1)])])
        self.assertEqual(result["coverage"], 0.5)
        self.assertAlmostEqual(result["boundaryF1_50ms"], 2 / 3)
        result = bench.summarize([bench.errors(gold, [])])
        self.assertEqual(result["boundaryF1_50ms"], 0)
        self.assertIsNone(result.get("median_ms"))
        self.assertEqual(bench.errors(gold, [w("...", 0, 1)])["matchedWords"], 0)

    def test_estimates_and_catastrophic_errors_remain_in_accuracy_scores(self):
        gold = [w("first", 0, 0.2), w("last", 1, 1.2)]
        predicted = [w("First!", 0, 0.2), w("last", 3, 3.2, True)]
        result = bench.summarize([bench.errors(gold, predicted)])
        self.assertEqual(result["estimatedWords"], 1)
        self.assertEqual(result["over1s"], 2)
        self.assertEqual(result["boundaryF1_50ms"], 0.5)
        self.assertAlmostEqual(result["max_ms"], 2000)

    def test_exact_tolerance_edges_and_touching_boundaries_ignore_binary_roundoff(self):
        result = bench.summarize([bench.errors([w("yes", 0.1, 0.15)], [w("yes", 0.15, 0.2)])])
        self.assertEqual(result["boundaryF1_50ms"], 1)
        primary = [w("a", 0, 0.1 + 0.2), w("b", 0.3, 0.5)]
        backup = [w("a", 0, 0.2), w("b", 0.2, 0.6)]
        self.assertEqual(bench.repair_words(primary, backup, set()), (primary, 0))

    def test_repeated_word_mapping_is_independent_of_predicted_timestamps(self):
        reference = [w("yes", 0, 1), w("yes", 4, 5)]
        self.assertEqual(bench.matched_words(reference, [w("yes", 0, 1)]),
                         bench.matched_words(reference, [w("yes", 4, 5)]))

    def test_windows_own_every_word_once_and_include_neighboring_context(self):
        coarse = [w(f"word{i}", i * 0.5, i * 0.5 + 0.4) for i in range(24)]
        plan = bench.windows(" ".join(w["text"] for w in coarse), coarse, 12, target=3, padding=1)
        self.assertEqual([i for p in plan for i in range(*p["owned"])], list(range(24)))
        self.assertGreater(len(plan), 1)
        for p in plan:
            self.assertLessEqual(p["first"], p["owned"][0])
            self.assertGreaterEqual(p["last"], p["owned"][1])
            self.assertEqual(len(p["text"].split()), p["last"] - p["first"])
            self.assertTrue(all(isinstance(s, int) for s in p["samples"]))
        self.assertGreater(plan[0]["last"], plan[0]["owned"][1])
        self.assertLess(plan[1]["first"], plan[1]["owned"][0])

    def test_invalid_guidance_fails_instead_of_clamping_or_dropping_words(self):
        for words in [[w("other", 0, 1)], [w("yes", float("nan"), 1)],
                      [w("yes", 2, 1)], [w("yes", 0, 4)]]:
            with self.assertRaises(ValueError):
                bench.windows("yes", words, 2)
        for target, padding in [(0, 1), (4, -1), (float("inf"), 1)]:
            with self.assertRaises(ValueError):
                bench.windows("yes", [w("yes", 0, 1)], 2, target, padding)

    def test_local_offsets_are_added_once_and_only_owned_words_return(self):
        variant = {"whole": "all", "windows": [{"samples": [16000, 48000], "first": 0,
                    "last": 2, "owned": [1, 2], "text": "First second", "job": "local"}]}
        mfa = {"all": {"audioSeconds": 3, "runs": [{"text": "First second", "words": [w("First", 1.1, 1.4), w("second", 1.5, 1.8)], "seconds": 2}]},
               "local": {"runs": [{"words": [w("First", 0.1, 0.4), w("second", 0.5, 0.8)], "seconds": 1}]}}
        words, seconds, reason, failed = bench.assemble(variant, mfa, 0)
        self.assertEqual(words, [w("second", 1.5, 1.8)])
        self.assertEqual(seconds, 1)
        self.assertIsNone(reason)
        self.assertFalse(failed)
        mfa["local"]["runs"][0]["words"][1]["estimated"] = True
        words, seconds, reason, failed = bench.assemble(variant, mfa, 0)
        self.assertEqual(words, mfa["all"]["runs"][0]["words"])
        self.assertEqual(seconds, 3)
        self.assertIsNotNone(reason)
        variant["windows"].append(dict(variant["windows"][0], job="unreached"))
        mfa["unreached"] = {"runs": [{"words": [], "seconds": 100}]}
        self.assertEqual(bench.assemble(variant, mfa, 0)[1], 3)
        guide = {"words": [w("First", 1.2, 1.4), w("second", 1.6, 1.9)], "seconds": 10}
        words, seconds, reason, failed = bench.assemble(variant, mfa, 0, guide=guide)
        self.assertEqual(words, guide["words"])
        self.assertEqual(seconds, 1)
        self.assertIsNotNone(reason)
        self.assertFalse(failed)
        variant["windows"] = [dict(variant["windows"][0], job="all")]
        self.assertEqual(bench.assemble(variant, mfa, 0)[1], 2)
        self.assertEqual(bench.assemble(variant, mfa, 0, guide={"words": [w("partial", 0, 1)]})[0],
                         mfa["all"]["runs"][0]["words"])

    def test_prepared_processing_includes_same_asr_and_qwen_guide_cost(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gold = [w("Yes", 0.1, 0.3)]
            corpus = [dict(id="case", gold=gold, text="Yes", group="individual", condition="clean", seconds=1)]
            def report(ident, seconds):
                return {"clips": [{"id": ident, "audioSeconds": 1, "runs": [{"text": "Yes", "words": gold, "seconds": seconds}]}]}
            values = {"corpus": corpus, "native": report("case", 2), "qwen_reference": report("case", 10),
                      "qwen_asr": report("case", 10), "mfa": report("whole", 3),
                      "plans": {"targetSeconds": 4, "paddingSeconds": 1.5, "variants": [
                          dict(case="case", track="asr", method="independent-mfa", whole="whole"),
                          dict(case="case", track="asr", method="qwen-guided-mfa", whole="whole", guide="qwen",
                               planningError="fixture incompatible guidance")]}}
            for name, value in values.items():
                bench.write_json(root / (name + ".json"), value)
            args = argparse.Namespace(**{k: str(root / (k + ".json")) for k in values}, output=str(root / "scores.json"))
            with contextlib.redirect_stdout(io.StringIO()):
                bench.score(args)
            rows = {r["method"]: r for r in bench.read_json(args.output)["rows"] if r["track"] == "asr"}
            self.assertEqual(rows["native"]["seconds"], 2)
            self.assertEqual(rows["qwen"]["seconds"], 12)
            self.assertEqual(rows["independent-mfa"]["seconds"], 5)
            self.assertEqual(rows["qwen-guided-mfa"]["seconds"], 15)
            self.assertEqual(rows["qwen-guided-mfa"]["alignmentSeconds"], 13)
            self.assertEqual(rows["qwen-guided-mfa-keep-guide"]["seconds"], 12)
            self.assertEqual(rows["qwen-guided-mfa-keep-guide"]["alignmentSeconds"], 10)
            values["native"]["clips"][0]["runs"][0]["error"] = "fixture recognition failure"
            bench.write_json(root / "failed-native.json", values["native"])
            args.native, args.output = str(root / "failed-native.json"), str(root / "failed-scores.json")
            with contextlib.redirect_stdout(io.StringIO()):
                bench.score(args)
            for row in bench.read_json(args.output)["rows"]:
                if row["track"] == "asr":
                    self.assertEqual(row["seconds"], 2)
                    self.assertEqual(row["alignmentSeconds"], 0)
                    self.assertTrue(row["failed"])
                    self.assertEqual(row["predictedWords"], 0)
                    self.assertIsNone(row.get("fallbackReason"))
                    self.assertEqual(row.get("repairedWords", 0), 0)

    def test_native_failure_cannot_substitute_the_reference_transcript(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bench.write_json(root / "corpus.json", [dict(id="case", text="Human reference")])
            bench.write_json(root / "native.json", {"clips": [dict(id="case", runs=[
                dict(text="Human reference", words=[], seconds=1, error="fixture failure")])]})
            bench.asr_manifest(argparse.Namespace(corpus=root / "corpus.json", native=root / "native.json",
                output=root / "asr.json"))
            result = bench.read_json(root / "asr.json")[0]
            self.assertEqual(result["text"], "")
            self.assertEqual(result["recognitionError"], "fixture failure")

    def test_retained_experiment_outputs_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            bench.write_json(path, {"original": True})
            with self.assertRaises(FileExistsError):
                bench.write_json(path, {"original": False})
            self.assertEqual(bench.read_json(path), {"original": True})

    def test_selective_repairs_preserve_stable_mfa_words_and_fix_crossings(self):
        primary = [w("First", 0, 0.9), w("second", 0.9, 1.1, True), w("last", 1.1, 2)]
        backup = [w("First", 0, 0.7), w("second", 0.7, 1.1), w("last", 1.1, 2.2)]
        repaired, count = bench.repair_words(primary, backup, {1})
        self.assertEqual(repaired, [backup[0], backup[1], primary[2]])
        self.assertEqual(count, 2)

    def test_selective_window_failure_does_not_throw_away_an_earlier_stable_word(self):
        guide = {"words": [w("First", 0.2, 0.5), w("second", 1.2, 1.6)]}
        whole = {"audioSeconds": 2, "runs": [{"text": "First second", "words": [], "seconds": 9, "error": "fixture"}]}
        mfa = {"all": whole,
               "first": {"runs": [{"words": [w("First", 0.1, 0.4)], "seconds": 1}]},
               "second": {"runs": [{"words": [], "seconds": 2, "error": "fixture"}]}}
        variant = {"whole": "all", "windows": [
            {"job": "first", "first": 0, "text": "First", "samples": [0, 16000], "owned": [0, 1]},
            {"job": "second", "first": 1, "text": "second", "samples": [16000, 32000], "owned": [1, 2]}]}
        words, seconds, needed, failed, repaired, reason = bench.selective(variant, mfa, 0, guide, local=True)
        self.assertEqual(words, [w("First", 0.1, 0.4), guide["words"][1]])
        self.assertEqual(seconds, 3)
        self.assertTrue(needed)
        self.assertFalse(failed)
        self.assertEqual(repaired, 1)
        self.assertIsNotNone(reason)
        mfa["second"]["runs"][0] = {"words": [w("second", 0.1, 0.5)], "seconds": 2}
        _, seconds, needed, _, repaired, reason = bench.selective(variant, mfa, 0, guide, local=True)
        self.assertEqual(repaired, 0)
        self.assertTrue(needed)  # Qwen was required to plan, even with no repairs.
        self.assertEqual(seconds, 3)
        self.assertIsNone(reason)
        mfa["all"]["runs"][0] = {"text": "First second", "words": guide["words"], "seconds": 4}
        _, seconds, needed, _, repaired, reason = bench.selective(variant, mfa, 0, guide, local=False)
        self.assertFalse(needed)  # A stable MFA-first pass does not invoke Qwen.
        self.assertEqual(seconds, 4)
        self.assertEqual(repaired, 0)
        self.assertIsNone(reason)
        invalid = {"words": [w("partial", 0, 1)]}
        _, seconds, needed, failed, repaired, reason = bench.selective(variant, mfa, 0, invalid, local=True)
        self.assertTrue(needed)
        self.assertEqual(repaired, 0)
        self.assertIsNotNone(reason)
        self.assertEqual(seconds, 4)


if __name__ == "__main__":
    unittest.main()
