import sys
import tempfile
from types import SimpleNamespace
from pathlib import Path
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import alignment_broad as broad


class BroadCorpusTests(unittest.TestCase):
    def test_reference_coverage_does_not_claim_buckeye_is_complete(self):
        self.assertEqual(broad.reference_coverage("buckeye")["coverage"], "foreground-speaker-only")
        self.assertIn("not complete-transcript", broad.reference_coverage("buckeye")["interpretation"])
        self.assertEqual(broad.reference_coverage("l2-scripted")["coverage"], "manual-read-utterance")
        with self.assertRaises(ValueError):
            broad.reference_coverage("unclassified")
    def test_runner_completed_resume_is_idempotent_and_checks_receipts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audio = root / "audio.wav"
            broad.bench.write_audio(audio, [0.0] * broad.bench.RATE)
            corpus = root / "corpus.json"
            broad.bench.write_json(corpus, [dict(id="one", audio=str(audio), text="word", audioSha256=broad.digest(audio))])
            model = root / "model"
            model.mkdir()
            executable = root / "bench"
            executable.write_text("fake executable")
            args = SimpleNamespace(output=str(root / "output"), corpus=str(corpus), model=str(model),
                                   mode="mfa", batch=100, executable=str(executable))
            def predict(command, **kwargs):
                broad.bench.write_json(command[command.index("--output") + 1],
                    dict(mode="mfa", clips=[dict(id="one", audioSeconds=1, runs=[dict(text="word", words=[], seconds=0.1)])]))
            with patch.object(broad.subprocess, "run", side_effect=predict) as inference:
                broad.run(args)
                broad.run(args)
                self.assertEqual(inference.call_count, 1)
                receipt = root / "output" / "receipt-00000.json"
                receipt.write_text('{}')
                with self.assertRaisesRegex(ValueError, "receipt differs"):
                    broad.run(args)

    def test_runner_cannot_adopt_reports_without_original_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            output.mkdir()
            (output / "report-00000.json").write_text('{}')
            with self.assertRaisesRegex(ValueError, "original run identity"):
                broad.run(SimpleNamespace(output=str(output)))
    def test_audio_hashes_bind_manifests_and_resume_to_actual_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audio.wav"
            path.write_bytes(b"first")
            case = dict(id="one", audio=str(path), audioSha256=broad.digest(path))
            self.assertEqual(broad.verified_audio([case]), {"one": case["audioSha256"]})
            path.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                broad.verified_audio([case])
    def test_manual_words_tier_is_not_replaced_by_phones(self):
        grid = '''File type = "ooTextFile"
item [1]:
 name = "phones"
 intervals: size = 1
 intervals [1]:
 xmin = 0
 xmax = 1
 text = "WRONG"
item [2]:
 name = "words"
 intervals: size = 2
 intervals [1]:
 xmin = 0
 xmax = 0.1
 text = ""
 intervals [2]:
 xmin = 0.1
 xmax = 1
 text = "right"
'''
        self.assertEqual(broad.textgrid_words(grid), [dict(text="right", start=0.1, end=1.0)])
        with self.assertRaises(ValueError):
            broad.textgrid_words(grid.replace('text = "right"', 'text = "two words"'))
        with self.assertRaises(ValueError):
            broad.textgrid_words(grid.replace('intervals: size = 2', 'intervals: size = 3'))

    def test_prior_pilot_speakers_are_always_development(self):
        split = broad.partitions([f"s{i:02d}" for i in range(1, 21)])
        self.assertIn("s01", split["buckeye"])
        self.assertIn("LXC", split["l2"])
        self.assertEqual(len(split["buckeye"]), 4)
        self.assertEqual(len(split["l2"]), 6)
        self.assertTrue(broad.prompt_development("arctic_a0018"))

    def test_long_recording_splits_preserve_every_word_and_sample(self):
        gold = [dict(text="word" + str(i), start=i * 0.700123, end=i * 0.700123 + 0.4) for i in range(80)]
        frames = round(57 * broad.bench.RATE)
        splits = broad.split_recording(gold, frames)
        self.assertEqual(sum(b - a for a, b, _ in splits), frames)
        recovered = []
        for lower, upper, words in splits:
            self.assertLessEqual((upper - lower) / broad.bench.RATE, 27)
            broad.validate_words(words, (upper - lower) / broad.bench.RATE)
            recovered += [dict(w, start=w["start"] + lower / broad.bench.RATE,
                               end=w["end"] + lower / broad.bench.RATE) for w in words]
        self.assertEqual([w["text"] for w in recovered], [w["text"] for w in gold])
        for a, b in zip(recovered, gold):
            self.assertAlmostEqual(a["start"], b["start"])
            self.assertAlmostEqual(a["end"], b["end"])

    def test_adjacent_words_at_fractional_sample_boundary(self):
        gold = [dict(text="one", start=0, end=26.912345), dict(text="two", start=26.912345, end=28)]
        splits = broad.split_recording(gold, 29 * broad.bench.RATE)
        self.assertEqual(len(splits), 2)
        for lower, upper, words in splits:
            broad.validate_words(words, (upper - lower) / broad.bench.RATE)

    def test_invalid_annotations_and_unbounded_silence_are_not_silently_fixed(self):
        with self.assertRaises(ValueError):
            broad.validate_words([dict(text="wrong", start=0, end=3)], 2)
        with self.assertRaises(ValueError):
            broad.split_recording([dict(text="late", start=35, end=36)], 37 * broad.bench.RATE)

    def test_bootstrap_pairs_speakers_and_does_not_treat_clips_as_speakers(self):
        a = {"speaker1": [5, 10], "speaker2": [10, 20]}
        self.assertEqual(broad.cluster_interval(a, a, repetitions=100), [0, 0])
        self.assertEqual(broad.cluster_interval(a, repetitions=100), [0.5, 0.5])
        with self.assertRaises(ValueError):
            broad.cluster_interval(a, {"another": [5, 10]})
        cases = {"one": {"speaker": "same"}, "two": {"speaker": "same"}}
        rows = [dict(case="one", signedErrors=[0.05, 2], referenceWords=1, predictedWords=1),
                dict(case="two", signedErrors=[], referenceWords=2, predictedWords=0)]
        self.assertEqual(broad.clustered_counts(rows, cases), {"same": [1, 4]})


if __name__ == "__main__":
    unittest.main()
