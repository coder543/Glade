"""Model-free coverage for partial-export voice preservation."""
import copy
from pathlib import Path
import tempfile
import unittest

from bundle_metadata import preserve_example_voices


class VoiceMetadataTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name)
        self.current = dict(
            voices=["alba"], voice_prefix_positions={"alba": 2},
            layers=2, kv_heads=1, head_dimension=4, context_capacity=64,
        )
        self.previous = copy.deepcopy(self.current)
        self.previous["example_voices"] = {}
        for name, prefix in [("example-b", 3), ("example-a", 5)]:
            self.previous["voices"].append(name)
            self.previous["voice_prefix_positions"][name] = prefix
            self.previous["example_voices"][name] = dict(
                name=name, attribution="Corpus reader", license="CC BY 4.0",
                source="https://example.org/corpus", audioFingerprint="preserved",
            )
            for part in ("keys", "values"):
                (self.directory / f"{name}-{part}.f16").write_bytes(bytes(2 * prefix * 4 * 2))

    def tearDown(self):
        self.temporary.cleanup()

    def test_retains_curated_order_prefixes_and_attribution(self):
        preserve_example_voices(self.current, self.previous, self.directory)
        self.assertEqual(self.current["voices"], ["alba", "example-b", "example-a"])
        self.assertEqual(self.current["voice_prefix_positions"], self.previous["voice_prefix_positions"])
        self.assertEqual(self.current["example_voices"], self.previous["example_voices"])

    def test_rejects_missing_or_short_prefix_files(self):
        for contents in [None, bytes(2)]:
            with self.subTest(contents=contents):
                path = self.directory / "example-b-values.f16"
                if contents is None:
                    path.unlink()
                else:
                    path.write_bytes(contents)
                with self.assertRaisesRegex(ValueError, "geometry"):
                    preserve_example_voices(copy.deepcopy(self.current), self.previous, self.directory)

    def test_rejects_out_of_capacity_prefix(self):
        self.previous["voice_prefix_positions"]["example-b"] = 64
        with self.assertRaisesRegex(ValueError, "length"):
            preserve_example_voices(self.current, self.previous, self.directory)

    def test_rejects_identifiers_that_the_runtime_will_not_load(self):
        for name in ["example.voice", "example voice", "../example", "example\\voice"]:
            with self.subTest(name=name):
                previous = copy.deepcopy(self.previous)
                previous["voices"][1] = name
                previous["example_voices"][name] = previous["example_voices"].pop("example-b")
                previous["voice_prefix_positions"][name] = previous["voice_prefix_positions"].pop("example-b")
                with self.assertRaisesRegex(ValueError, "identifier"):
                    preserve_example_voices(copy.deepcopy(self.current), previous, self.directory)

    def test_rejects_inventory_mismatch_and_official_collision(self):
        self.previous["voices"].remove("example-a")
        with self.assertRaisesRegex(ValueError, "inventory"):
            preserve_example_voices(copy.deepcopy(self.current), self.previous, self.directory)
        self.previous["voices"].append("example-a")
        self.previous["example_voices"]["alba"] = self.previous["example_voices"]["example-a"]
        with self.assertRaisesRegex(ValueError, "collides"):
            preserve_example_voices(self.current, self.previous, self.directory)


if __name__ == "__main__":
    unittest.main()
