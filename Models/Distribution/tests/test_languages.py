import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


spec = importlib.util.spec_from_file_location("language_groups", Path(__file__).parents[1] / "languages.py")
language_groups = importlib.util.module_from_spec(spec)
spec.loader.exec_module(language_groups)


class LanguagePublicationTests(unittest.TestCase):
    def test_documentation_edits_do_not_invalidate_download_groups(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "weights.bin").write_bytes(b"shared weights")
            (root / "voice.bin").write_bytes(b"voice")
            readme = root / "README.md"
            readme.write_text("Initial documentation")
            groups = [{"id": "en", "name": "English", "files": ["voice.bin"]}]
            before = language_groups.write(root, "en", {"weights.bin", "README.md"}, groups)
            readme.write_text("A longer explanation, updated independently of the model assets.")
            after = language_groups.write(root, "en", {"weights.bin", "README.md"}, groups)
            self.assertEqual(before, after)
            self.assertEqual(after["sharedFiles"], ["weights.bin"])
            self.assertEqual(after["fileSizes"], {"voice.bin": 5, "weights.bin": 14})
            self.assertEqual(json.loads((root / "languages.json").read_text()), after)

    def test_runtime_size_changes_remain_visible(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            weight = root / "weights.bin"
            weight.write_bytes(b"first")
            groups = [{"id": "en", "name": "English", "files": ["weights.bin"]}]
            before = language_groups.write(root, "en", set(), groups)
            weight.write_bytes(b"replacement")
            after = language_groups.write(root, "en", set(), groups)
            self.assertNotEqual(before["fileSizes"], after["fileSizes"])


if __name__ == "__main__":
    unittest.main()
