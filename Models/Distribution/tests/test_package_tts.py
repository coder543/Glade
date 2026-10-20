import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


spec = importlib.util.spec_from_file_location(
    "package_tts", Path(__file__).parents[1] / "package_tts.py")
package_tts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(package_tts)


class TTSPackagingTests(unittest.TestCase):
    def write(self, root, name, value):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(value, bytes):
            path.write_bytes(value)
        else:
            path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")

    def tiny_fixture(self, root):
        metadata = dict(
            model_family="mingTinyTTS", schema_version=1,
            tokenizer="tokenizer.json", tokenizer_config="tokenizer_config.json",
            special_tokens_map="special_tokens_map.json",
            language_configuration="language/language.json",
            language_source_configuration="language/config.json",
            speaker_configuration="speaker/metadata.json",
            audio_configuration="audio/metadata.json",
            builtin_voices=[dict(id="US_Stella", language="en"),
                            dict(id="灵信远_中性", language="zh")],
            sampler=dict(state_arithmetic="float32", velocity_arithmetic="bfloat16"),
            source_revision="fixture-revision",
        )
        self.write(root, "metadata.json", metadata)
        for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                     "added_tokens.json", "upstream-config.json", "language/config.json"):
            self.write(root, name, dict(fixture=name))
        self.write(root, "language/language.json", dict(
            modelFamily="ming_3_tts_tiny_language", weights="mapped-weights.json"))
        self.write(root, "language/mapped-weights.json", dict(
            modelFamily="ming_3_tts_tiny_language", file="weights.bin", alignment=16384,
            tensors={"fixture": dict(offset=0, bytes=8, shape=[2], dtype="uint32")}))
        self.write(root, "language/weights.bin", bytes(range(8)) + bytes(16376))
        self.write(root, "speaker/metadata.json", dict(
            model_family="campPlusSpeaker", feature_contract=dict(pad_or_trim_reference=False)))
        self.write(root, "speaker/speaker-network.json", dict(
            modelFamily="ming_3_tts_tiny_speaker", weights="speaker-weights.safetensors"))
        self.write(root, "speaker/speaker-weights.safetensors", b"fixture speaker weights")
        self.write(root, "audio/metadata.json", dict(
            model_family="mingTinyTTSAudio", resources="resources.json", resource_data="resources.f32",
            codec_window_resource="audio.decoder.head.istft.window",
            assets=[dict(name="flow"), dict(name="codec-0")]))
        self.write(root, "audio/resources.json", {"window": dict(offset=0, count=2, shape=[2])})
        self.write(root, "audio/resources.f32", b"\x00\x00\x80?\x00\x00\x00?")
        for name in ("flow", "codec-0"):
            self.write(root, f"audio/{name}.aimodel/main.mlirb", b"source graph fixture")
            self.write(root, f"audio/{name}.aimodel/main.hash", hashlib.sha256(b"source graph fixture").digest())
            self.write(root, f"audio/{name}.aimodel/metadata.json", dict(fixture=name))
            self.write(root, f"audio/{name}.aimodel/debug/private.txt", b"authoring debug fixture")
        for name in ("LICENSE", "CODE-LICENSE", "NOTICE"):
            self.write(root, name, ("Fixture " + name).encode())
        for name in ("assembly.json", "language/quantization-report.json", "speaker/reference.json",
                     "audio/conversion-report.json", "audio/reference/fixture.f32", "samples/test.wav"):
            self.write(root, name, b"must not be distributed")

    def fake_asset(self, source, target, name):
        self.assertTrue((source / "main.mlirb").is_file())
        target.mkdir()
        raw = b"fixture graph with authoring metadata stripped"
        (target / "main.mlirb").write_bytes(raw)
        (target / "main.hash").write_bytes(hashlib.sha256(raw).digest())
        return dict(asset=name, bytes=len(raw), signatures_and_statistics_unchanged=True)

    def paradee_fixture(self, root):
        assets = ["text", "prosody", "acoustic", "head"]
        self.write(root, "metadata.json", dict(
            model_family="paradee", schema_version=2, model_version="1.1",
            model_names=assets, cpu_storage="float16",
            frontend=dict(directory="frontend"),
            head=dict(architecture="source_filter_v2", resource_layout="signal.json",
                      resource_data="signal.f32")))
        for name in ("cpu.json", "signal.json", "frontend/metadata.json"):
            self.write(root, name, dict(fixture=name))
        for name in ("cpu.f16", "signal.f32", "frontend/weights.f32", "LICENSE"):
            self.write(root, name, ("Fixture " + name).encode())
        for name in assets:
            self.write(root, name + ".aimodel/main.mlirb", b"source graph fixture")
            self.write(root, name + ".aimodel/main.hash", hashlib.sha256(b"source graph fixture").digest())
            self.write(root, name + ".aimodel/metadata.json", dict(fixture=name))
        self.write(root, "fixture/waveform.f32", b"not a runtime resource")

    def test_paradee_keeps_signal_and_frontend_bytes_without_authoring_fixtures(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, output = root / "source", root / "package"
            self.paradee_fixture(source)
            with patch.object(package_tts, "_package_asset", side_effect=self.fake_asset):
                package_tts.package(source, output)
            for name in ("metadata.json", "cpu.f16", "signal.json", "signal.f32",
                         "frontend/metadata.json", "frontend/weights.f32"):
                self.assertEqual((source / name).read_bytes(), (output / name).read_bytes())
            self.assertTrue((output / "head.aimodel/main.mlirb").is_file())
            self.assertFalse((output / "fixture").exists())
            self.assertFalse((output / "vocoder.aimodel").exists())

    def test_paradee_missing_signal_is_rejected_before_output_creation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, output = root / "source", root / "package"
            self.paradee_fixture(source)
            (source / "signal.f32").unlink()
            with self.assertRaises(FileNotFoundError):
                package_tts.package(source, output)
            self.assertFalse(output.exists())

    def test_paradee_v10_packages_its_own_waveform_architecture(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, output = root / "source", root / "package"
            self.paradee_fixture(source)
            metadata = json.loads((source / "metadata.json").read_text())
            metadata.update(model_version="1.0", model_names=["text", "prosody", "acoustic", "vocoder"],
                            head=dict(architecture="istft_phase_corrected"))
            self.write(source, "metadata.json", metadata)
            (source / "head.aimodel").rename(source / "vocoder.aimodel")
            (source / "signal.f32").unlink()
            (source / "signal.json").unlink()
            with patch.object(package_tts, "_package_asset", side_effect=self.fake_asset):
                package_tts.package(source, output)
            self.assertTrue((output / "vocoder.aimodel/main.mlirb").is_file())
            self.assertFalse((output / "head.aimodel").exists())
            self.assertFalse((output / "signal.f32").exists())
            self.assertEqual((source / "metadata.json").read_bytes(), (output / "metadata.json").read_bytes())

    def test_tiny_packages_only_declared_runtime_files_without_changing_metadata_or_weights(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, output = root / "source", root / "package"
            self.tiny_fixture(source)
            assets, resources = package_tts.package_contents(source)
            self.assertEqual(assets, ["audio/flow", "audio/codec-0"])
            before = {name: (source / name).read_bytes() for name in resources}
            with patch.object(package_tts, "_package_asset", side_effect=self.fake_asset) as rewrite:
                records = package_tts.package(source, output)
            self.assertEqual(rewrite.call_count, 2)
            self.assertEqual([row["asset"] for row in records], assets)
            for name, data in before.items():
                self.assertEqual((output / name).read_bytes(), data, name)
                self.assertEqual((source / name).read_bytes(), data, name)
            expected = set(resources)
            expected.update(f"{name}.aimodel/{leaf}" for name in assets
                            for leaf in ("main.mlirb", "main.hash"))
            actual = {str(path.relative_to(output)) for path in output.rglob("*") if path.is_file()}
            self.assertEqual(actual, expected)
            self.assertEqual(json.loads((output / "metadata.json").read_text())["builtin_voices"],
                             json.loads((source / "metadata.json").read_text())["builtin_voices"])

    def test_tiny_rejects_missing_required_notice_before_creating_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, output = root / "source", root / "package"
            self.tiny_fixture(source)
            (source / "CODE-LICENSE").unlink()
            with self.assertRaises(FileNotFoundError):
                package_tts.package(source, output)
            self.assertFalse(output.exists())

    def test_tiny_rejects_escaped_or_missing_weights_before_creating_output(self):
        for mode in ("traversal", "symlink", "missing"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                source, output = root / "source", root / "package"
                self.tiny_fixture(source)
                if mode == "traversal":
                    self.write(source, "language/mapped-weights.json", dict(
                        modelFamily="ming_3_tts_tiny_language", file="../outside.bin"))
                else:
                    weight = source / "language/weights.bin"
                    weight.unlink()
                    if mode == "symlink":
                        (root / "outside.bin").write_bytes(b"outside fixture")
                        weight.symlink_to(root / "outside.bin")
                with self.assertRaises((ValueError, FileNotFoundError)):
                    package_tts.package(source, output)
                self.assertFalse(output.exists())

    def test_tiny_rejects_missing_or_escaping_graph_files_before_creating_output(self):
        for leaf in ("main.mlirb", "main.hash", "metadata.json"):
            for mode in ("missing", "symlink"):
                with self.subTest(leaf=leaf, mode=mode), tempfile.TemporaryDirectory() as temporary:
                    root = Path(temporary)
                    source, output = root / "source", root / "package"
                    self.tiny_fixture(source)
                    path = source / "audio/flow.aimodel" / leaf
                    path.unlink()
                    if mode == "symlink":
                        outside = root / "outside.bin"
                        outside.write_bytes(b"outside graph fixture")
                        path.symlink_to(outside)
                    with self.assertRaises((ValueError, FileNotFoundError)):
                        package_tts.package(source, output)
                    self.assertFalse(output.exists())

    def test_dense_frontend_directory_keeps_its_existing_destination(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, output = root / "source", root / "package"
            self.write(source, "metadata.json", dict(model_family="mingTTS", assets=[dict(name="flow")]))
            for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                         "added_tokens.json", "embeddings.f16", "resources.json", "resources.f32",
                         "upstream-config.json", "frontend/en/rules.fst", "flow.aimodel/main.mlirb",
                         "flow.aimodel/main.hash", "flow.aimodel/metadata.json"):
                self.write(source, name, b"dense fixture")
            with patch.object(package_tts, "_package_asset", side_effect=self.fake_asset):
                package_tts.package(source, output)
            self.assertEqual((output / "frontend/en/rules.fst").read_bytes(), b"dense fixture")
            self.assertFalse((output / "frontend/frontend").exists())


if __name__ == "__main__":
    unittest.main()
