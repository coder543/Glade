import hashlib
from contextlib import redirect_stderr
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('package_asr', Path(__file__).parents[1]/'package.py')
package = importlib.util.module_from_spec(spec)
spec.loader.exec_module(package)


class ASRPackagingTests(unittest.TestCase):
    def fixture(self, root, seconds=60):
        root.mkdir()
        metadata = dict(format='parakeet-tdt-coreai-v1',
            repository='ConwayResearch/Underdog-Bark-3.0-Plus', frame_buckets=[768],
            leading_silence_samples=4000, encoder_stage_boundaries=[0, 24],
            decoder_graph_layout='batched-only', decoder_storage='packed-v1')
        policy = dict(profile='quality', chunk_policy='quiet', chunk_seconds=seconds,
            encoder_concurrency=2, decoder='ane', decoder_batch_size=32,
            decoder_reuse_outputs=True, decoder_cache_features=True)
        (root/'metadata.json').write_text(json.dumps(metadata))
        (root/'runtime.json').write_text(json.dumps(policy))
        for name in ['decoder-packed.json', 'decoder.bin', 'vocabulary.json', 'mel-filter.f32',
                     'window.f32', 'LICENSE', 'NOTICE', 'reference-features.f32']:
            (root/name).write_bytes(b'fixture')
        for name in ['encoder_0', 'subsampling', 'decoder_batch']:
            (root/(name+'.aimodel')).mkdir()
        return policy

    def test_packaging_retains_quality_profile_ane_decoder_and_evaluated_padding(self):
        class FakeAsset:
            metadata = {}
            @property
            def program(self): return self
            def summary(self): return 'same signatures and operations'
            def save_asset(self, target, metadata):
                target.mkdir()
                raw = b'fixture graph'
                (target/'main.mlirb').write_bytes(raw)
                (target/'main.hash').write_bytes(hashlib.sha256(raw).digest())
                return self
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory)/'source', Path(directory)/'output'
            expected = self.fixture(source)
            args = ['package', '--source', str(source), '--output', str(output), '--preserve-runtime']
            with patch('sys.argv', args), patch.object(package.AIModelAsset, 'load', return_value=FakeAsset()), \
                    patch.object(package, 'strip_debug_info'):
                package.main()
            self.assertEqual(json.loads((output/'runtime.json').read_text()), expected)
            self.assertTrue((output/'decoder_batch.aimodel/main.mlirb').is_file())
            self.assertTrue((output/'decoder.bin').is_file())
            self.assertFalse((output/'decoder.f32').exists())
            self.assertTrue((output/'LICENSE').is_file())
            self.assertFalse((output/'reference-features.f32').exists())

    def test_padding_reduces_the_packaged_chunk_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory)/'source', Path(directory)/'output'
            self.fixture(source, seconds=61.3)
            with patch('sys.argv', ['package', '--source', str(source), '--output', str(output), '--preserve-runtime']):
                with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                    package.main()
            self.assertFalse(output.exists())

    def test_preserving_policy_rejects_overrides_instead_of_ignoring_them(self):
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory)/'source', Path(directory)/'output'
            self.fixture(source)
            for override in [['--profile', 'fast'], ['--chunk-seconds', '20'], ['--chunk-policy', 'fixed']]:
                with patch('sys.argv', ['package', '--source', str(source), '--output', str(output),
                                        '--preserve-runtime'] + override):
                    with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                        package.main()

    def test_invalid_source_runtime_is_rejected_before_publishing_files(self):
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory)/'source', Path(directory)/'output'
            expected = self.fixture(source)
            for bad in [dict(encoder_concurrency=0), dict(encoder_concurrency=True),
                        dict(decoder_batch_size=129), dict(decoder_cache_features=1),
                        dict(decoder='cpu'), dict(chunk_seconds=float('inf'))]:
                (source/'runtime.json').write_text(json.dumps(dict(expected, **bad)))
                with patch('sys.argv', ['package', '--source', str(source), '--output', str(output),
                                        '--preserve-runtime']):
                    with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                        package.main()
                self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
