"""Export curated reference-voice KV states with each original Pocket checkpoint."""
import argparse
import gc
import hashlib
import json
from pathlib import Path

import torch
import soundfile as sf

from reference import load, REVISION, SOURCE_REVISION
from bundle_metadata import write_notice
LANGUAGES = [('en', 'english'), ('fr', 'french'), ('de', 'german'), ('pt', 'portuguese'),
             ('it', 'italian'), ('es', 'spanish'), ('nl', 'dutch')]


def update_index(directory):
    root = json.loads((directory / 'metadata.json').read_text())
    downloads = json.loads((directory / 'languages.json').read_text())
    for profile in root['language_profiles']:
        relative = profile['directory']
        metadata = json.loads((directory / relative / 'metadata.json').read_text())
        profile['voices'] = metadata['voices']
        additions = [f'{relative}/{voice}-{part}.f16' for voice in metadata.get('example_voices', {})
                     for part in ['keys', 'values']]
        language = next(row for row in downloads['languages'] if row['id'] == profile['id'])
        language['files'] = sorted(set(language['files']) | set(additions))
    (directory / 'metadata.json').write_text(json.dumps(root, indent=2) + '\n')
    required = set(downloads['sharedFiles']).union(*(set(row['files']) for row in downloads['languages']))
    for name in required:
        path = directory / name
        if path.is_file():
            downloads['fileSizes'][name] = path.stat().st_size
        elif name not in downloads['fileSizes']:
            raise ValueError(f'Missing download-group size: {name}')
    (directory / 'languages.json').write_text(json.dumps(downloads, indent=2) + '\n')


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['checkpoint', 'source', 'tokenizers', 'output']:
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--languages', nargs='+', choices=[key for key, _ in LANGUAGES],
                        default=[key for key, _ in LANGUAGES])
    args = parser.parse_args()
    torch.set_num_threads(4)
    resources = Path(__file__).resolve().parents[2] / 'GladeTools/Sources/GladeTools/Resources/Voices'
    examples = json.loads((resources / 'examples.json').read_text())
    root_metadata = json.loads((args.output / "metadata.json").read_text())
    inventory = root_metadata.get("language_profiles", [{"id": root_metadata.get("language"), "directory": ""}])
    for profile in inventory:
        identifier = profile["id"]
        if identifier not in args.languages:
            continue
        directory = args.output / profile["directory"]
        metadata_path = directory / 'metadata.json'
        metadata = json.loads(metadata_path.read_text())
        assert metadata['revision'] == REVISION and metadata['source_revision'] == SOURCE_REVISION
        variant = metadata["variant"]
        model = load(args.checkpoint, args.source, args.tokenizers / 'languages' / variant / 'tokenizer.json', variant)
        from pocket_tts.data.audio_utils import convert_audio
        metadata['example_voices'] = {}
        for example in examples:
            # Upstream's wave-module reader rejects float WAV headers. Decode
            # the stored sample losslessly, then use its normal channel/rate
            # conversion and audio-prompt path (including end_on_pause).
            values, rate = sf.read(resources / example['audioFile'], dtype='float32', always_2d=True)
            audio = convert_audio(torch.from_numpy(values.T.copy()), rate, model.config.mimi.sample_rate, 1)
            state = model.get_state_for_audio_prompt(audio)
            ordered = [state[layer.self_attn._module_absolute_name] for layer in model.flow_lm.transformer.layers]
            offsets = [int(part['offset'][0]) for part in ordered]
            assert len(offsets) == metadata["layers"] and len(set(offsets)) == 1
            positions = offsets[0]
            assert 0 < positions < metadata['context_capacity']
            # Same layers × heads × positions × head dimension layout used
            # for Kyutai's preset voices by export.py.
            caches = [part['cache'][:, 0, :positions].transpose(1, 2) for part in ordered]
            keys = torch.stack([part[0] for part in caches]).half()
            values = torch.stack([part[1] for part in caches]).half()
            assert keys.shape == (metadata["layers"], metadata["kv_heads"], positions, metadata["head_dimension"]) and keys.isfinite().all() and values.isfinite().all()
            for suffix, data in [('keys', keys), ('values', values)]:
                data.contiguous().numpy().tofile(directory / (example['id'] + '-' + suffix + '.f16'))
            name = example['id']
            if name not in metadata['voices']:
                metadata['voices'].append(name)
            metadata['voice_prefix_positions'][name] = positions
            metadata['example_voices'][name] = {key: example[key] for key in ['name', 'attribution', 'license', 'source']}
            metadata['example_voices'][name]['audioFingerprint'] = hashlib.sha256((resources / example['audioFile']).read_bytes()).hexdigest()
            print(f'{identifier}: {name}, {positions} prefix positions', flush=True)
        metadata_path.write_text(json.dumps(metadata, indent=2) + '\n')
        write_notice(directory, metadata)
        del model
        gc.collect()
    if "language_profiles" in root_metadata:
        update_index(args.output)


if __name__ == '__main__':
    main()
