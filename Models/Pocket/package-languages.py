"""Package independent six-layer Pocket language profiles and optional downloads."""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Distribution'))
from package_tts import package
from languages import write

PROFILES = [
    ('en', 'english', 'English'), ('fr', 'french', 'French'), ('de', 'german', 'German'),
    ('pt', 'portuguese', 'Portuguese'), ('it', 'italian', 'Italian'),
    ('es', 'spanish', 'Spanish'), ('nl', 'dutch', 'Dutch'),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exports', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    profiles, downloads, reports = [], [], {}
    for identifier, source, name in PROFILES:
        relative = 'profiles/' + identifier
        target = args.output / relative
        reports[identifier] = package(args.exports / source, target)
        metadata = json.loads((target / 'metadata.json').read_text())
        assert metadata['language'] == identifier
        profiles.append(dict(id=identifier, name=name, directory=relative, voices=metadata['voices']))
        downloads.append(dict(id=identifier, name=name, files=sorted(
            p.relative_to(args.output).as_posix() for p in target.rglob('*') if p.is_file())))
    for name in ['LICENSE', 'CODE-LICENSE']:
        shutil.copyfile(args.exports / 'english' / name, args.output / name)
    (args.output / 'metadata.json').write_text(json.dumps(dict(schema_version=2,model_family='pocket',
        default_language='en',language_profiles=profiles),indent=2) + '\n')
    (args.output / 'NOTICE').write_text(
        'Pocket TTS weights, tokenizers and official preset conditioning: Kyutai, CC-BY-4.0.\n'
        'https://huggingface.co/kyutai/pocket-tts\n'
        'https://huggingface.co/kyutai/pocket-tts-without-voice-cloning\n'
        'Original runtime: Kyutai, MIT. https://github.com/kyutai-labs/pocket-tts\n'
        'English presets Alba (Alba MacKenna) and Anna (VCTK p228) use CC-BY-4.0 reference recordings.\n'
        'Other presets are the official per-language Estelle, Juergen, Rafael, Giovanni, Lola and Daan caches.\n')
    write(args.output, 'en', ['metadata.json','LICENSE','CODE-LICENSE','NOTICE'], downloads)
    (args.output.parent / 'packaging-report.json').write_text(json.dumps(reports,indent=2) + '\n')


if __name__ == '__main__': main()
