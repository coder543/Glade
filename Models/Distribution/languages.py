"""Write exact optional-language download groups after packaging a TTS bundle."""
import argparse
import json
from pathlib import Path


def write(directory, default, shared, languages):
    # Documentation can change independently of the installed language assets.
    # Do not make its byte length a condition for downloading runtime files.
    shared = set(shared) - {'README.md'}
    languages = [dict(language, files=[p for p in language['files'] if p != 'README.md'])
                 for language in languages]
    all_files = set(shared).union(*(set(language['files']) for language in languages))
    assert all((directory / name).is_file() for name in all_files)
    result = dict(schemaVersion=1, defaultLanguage=default, sharedFiles=sorted(shared),
                  languages=languages, fileSizes={name: (directory / name).stat().st_size for name in sorted(all_files)})
    (directory / 'languages.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    return result


def kokoro(directory):
    metadata = json.loads((directory / 'metadata.json').read_text())
    files = {p.relative_to(directory).as_posix() for p in directory.rglob('*') if p.is_file()
             and not any(part.startswith('.') for part in p.relative_to(directory).parts)
             and p.name != 'README.md'}
    shared = {p for p in files if not p.startswith('frontend/') and not p.endswith('.f32') and p != 'languages.json'}
    shared |= {'cpu.f32', 'frontend/metadata.json', 'frontend/MISAKI-LICENSE', 'frontend/NOTICE'}
    names = {'en-US': 'English (US)', 'en-GB': 'English (UK)', 'es': 'Spanish', 'fr-FR': 'French',
             'hi': 'Hindi', 'it': 'Italian', 'pt-BR': 'Portuguese (Brazil)', 'ja': 'Japanese', 'zh': 'Mandarin Chinese'}
    profiles = []
    for language in metadata['frontend']['languages']:
        required = {v + '.f32' for v, lang in metadata['voice_languages'].items() if lang == language}
        if language in ['en-US', 'en-GB']:
            required |= {'frontend/tensors.json', 'frontend/weights.f32', 'frontend/BART-LICENSE',
                         'frontend/SPACY-LICENSE', 'frontend/SPACY-SOURCES'}
            prefix = 'us' if language == 'en-US' else 'gb'
            required |= {f'frontend/{prefix}_{rank}.json.zlib' for rank in ['gold', 'silver']}
        if language == 'ja': required |= {p for p in files if p.startswith('frontend/japanese/')}
        if language == 'zh': required |= {p for p in files if p.startswith('frontend/chinese/')}
        if language not in ['en-US', 'ja', 'zh']:
            required |= {f'frontend/multilingual/{name}' for name in ['config.json', 'tensors.json', 'weights.f32', 'LICENSE', 'GRUUT-LICENSE', 'NOTICE']
                         if f'frontend/multilingual/{name}' in files}
            if language != 'en-GB': required.add(f'frontend/multilingual/{language}.json.zlib')
        profiles.append(dict(id=language, name=names[language], files=sorted(required)))
    covered = shared.union(*(set(p['files']) for p in profiles))
    assert covered == files - {'languages.json'}, (files - covered, covered - files)
    return write(directory, 'en-US', shared, profiles)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    kokoro(args.directory)
