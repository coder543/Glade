"""Select an export mode without changing or duplicating the source checkpoint."""
from contextlib import contextmanager
import json
from pathlib import Path
import tempfile


@contextmanager
def checkpoint_mode(directory, mode=None):
    directory = Path(directory).resolve(strict=True)
    spec = json.loads((directory / 'fluid-source.json').read_text())
    selected = mode or spec['mode']
    if (spec['repository'] != 'FluidVoice-Labs/fluid-speech-pro'
            or spec['mode'] not in ('verbatim', 'clean') or selected not in ('verbatim', 'clean')):
        raise ValueError('unsupported Fluid Speech source or mode')
    if selected == spec['mode']:
        yield directory
        return
    with tempfile.TemporaryDirectory(prefix='fluid-source-') as temporary:
        view = Path(temporary)
        for path in directory.iterdir():
            if path.name != 'fluid-source.json':
                (view / path.name).symlink_to(path)
        (view / 'fluid-source.json').write_text(json.dumps(dict(spec, mode=selected)) + '\n')
        yield view
