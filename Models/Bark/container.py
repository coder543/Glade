"""Decode the published Bark row palettes and integer scales without requantization.

The wire format is documented by ConwayResearch's bark_loader.py. ANS symbol
models use constriction's non-perfect categorical construction, just as upstream.
Only one compressed tensor is retained alongside its expanded array at a time.
"""
import json
import lzma
import math
import numpy as np


def read_exact(stream, count):
    if not isinstance(count, int) or count < 0 or count > 256_000_000:
        raise ValueError('invalid Bark section length')
    data = stream.read(count)
    if len(data) != count:
        raise ValueError('truncated Bark section')
    return data


def header(stream):
    size = int.from_bytes(read_exact(stream, 8), 'little')
    if not 0 < size <= 2_000_000:
        raise ValueError('invalid Bark header size')
    result = json.loads(read_exact(stream, size))
    if result.get('format') not in ('bark-levels-v2', 'bark-levels-v3'):
        raise ValueError('unsupported Bark container')
    names = [entry['n'] for entry in result['index']]
    if len(names) != len(set(names)):
        raise ValueError('duplicate Bark tensor')
    return result


def blob(stream, entry, size_key, compression_key=None):
    data = read_exact(stream, entry[size_key])
    return lzma.decompress(data) if compression_key and entry.get(compression_key) else data


def categorical(counts):
    import constriction
    counts = np.asarray(counts, np.float64)
    if not np.isfinite(counts).all() or np.any(counts < 0) or counts.sum() <= 0:
        raise ValueError('invalid Bark symbol frequencies')
    return constriction.stream.model.Categorical(counts / counts.sum(), perfect=False)


def integer_codes(stream, entry):
    """Return original signed codes/scales for lossless decoder repackaging."""
    import constriction
    shape = entry['shape']
    bits = int(entry['k'][-1])
    scale = np.frombuffer(blob(stream, entry, 's', 'zs'), '<f2').copy()
    frequencies = np.frombuffer(blob(stream, entry, 'meta'), '<u4')
    if len(frequencies) != 2 ** bits - 1 or len(shape) < 2 or len(scale) != shape[0]:
        raise ValueError('invalid Bark integer metadata')
    words = np.frombuffer(blob(stream, entry, 'b'), '<u4').copy()
    codes = constriction.stream.stack.AnsCoder(words).decode(categorical(frequencies), math.prod(shape))
    return codes.astype(np.int32).reshape(shape) - (2 ** (bits - 1) - 1), scale


def tensor(stream, entry):
    import constriction
    shape = entry['shape']
    if not isinstance(shape, list) or any(type(x) is not int or x <= 0 for x in shape):
        raise ValueError('invalid Bark shape')
    count = math.prod(shape)
    if count > 50_000_000:
        raise ValueError('oversized Bark tensor')
    kind = entry['k']
    if kind == 'levels2':
        levels = entry['K']
        if len(shape) < 2 or levels not in (2, 3):
            raise ValueError('unsupported Bark palette')
        rows, columns = shape[0], math.prod(shape[1:])
        palette = np.frombuffer(blob(stream, entry, 'lev', 'zl'), '<f2').reshape(rows, levels)
        meta = blob(stream, entry, 'meta')
        class_bytes = (columns + 1) // 2
        if len(meta) != class_bytes + 16 * (2 * levels + 1) * 4:
            raise ValueError('invalid Bark palette metadata')
        packed = np.frombuffer(meta[:class_bytes], np.uint8)
        classes = np.stack([packed >> 4, packed & 15], axis=1).reshape(-1)[:columns]
        frequencies = np.frombuffer(meta[class_bytes:], '<u4').reshape(16, 2 * levels + 1)
        words = np.frombuffer(blob(stream, entry, 'b'), '<u4').copy()
        coder = constriction.stream.stack.AnsCoder(words)
        codes = np.empty((rows, columns), np.uint8)
        for group in range(16):
            selected = np.flatnonzero(classes == group)
            if not len(selected):
                continue
            symbols = coder.decode(categorical(frequencies[group]), rows * len(selected))
            codes[:, selected] = symbols.reshape(len(selected), rows).T
        magnitude = np.where(codes <= levels, codes, codes - levels)
        values = np.concatenate([np.zeros((rows, 1), np.float32), palette.astype(np.float32)], axis=1)
        values = np.take_along_axis(values, magnitude.astype(np.intp), axis=1)
        return np.where(codes > levels, -values, values).reshape(shape)
    if kind in ('ansint5', 'ansint6'):
        signed, scale = integer_codes(stream, entry)
        return (signed.astype(np.float32).reshape(len(scale), -1) * scale.astype(np.float32)[:, None]).reshape(shape)
    if kind == 'raw':
        dtype = {'torch.int64': '<i8', 'torch.int32': '<i4', 'torch.float16': '<f2',
                 'torch.float32': '<f2', 'torch.bfloat16': '<f2'}.get(entry['dtype'])
        if dtype is None:
            raise ValueError('unsupported Bark raw dtype')
        return np.frombuffer(blob(stream, entry, 'b', 'zr'), dtype).copy().reshape(shape)
    raise ValueError(f'unsupported Bark tensor encoding: {kind}')


def read_tensors(path):
    with open(path, 'rb') as stream:
        manifest = header(stream)
        for entry in manifest['index']:
            value = tensor(stream, entry)
            if not np.isfinite(value).all():
                raise ValueError(f'nonfinite Bark tensor: {entry["n"]}')
            yield entry['n'], value
        if stream.read(1):
            raise ValueError('trailing Bark payload')
