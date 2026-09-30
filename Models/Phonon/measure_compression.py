"""Compare lossless download sizes; verify every decoded byte using public codecs.

This does not change an .aimodel or implement compressed model delivery.
LZRAVEN requires macOS 27 and can be decoded through public Compression on iOS 27.
"""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import time
import zstandard as zstd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--models-only',action='store_true',help='Exclude probe tensors and host files; measure only .aimodel contents')
    p.add_argument('--codecs',nargs='+',choices=['zstd3','zstd19','lzfse','lzraven'],
        default=['zstd3','zstd19','lzfse','lzraven'])
    a = p.parse_args()
    lib = ctypes.CDLL('/usr/lib/libcompression.dylib')
    for name in ['compression_encode_buffer','compression_decode_buffer']:
        fn = getattr(lib,name)
        fn.restype = ctypes.c_size_t
        fn.argtypes = [ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_int]
    files = []
    for path in sorted(a.bundle.iterdir()):
        if path.name.startswith('reference'): continue
        files.extend(sorted(f for f in path.rglob('*') if f.is_file()) if path.is_dir() else [path])
    if a.models_only:
        files = [path for path in files if any(part.endswith('.aimodel') for part in path.parts)]
    rows = []
    for path in files:
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).digest()
        row = dict(file=str(path.relative_to(a.bundle)),raw_bytes=len(raw),codecs={})
        # Small metadata remains plain in these size estimates.
        if len(raw) < 100000:
            for name in a.codecs:
                row['codecs'][name] = dict(bytes=len(raw),encode_seconds=0,decode_seconds=0)
        else:
            for name,level in [('zstd3',3),('zstd19',19)]:
                if name not in a.codecs: continue
                start = time.perf_counter(); encoded = zstd.ZstdCompressor(level=level).compress(raw)
                encode_seconds = time.perf_counter()-start
                start = time.perf_counter(); decoded = zstd.ZstdDecompressor().decompress(encoded)
                decode_seconds = time.perf_counter()-start
                assert hashlib.sha256(decoded).digest() == digest
                row['codecs'][name] = dict(bytes=len(encoded),encode_seconds=encode_seconds,decode_seconds=decode_seconds)
                del encoded,decoded
            source = ctypes.create_string_buffer(raw)
            for name,algorithm in [('lzfse',0x801),('lzraven',0xD05)]:
                if name not in a.codecs: continue
                output = ctypes.create_string_buffer(len(raw)+1048576)
                start = time.perf_counter()
                count = lib.compression_encode_buffer(output,len(output),source,len(raw),None,algorithm)
                encode_seconds = time.perf_counter()-start
                assert count > 0, (path,name)
                decoded = ctypes.create_string_buffer(len(raw))
                start = time.perf_counter()
                restored = lib.compression_decode_buffer(decoded,len(raw),output,count,None,algorithm)
                decode_seconds = time.perf_counter()-start
                assert restored == len(raw) and hashlib.sha256(decoded.raw).digest() == digest
                row['codecs'][name] = dict(bytes=count,encode_seconds=encode_seconds,decode_seconds=decode_seconds)
                del output,decoded
            del source
        rows.append(row)
        totals = {codec:{key:sum(r['codecs'][codec][key] for r in rows)
            for key in ['bytes','encode_seconds','decode_seconds']} for codec in rows[0]['codecs']}
        a.output.write_text(json.dumps(dict(bundle=str(a.bundle),raw_bytes=sum(r['raw_bytes'] for r in rows),
            complete=len(rows)==len(files),codecs=totals,files=rows,
            scope='Each file compressed independently; small metadata stays plain. Every decoded file hash matches. These are size/decompression experiments, not an implemented download format.'),indent=2)+'\n')
        print(row['file'],{k:v['bytes'] for k,v in row['codecs'].items()},flush=True)


if __name__ == '__main__': main()
