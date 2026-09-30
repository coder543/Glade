"""Measure reversible bit-plane filters around ordinary lossless compression.

This changes transfer bytes only. The reconstructed .aimodel must match its
input SHA-256 exactly. It is not quantization or an installed-size reduction.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import zstandard as zstd


def shuffle(raw, word_bytes, words_per_block, inverse=False):
    block_bytes = word_bytes*words_per_block
    usable = len(raw)//block_bytes*block_bytes
    source = np.frombuffer(raw[:usable],dtype=np.uint8)
    if inverse:
        bits = np.unpackbits(source.reshape(-1,word_bytes*8,words_per_block//8),
            axis=2,bitorder='little').transpose(0,2,1)
    else:
        bits = np.unpackbits(source.reshape(-1,words_per_block,word_bytes),
            axis=2,bitorder='little').transpose(0,2,1)
    result = np.packbits(bits,axis=2,bitorder='little').tobytes()
    return result+raw[usable:]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--word-bytes',type=int,nargs='+',default=[1,2,3,4,6,8])
    p.add_argument('--block-words',type=int,nargs='+',default=[512,4096])
    p.add_argument('--level',type=int,default=3)
    a=p.parse_args()
    raw=a.input.read_bytes(); digest=hashlib.sha256(raw).hexdigest()
    rows=[]
    for width,block in [(0,0)]+[(w,b) for w in a.word_bytes for b in a.block_words]:
        start=time.perf_counter()
        filtered=shuffle(raw,width,block) if width else raw
        encode_start=time.perf_counter()
        encoded=zstd.ZstdCompressor(level=a.level).compress(filtered)
        decode_start=time.perf_counter()
        decoded=zstd.ZstdDecompressor().decompress(encoded)
        if width: decoded=shuffle(decoded,width,block,inverse=True)
        end=time.perf_counter()
        assert hashlib.sha256(decoded).hexdigest()==digest
        row=dict(word_bytes=width,block_words=block,bytes=len(encoded),
            filter_seconds=encode_start-start,encode_seconds=decode_start-encode_start,
            decode_and_unfilter_seconds=end-decode_start)
        rows.append(row); print(row,flush=True)
        a.output.write_text(json.dumps(dict(input=str(a.input),raw_bytes=len(raw),sha256=digest,
            codec=f'zstd{a.level}',results=rows),indent=2)+'\n')


if __name__=='__main__': main()
