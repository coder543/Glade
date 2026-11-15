"""Black-box controls for the publisher's complete MLX/ONNX and reduced GGUF.

Load once, then warm up and measure complete passes over the same frozen cuts.
All frontends are the published implementations; Glade is not imported here.
"""
import argparse
import ctypes
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import resource
import time
import numpy as np
import soundfile as sf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['mlx', 'onnx', 'gguf'], required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--audio', type=Path, required=True)
    parser.add_argument('--chunks', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--runs', type=int, default=3)
    parser.add_argument('--mlx-bits', type=int, choices=[0, 8], default=0)
    parser.add_argument('--mlx-dtype', choices=['bf16', 'fp32'], default='bf16')
    parser.add_argument('--clean-mode', action='store_true', help='MLX only: merge the publisher\'s trained clean adapter')
    parser.add_argument('--onnx-quantization', choices=['int8', 'fp32'], default='int8')
    parser.add_argument('--threads', type=int, default=0)
    parser.add_argument('--cpp-library', type=Path)
    parser.add_argument('--cpp-cpu', action='store_true')
    a = parser.parse_args()
    if a.output.exists() or not 1 <= a.runs <= 10:
        parser.error('choose a fresh output and 1–10 measured passes')
    if a.threads < 0 or (a.threads and a.backend != 'onnx'):
        parser.error('--threads is a nonnegative ONNX-only override; zero uses the runtime default')
    if a.clean_mode and a.backend != 'mlx':
        parser.error('--clean-mode requires the publisher MLX model')
    pcm, rate = sf.read(a.audio, dtype='float32')
    if rate != 16000 or pcm.ndim != 1:
        parser.error('audio must be mono 16 kHz')
    spans = [tuple(map(int, line.split())) for line in a.chunks.read_text().splitlines()] if a.chunks else [(0, len(pcm))]
    next_sample = 0
    chunks = []
    for start, count in spans:
        if start != next_sample or count <= 0 or start + count > len(pcm):
            raise ValueError('chunk plan must cover each original sample exactly once')
        chunks.append(np.ascontiguousarray(pcm[start:start + count]))
        next_sample += count
    if next_sample != len(pcm):
        raise ValueError('incomplete audio coverage')
    versions = {}
    begin = time.perf_counter()
    if a.backend == 'mlx':
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
        spec = importlib.util.spec_from_file_location('publisher_fluid_mlx', a.model / 'fluid_speech_mlx.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        dtype = mx.bfloat16 if a.mlx_dtype == 'bf16' else mx.float32
        model = module.load(str(a.model), bits=a.mlx_bits or None, dtype=dtype, clean_mode=a.clean_mode)
        mx.eval(model.parameters())
        def recognize(chunk):
            # Match transcribe()'s audio dtype as well as the floating weights.
            mel = module.log_mel(mx.array(chunk, dtype=dtype), model.preprocessor_config)
            return model.generate(mel)[0].text
        versions = {name: importlib.metadata.version(name) for name in ['mlx', 'parakeet-mlx']}
    elif a.backend == 'onnx':
        import onnx_asr
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = a.threads
        model = onnx_asr.load_model('nemo-conformer-tdt', str(a.model),
                                   quantization='int8' if a.onnx_quantization == 'int8' else None,
                                   providers=['CPUExecutionProvider'], sess_options=options)
        def recognize(chunk):
            return model.recognize(chunk, sample_rate=16000)
        versions = {name: importlib.metadata.version(name) for name in ['onnx-asr', 'onnxruntime']}
    else:
        if a.cpp_library is None:
            parser.error('GGUF requires --cpp-library')
        if a.cpp_cpu:
            os.environ['PARAKEET_DEVICE'] = 'cpu'
        library = ctypes.CDLL(str(a.cpp_library.resolve()))
        library.parakeet_capi_load.argtypes = [ctypes.c_char_p]
        library.parakeet_capi_load.restype = ctypes.c_void_p
        library.parakeet_capi_load_error.restype = ctypes.c_char_p
        library.parakeet_capi_transcribe_pcm.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.c_int]
        library.parakeet_capi_transcribe_pcm.restype = ctypes.c_void_p
        library.parakeet_capi_free_string.argtypes = [ctypes.c_void_p]
        library.parakeet_capi_free_string.restype = None
        library.parakeet_capi_last_error.argtypes = [ctypes.c_void_p]
        library.parakeet_capi_last_error.restype = ctypes.c_char_p
        library.parakeet_capi_free.argtypes = [ctypes.c_void_p]
        library.parakeet_capi_free.restype = None
        context = library.parakeet_capi_load(os.fsencode(a.model))
        if not context:
            raise RuntimeError(library.parakeet_capi_load_error().decode())
        def recognize(chunk):
            result = library.parakeet_capi_transcribe_pcm(context, chunk.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(chunk), 16000, 0)
            if not result:
                raise RuntimeError(library.parakeet_capi_last_error(context).decode())
            try:
                return ctypes.string_at(result).decode('utf-8')
            finally:
                library.parakeet_capi_free_string(result)
        versions = dict(parakeet_cpp_commit='2eac2e77d9c7ef8899f7a86a46e693ac5ac1a5cd')
    preparation = time.perf_counter() - begin
    samples = []
    expected = None
    warmup_seconds = None
    try:
        for run in range(a.runs + 1):
            start = time.perf_counter()
            texts = [recognize(chunk) for chunk in chunks]
            elapsed = time.perf_counter() - start
            if expected is not None and texts != expected:
                raise ValueError('transcript changed between independent complete passes')
            expected = texts
            if run == 0:
                warmup_seconds = elapsed
                continue
            row = dict(run=run, audioSeconds=len(pcm) / rate, seconds=elapsed,
                       rtfx=len(pcm) / rate / elapsed, text=' '.join(texts), chunkTexts=texts,
                       processPeakRSSBytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            if a.backend == 'mlx':
                row['mlxMemory'] = dict(activeBytes=mx.get_active_memory(), cachedBytes=mx.get_cache_memory(), peakActiveBytes=mx.get_peak_memory())
            samples.append(row)
            print(f'{a.backend} pass{run}: {elapsed:.3f}s {row["rtfx"]:.2f}×', flush=True)
    finally:
        if a.backend == 'gguf':
            library.parakeet_capi_free(context)
    settings = dict(backend=a.backend, mlxBits=a.mlx_bits, mlxDtype=a.mlx_dtype,
                    transcriptionStyle='clean' if a.clean_mode else 'verbatim',
                    onnxQuantization=a.onnx_quantization,
                    threads=a.threads if a.threads else 'runtime_default', cppCPU=a.cpp_cpu)
    report = dict(date=datetime.now(timezone.utc).isoformat(), versions=versions, configuration=settings,
                  preparationSeconds=preparation, warmupSeconds=warmup_seconds, chunkCount=len(chunks),
                  audioSha256=hashlib.sha256(a.audio.read_bytes()).hexdigest(),
                  chunkPlanSha256=hashlib.sha256(a.chunks.read_bytes()).hexdigest() if a.chunks else None,
                  timingScope='Preloaded PCM through complete serial chunk recognition: published frontend, encoder, greedy TDT decoder and text/timing assembly. Loading, file I/O, chunk planning, warmup and JSON writing excluded.',
                  memoryMeasurement='macOS ru_maxrss: cumulative peak process RSS including loading/warmup, excluding unattributed accelerator allocations. MLX counters overlap RSS and must not be summed.',
                  samples=samples)
    a.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
