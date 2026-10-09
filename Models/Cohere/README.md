# Cohere Transcribe

Specialized public Core AI implementation of `CohereLabs/cohere-transcribe-03-2026`,
revision `76b8b23e8607f35f0265a23d481b338fb0e26aea` (Apache-2.0).

The encoder is 48 full-attention Conformer layers, width 1280, eight heads.
The decoder has eight width-1024 Transformer layers with cross-attention,
learned token embeddings and the checkpoint's fixed positional table.

The encoder uses channels-first convolution projections and the complete finite
Fourier relative-position basis. Shared Parakeet math is limited to genuinely
identical dimension-independent operations; Cohere owns its graphs, frontend
dither, prompts, decoder caches, tokenization and model metadata. No attention
context is dropped. Encoder weights are W8A16 except sensitive convolution
output and relative-position projections. The fused decoder uses W8A16, and
retains all self-attention states in time-contiguous caches. Cache buckets grow
from 64 to 1,024 positions, copying states exactly. Static functions share
weights. Every input sample is retained in bounded chunks of at most 35 seconds.

Both encoder and decoder prefer ANE by default, with two encoder requests in
flight and eight independent chunks in a decoder batch. Language prompts and
token histories remain independent in every lane. CPU FP32 and Core AI GPU
decoder placements are explicit benchmark alternatives; GPU was slower here.
Host code performs deterministic feature extraction, embedding lookup, cache
growth and final token selection. No private Apple API is used.

`reference.py` uses the independent native Transformers implementation (5.16.0)
with SDPA. Eager attention in this version produces NaNs for fully masked padded
rows. The deterministic Torch CPU dither convention is reproduced in Swift;
this matters for interpreting encoder and quantization differences.

```sh
python Models/Cohere/reference.py --checkpoint CHECKPOINT --audio AUDIO --output REFERENCE
python Models/Cohere/export.py --checkpoint CHECKPOINT --audio AUDIO \
  --output BUNDLE --frames 448 --layers-per-stage 12 --precision w8a16
python Models/Cohere/validate_decoder.py --checkpoint CHECKPOINT \
  --reference REFERENCE --output DECODER_CHECK.json
python Models/Cohere/export_decoder.py --checkpoint CHECKPOINT --output BUNDLE \
  --precision w8a16 --batches 1 8 --caches 64 128 256 512 1024
swift build -c release --jobs 2 --product cohere-coreai-bench
.build/release/cohere-coreai-bench --model BUNDLE --audio AUDIO --output RESULTS.json \
  --decoder ane --profile
swift build --package-path GladeCLI -c release --jobs 2 --product glade
GladeCLI/.build/release/glade asr AUDIO --model BUNDLE --language en
```

Explicit benchmarks only. Keep weights, audio and compiled artifacts outside Git.
Warm inference excludes loading, compilation, audio file decoding and chunk
planning; compilation is separately reported. Public task ledgers include the
ANE no-footprint allocation in simultaneous memory totals. Device placement and
WER must be measured before making claims about utilization or correctness.

The library accepts `CohereModelBundle(directory:).makeTranscriber(language:)`,
which works with `STTRecordingTranscriber` for bounded-memory file transcription.
The caller can receive preparation progress, and callbacks remain ordered.
Supported hints: en, fr, de, es, it, pt, nl, pl, el, ar, ja, zh, vi and ko. English
JFK is the initial validation corpus, not a multilingual quality evaluation.
Word timestamps and automatic language identification are not implemented.

`decoder.f32` and `decoder.json` are optional CPU benchmark sidecars. The ANE
runtime needs only `embeddings.f32/json` on the host, alongside vocabulary,
prompts, filter/window data, metadata and the Core AI assets. Do not distribute
the CPU sidecars or reference tensors as part of the ANE bundle.
