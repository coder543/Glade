# Cohere Transcribe 2.0

The full and Nano checkpoints share the same runtime. Nano uses W8A16 encoder
and decoder weights. The full model keeps its encoder in FP16 and uses W8A16 for
the decoder. Both bundles contain FP16 timestamp and word-boundary heads and the
two upstream BPE tokenizers.

Encoder self-attention stores scores as `[1, keys, 1, queries]` and applies
softmax along the key axis. The decoder uses upstream greedy selection. For a
single chunk it processes all six language and style prompt tokens in one
causally masked call. That call produces the first token and the six occupied
key/value cache positions for each layer. Subsequent calls decode one token at
a time.

For a recording, Glade batches independent chunks in input order. The default
export has 1-, 4- and 16-lane decoder functions. Macs with at least 16 GiB of
physical memory use up to 16 lanes. Smaller Macs and mobile devices use up to
four. Glade limits the number of chunks it encodes ahead to bound memory use
for the native timestamp scores. The scalar decoder starts with 64 cache
positions, grows to 128 and can reach 512. Batched decoding uses 128 and 512.

### M5 Max qualification

These are medians of three warm Glade runs on a 64 GB M5 Max in High Power
mode. The timer includes PCM feature extraction, encoding, greedy decoding and
native word timings. Preparation, audio file I/O and chunk planning precede
the timer. Both clips come from the [JFK Rice speech benchmark](https://github.com/coder543/stt-bench-matrix/tree/454f8edb6bf69b9c6630bafadda1da0c0a919614/samples).

| Model | 20-second clip RTFx | 18-minute speech RTFx | 18-minute decoder time | Full-speech WER |
| --- | ---: | ---: | ---: | ---: |
| Nano | 160.6× | 383.8× | 1.32 s | 2.12% |
| Full | 70.0× | 136.4× | 2.40 s | 1.98% |

The preceding four-lane bundles measured 106.4× and 45.7× on the full speech,
including 2.14 s and 3.60 s of decoding respectively. The revised bundles
returned identical token IDs and native word timings on both clips and on 18
upstream fixture cases per model across 14 languages. WER uses
`whisper-normalizer` 0.1.15 and `jiwer` 4.0.0. After clearing the
benchmark's public Core AI cache, model preparation took 54.8 s for Nano and
137.3 s for Full, including 27.0 s and 54.0 s for the decoder-step asset.

Use the pinned upstream revisions in [export.py](export.py). Set up a Python
virtual environment with Core AI authoring, coreai-torch, coreai-opt, PyTorch,
SoundFile, and the Cohere ASR v2 Transformers implementation
([conversion revision](https://github.com/huggingface/transformers/commit/bce29c3285aadcfdd97f54a25133487f36c08312)).
Download the complete checkpoint, including its processor and alignment
tokenizer. Use a 16 kHz mono WAV from its published tests for the encoder
comparison.

```sh
python Models/CohereV2/export.py --model nano --checkpoint "$checkpoint" \
  --output "$export_dir" --audio "$fixture"
```

Use `--model full` with the larger checkpoint. Add the Apache 2.0 license and a
notice identifying the checkpoint revision and conversion before packaging.
[The distribution packager](../Distribution/package.py) strips source-location
metadata and verifies the portable Core AI assets without changing signatures
or operation statistics.

```sh
python Models/Distribution/package.py --source "$export_dir" --output "$bundle"
swift run -c release cohere-coreai-bench --model "$bundle" --audio "$fixture" \
  --language en --style verbatim --output "$report"
```
