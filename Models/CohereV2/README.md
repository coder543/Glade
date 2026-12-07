# Cohere Transcribe 2.0

The full and Nano checkpoints share the same runtime. Nano uses W8A16 encoder
and decoder weights, fuses its 24 Conformer layers into one `encoder_0.aimodel`
with intermediate taps for Layer-8 alignment hidden states and Layer-19
word-boundary inputs, and keeps the 14,965-class CTC timestamp projection on the
host (`word-timestamp.f16`) so only the ~80 unique classes decoded per chunk are
evaluated via Accelerate `sgemm`. The full model keeps its encoder in FP16 and
uses W8A16 for the decoder. Both bundles contain an ANE-placed pure-FP16
`word_boundary.aimodel` head and the two upstream BPE tokenizers.

Encoder and decoder attention use batched 4D matmuls (`N=1` in the decoder, no
GQA KV duplication) with channel-axis `softmax(1)` so all 13 Nano entry points
compile 100% to ANE while minimizing compilation time. The decoder uses upstream
greedy selection. For a single chunk it processes all six language and style
prompt tokens in one causally masked call (`prefill_1`), producing the first
token and six occupied key/value cache positions per layer. Subsequent calls
decode one token at a time.

For a recording, Glade runs continuous slot-refill batching across independent
chunks using per-lane RoPE, self-attention mask, and cache-write controls. As
lanes finish, pending chunks immediately refill open slots, then compact through
16 → 4 → 1 lanes during tail drain and shrink the self-attention cache back from
512 to 128 positions once long chunks finish. The default export has 1-, 4-, and
16-lane decoder functions with 128- and 512-position caches (seven `decoder_step`
entry points). Because host-projected timestamps cut 16-lane Nano peak memory to
1.36 GB, Nano defaults to 16 lanes on both macOS and mobile devices; the full
model still uses up to 16 lanes on Macs with at least 16 GiB of memory and up to
four on smaller Macs and mobile devices. Preparation overlaps up to two assets
concurrently so CPU frontend compilation overlaps with ANE backend compilation.

### M5 Max qualification

These are medians of three warm Glade runs on a 64 GB M5 Max in High Power
mode. The timer includes PCM feature extraction, encoding, greedy decoding and
native word timings. Preparation, audio file I/O and chunk planning precede
the timer. Both clips come from the [JFK Rice speech benchmark](https://github.com/coder543/stt-bench-matrix/tree/454f8edb6bf69b9c6630bafadda1da0c0a919614/samples).

| Model | 20-second clip RTFx | 18-minute single-lane RTFx | 18-minute 16-lane RTFx | 18-minute 16-lane decoder time | Full-speech WER |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nano | 201.0× | 227.1× | 448.8× | 1.18 s | 2.12% |
| Full | 70.0× | — | 136.4× | 2.40 s | 1.98% |

On the 18-minute speech, Nano reaches **27,379 WPM** single-lane (`4.82 s`,
749 MB peak) and **54,115 WPM** at 16 lanes (`2.44 s`, 1,358 MB peak, or
`2.36 s` / `464.8×` without word timings), using the 2,201 whitespace-separated
reference words. The 20-second clip runs in `99.5 ms` (735 MB peak). Single-lane
and 16-lane runs returned identical token IDs and native word timings, matching
the prior published Nano bundle's token IDs across all 36 JFK chunks and all 18
upstream fixture cases across 14 languages (verbatim, clean, and `auto`). WER
uses `whisper-normalizer` 0.1.15 and `jiwer` 4.0.0. After clearing the
benchmark's public Core AI cache, model preparation took **34.8 s** for Nano
(0.04 s cached reload), down from 54.8 s previously, with all 13/13 entry points
verified on ANE. Full preparation took 137.3 s previously.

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
