# Cohere Transcribe 2.0

The full and Nano checkpoints share the same runtime. Both use W8A16 encoder
and decoder weights, pure-FP16 ANE `word_boundary.aimodel` heads, memory-mapped
FP16 host timestamp projection weights (`word-timestamp.f16`) evaluated over
only the ~80 unique alignment classes decoded per chunk via Accelerate `sgemm`,
and the two upstream BPE tokenizers. Nano fuses all 24 Conformer layers into
one `encoder_0.aimodel` with intermediate taps for Layer-8 alignment hidden
states and Layer-19 word-boundary inputs. The full model partitions its 48
Conformer layers into three 16-layer stages (`encoder_0..2`, tapping Layer 8 in
stage 0 and Layer 24 in stage 1) and applies exact power-of-two SwiGLU
rescaling (`1/64` on `up(y)` in FP16, `×64` on `down_proj.weight`) so Layer 45's
14,702 SwiGLU intermediate does not overflow ANE's unscaled W8A16 FP16
accumulator.

Encoder and decoder attention use batched 4D matmuls (`N=1` in the decoder, no
GQA KV duplication) with channel-axis `softmax(1)` so all 13 Nano entry points
and all 15 Full entry points compile 100% to ANE while minimizing compilation
time. The decoder uses upstream greedy selection. For a single chunk it
processes all six language and style prompt tokens in one causally masked call
(`prefill_1`), producing the first token and six occupied key/value cache
positions per layer. Subsequent calls decode one token at a time.

For a recording, Glade runs continuous slot-refill batching across independent
chunks using per-lane RoPE, self-attention mask, and cache-write controls. As
lanes finish, pending chunks immediately refill open slots, then compact through
16 → 4 → 1 lanes during tail drain and shrink the self-attention cache back from
512 to 128 positions once long chunks finish. The default export has 1-, 4-, and
16-lane decoder functions with 128- and 512-position caches (seven `decoder_step`
entry points). Because host-projected timestamps cut 16-lane Nano peak memory to
1.36 GB, Nano defaults to 16 lanes on both macOS and mobile devices; the full
model uses up to 16 lanes on Macs with at least 16 GiB of memory and up to four
on smaller Macs and mobile devices. Preparation overlaps up to two assets
concurrently so CPU frontend compilation overlaps with ANE backend compilation.

### Hardware qualification

These are medians of three warm Glade runs on the
[JFK Rice speech benchmark](https://github.com/coder543/stt-bench-matrix/tree/454f8edb6bf69b9c6630bafadda1da0c0a919614/samples)
(18-minute full speech and 20-second opening clip). Mac runs use a 64 GB M5 Max
in High Power mode (macOS 27.2.1); iPhone runs use `GladeBenchmark` via
`STTRecordingTranscriber` (which also includes bounded WAV reading and
chunking). WPM uses the 2,201 whitespace-separated reference words; WER uses
`whisper-normalizer` 0.1.15 and `jiwer` 4.0.0.

| Model | Device | 20 s clip | 18 m single lane | 18 m default batch | Peak memory (default) | Cold prep *(cached)* | WER |
|---|---|---:|---:|---:|---:|---:|---:|
| **Nano** | MacBook Pro · M5 Max (64 GB) | 99.5 ms (201.0×) | 227.1× (27,379 WPM) | 448.8× (54,115 WPM, `B=16`) | 1,358 MB | 34.8 s *(0.04 s)* | 2.12% |
| **Nano** | iPhone Duo (12 GB, iOS 27.3) | 112.8 ms (177.4×) | 195.3× (23,547 WPM) | 493.7× (59,523 WPM, `B=16`) | 1,413 MB | 64.4 s *(0.10 s)* | 2.12% |
| **Nano** | iPhone 15 Pro Max (8 GB, iOS 27.2) | 186.9 ms (107.0×) | 115.5× (13,922 WPM) | 234.4× (28,261 WPM, `B=16`) | 1,137 MB | 47.8 s *(0.48 s)* | 2.12% |
| **Full** | MacBook Pro · M5 Max (64 GB) | 255.3 ms (78.3×) | 96.7× (11,658 WPM) | 144.3× (17,401 WPM, `B=16`) | 3,567 MB | 87.1 s *(0.05 s)* | 1.98% |
| **Full** | iPhone Duo (12 GB, iOS 27.3) | 234.2 ms (85.4×) | 84.4× (10,172 WPM) | 145.0× (17,481 WPM, `B=4`) | 3,309 MB | 160.9 s *(0.14 s)* | 1.98% |
| **Full** | iPhone 15 Pro Max (8 GB, iOS 27.2) | 500.4 ms (40.0×) | 49.1× (5,914 WPM) | 65.4× (7,889 WPM, `B=4`) | 3,070 MB | 165.1 s *(0.17 s)* | 1.98% |

Without word timings on M5 Max, 16-lane runs reach `2.36 s` (`464.8×`) for Nano
and `7.50 s` (`146.0×`) for Full. All three devices and all batch widths
returned bit-identical token IDs per model, and both models matched 18/18
upstream multilingual fixtures across 14 languages (verbatim, clean, and
`auto`) plus standalone forced alignment. Full phone runs followed cold
specialization under thermal state fair/serious; 16-lane Full runs also
completed within iOS memory limits at `135.3×` (`3,616 MB`) on iPhone Duo and
`70.3×` (`3,359 MB`) on iPhone 15 Pro Max.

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
