# Full JFK transcript generation

October 8, 2026. Same M3 MacBook Air, 16 GB, macOS 27.0.1 and Release builds as
the [single-utterance comparison](README.md). The source is the complete
[“We choose to go to the Moon” reference transcript](https://github.com/coder543/stt-bench-matrix/blob/454f8edb6bf69b9c6630bafadda1da0c0a919614/samples/jfk_rice_16k.txt),
2,201 written words. Generated duration is measured from the synthesized PCM;
it is not the original recording's 18-minute duration.

The [native-context requalification](NativeContext.md) now measures Core AI and
MLX with all 41 upstream chunks intact. It restores the up-to-510-phoneme context;
the compact shared-plan results below remain a distinct throughput control.

## Shared chunk plan

Original Kokoro/Misaki phonemization takes 0.83 seconds. The complete IPA is split
into 240 chunks, at most 64 Unicode scalars each, preferring pause punctuation
and otherwise whitespace. Words are never cut. Canonical phoneme coverage is
checked against the complete original pipeline output. One unsupported opening
bracket in the `[laughter]` annotation is filtered, matching `KModel.forward`;
the spoken content remains. All three implementations receive identical cleaned
IPA, `af_heart`, and speed 1.

Each row is **one complete warm pass**, not a median or a short-clip extrapolation.
Model preparation, G2P and WAV writing are outside synthesis timing. No gaps or
crossfades are added between chunks. Audio is written incrementally instead of
holding the entire waveform in memory.

| Runtime | Generated audio | Synthesis | RTFx | Sampled peak |
| --- | ---: | ---: | ---: | ---: |
| Core AI, sequential, 96 / 192 capacity | 13 min 39 s | **33.34 s** | **24.6×** | **458 MiB** |
| Core AI, four-lane generator | 13 min 39 s | 34.04 s | 24.1× | 794 MiB |
| FluidAudio Kokoro v3, unchanged public API | 13 min 39 s | 97.02 s | 8.4× | 1.92 GiB |
| MLX-Audio FP16, per-segment cache clearing | 13 min 39 s | 68.97 s | 11.9× | 2.13 GiB |

The sequential Core AI profile takes about 2.9× less synthesis time than this
FluidAudio v3 control and 2.1× less than MLX. FluidAudio used its fast vocoder for
all 240 chunks. Its SDK revision is `0c0f113e8db4b862b19a99ce9fd7c9da73324f5f`;
MLX-Audio is 0.5.8, MLX 0.32.3. Both controls use the unchanged model implementation.

Synthesis plus WAV writing took 33.39, 34.11, 97.08 and 69.10 seconds respectively.
The memory column is the peak simultaneous client physical footprint plus neural
no-footprint ledger, sampled every 20 ms, including preparation and warmup.
External compiler-process memory is excluded. GPU allocations are included in
client accounting; process RSS alone substantially understates the MLX total.

## Batching result

The four-lane experiment batches the **waveform generator**, the dominant
arithmetic stage. Text, CPU recurrence, prosody and acoustic stages remain
single-lane. Each lane retains its own full-chunk normalization, style, harmonic
source and masks. A partial final batch can duplicate a valid lane without
emitting its extra output.

All 240 chunks have identical token durations and sample counts between the
sequential and batch-four runs. The entire waveforms are **bit-for-bit identical**.
The batched FP32 authoring graph agrees with the original spectral output at
`4.9e-7` relative RMS. However, batching did not improve this Mac's throughput
and increased sampled memory by about 336 MiB. Sequential remains the default.
This does not establish that batching the remaining frontend stages is useless;
that experiment was not run.

Typical chunks use about 136.5 of the compact profile's 192 frame positions.
Padding is a plausible contributor to the lower RTFx than the almost-full
single-sentence test; the graph still evaluates its full capacity. This comparison
does not measure long-utterance capacity for the current bounded Core AI bundle.

## Longer reference-sized control

The original KPipeline emits 41 chunks, up to 509 IPA scalars. Passing those
same phonemes through FluidAudio v3 produced **12 min 13 s** of speech in
**467.89 s**, or **1.6× RTFx**, peaking at **7.97 GiB** in the same client accounting.
Only one of 41 chunks used the fast vocoder. FluidAudio's
[documented fast generator limit](https://github.com/FluidInference/FluidAudio/blob/0c0f113e8db4b862b19a99ce9fd7c9da73324f5f/Documentation/TTS/KokoroAne.md)
is 200 acoustic frames; longer requests use the original vocoder/tail path.

This is an externally supplied reference chunk plan, not FluidAudio's own text
frontend/chunker. Both plans cover the same spoken phonemes. Splitting changes
boundary-token durations, voice-style selection and prosodic context, so it also
changes speaking duration. The shared-plan table is the direct runtime control.

## Cohere coherence check

Every completed waveform was transcribed in English with the published
`coder543/cohere-transcribe-glade` bundle at
`fe70d0d31095b1c02bd6c41a151be854948caa8d`. The recognizer processes the entire
audio with its normal up-to-35-second chunking and batch-eight decoder. This
check asks whether the complete output is coherent and covers the input text.

| Generated output | Normalized word errors | WER |
| --- | ---: | ---: |
| Core AI sequential / identical batched waveform | 17 / 2,220 | **0.77%** |
| FluidAudio, shared short chunks | 16 / 2,220 | **0.72%** |
| MLX-Audio, shared short chunks | 17 / 2,220 | **0.77%** |
| FluidAudio, reference-sized chunks | 10 / 2,220 | **0.45%** |

All pass: errors are isolated words or orthographic differences, with no large
missing or repeated passages. Whisper English normalization reconciles written
numbers and spoken forms; the simpler stt-bench-matrix normalization is also
recorded. These small differences are not a precise ranking of synthesis quality.

## Invalid initial runs and memory fix

The first Core AI pass stopped on the unsupported bracket; its partial timing is
excluded. The complete rerun uses the explicit upstream vocabulary filtering.

The first low-level MLX loop omitted per-segment GPU buffer-cache clearing and was
interrupted amid severe system memory pressure. It lacks a final accounting
report and is excluded. MLX's default cache allowance on this machine was
15.2 GiB. The upstream [`Model.generate`](https://github.com/Blaizzy/mlx-audio/blob/main/mlx_audio/tts/models/kokoro/kokoro.py)
loop clears the cache after each segment;
the corrected control does the same, including clearing time in synthesis.
It also requests a 1 GiB free-cache allowance and a 4 GiB memory guideline.
MLX's memory guideline is **not a hard process-memory cap**. The corrected complete
run peaked at 2.13 GiB in public task accounting and returned to zero cached GPU
buffer bytes after each chunk. Active model memory after each chunk was about
156 MiB. Separate progress records preserve accounting even if a future run stops.

## Reproduction

`long_form.py prepare` generates the IPA plan; `long_form.py convert` sanitizes
the original upstream checkpoint once into MLX FP16. `long_form.py mlx` runs the
bounded-memory control. Compile the public Mach helper for consistent accounting:

```sh
clang -Wall -Wextra -dynamiclib Benchmarks/Kokoro/task_memory.c -o /tmp/task_memory.dylib
python Benchmarks/Kokoro/long_form.py prepare --text /path/to/jfk_rice_16k.txt \
  --source-revision 454f8edb6bf69b9c6630bafadda1da0c0a919614 \
  --vocabulary /path/to/compact/metadata.json --output /path/to/plan.json
.build/release/kokoro-coreai-bench --model /path/to/compact \
  --chunks /path/to/plan.json --output /path/to/coreai-long.json
```

`FluidKokoroReference` accepts `--chunks PLAN` and `--chunk-set chunks|native_chunks`.
It prepares through the public model store and bypasses G2P to match the common
input. `Models/Kokoro/export.py --only-stage vocoder --vocoder-batch 4` exports the
batched generator; the other three assets are unchanged copies of the compact
bundle. `score_roundtrip.py` scores `cohere-coreai-bench --runs 1` reports against
the complete source transcript. Actual weights and generated WAVs remain outside
Git in private scratch storage. No models or code were published by this experiment.

[Machine-readable summary](long-form-results-2026-10-08.json) records exact
timings, memory, provenance, WER counts and numerical comparisons.
