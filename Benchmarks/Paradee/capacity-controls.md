# Paradee-8M: capacity and planning controls

The optimized **96-token/192-frame package** reaches **113.0× real time** on
the complete JFK reference transcript, including Misaki and waveform synthesis.
It generates 809.625 seconds of audio in 7.167 seconds, versus 9.720 seconds for
the fresh v1.0 baseline at the same capacities and output duration. The larger
512-token/2,048-frame package reaches **107.9×**, generating 733.1 seconds in
6.796 seconds. These are retained research controls, not the published text-planning policy.

These measurements used the earlier capacity-based Kokoro paragraph planner.
The published profiles use Paradee's upstream sentence-first policy and the full
510-phoneme context, measured in [the current report](v1.1.md). The 96/192
profiles trade context for speed and are not offered in the app catalog.

October 20, 2026, M3 MacBook Air, 16 GB, macOS 27.0.1 (26A434), Swift 6.4,
Xcode 27.1 (27A9275), Release builds. The
[historical v1.0 report](README.md) remains separate.

## Ordinary text-to-audio

Both versions receive the same original text, the built-in `af_heart` voice,
speed 1, seed 42 and one synthesis lane. Each configuration prepares its model,
runs one same-text warmup, then measures three complete passes. The clock includes
Misaki phonemization, planning, neural calls, CPU recurrence and native signal
processing. Initial preparation, warmup and WAV writing are excluded. The API
uses complete delivery with overlapped execution.

The short input is “Sunlight pours through the trees. A gentle breeze moves
across the clearing. Welcome to Glade.” The long input is the complete reference
transcript of JFK's “We choose to go to the Moon” speech, SHA-256
`e7d657e9ae6e02f19ac22b077ec3af205139aa4f81ae44afec173bf21ee4062b`.

| Version/profile | Input | Generated audio | Median elapsed | RTFx |
| --- | --- | ---: | ---: | ---: |
| v1.0, 96 tokens / 192 frames | Sunlight | 6.550 s | 72.22 ms | 90.7× |
| v1.1, 96 tokens / 192 frames | Sunlight | 6.550 s | 57.71 ms | 113.5× |
| v1.1, 512 tokens / 2,048 frames | Sunlight | 6.125 s | 79.85 ms | 76.7× |
| v1.0, 96 tokens / 192 frames | Full JFK | 809.625 s | 9.720 s | 83.3× |
| v1.1, 96 tokens / 192 frames | Full JFK | 809.625 s | 7.167 s | 113.0× |
| v1.1, 512 tokens / 2,048 frames | Full JFK | 733.100 s | 6.796 s | 107.9× |

RTFx divides each output's actual audio duration by its elapsed synthesis time.
The matched-capacity 96/192 comparison also matches generated duration. The
512/2,048 profile produces a shorter output: 12 min 13.1 s versus 13 min 29.625 s.
It uses larger chunks with more phoneme context. These practical profiles do not
establish a perceptual quality ranking or isolate the cost of the neural head
from the native signal-processing implementation.

The v1.0 reports retain the selected elapsed-time median from three passes.
The v1.1 reports also retain all elapsed samples, in execution order:

| v1.1 profile | Input | Pass 1 | Pass 2 | Pass 3 | Generated audio per pass |
| --- | --- | ---: | ---: | ---: | ---: |
| 96/192 | Sunlight | 58.19 ms | 57.61 ms | 57.71 ms | 6.550 s |
| 96/192 | Full JFK | 7.189 s | 7.167 s | 7.154 s | 809.625 s |
| 512/2,048 | Sunlight | 79.92 ms | 76.69 ms | 79.85 ms | 6.125 s |
| 512/2,048 | Full JFK | 6.796 s | 6.836 s | 6.752 s | 733.100 s |

The selected 96/192 passes deliver the first complete audio chunk after 57.71 ms
for Sunlight and 113.68 ms for JFK; 512/2,048 takes 79.85 ms and 199.56 ms.
These complete-delivery measurements do not measure incremental waveform
streaming.

Preparation is separate. Observed preparation for 96/192 was 2.924 s in the
Sunlight process and 0.214 s in the later JFK process; 512/2,048 took 3.216 s
and 0.927 s. Public model caches were not cleared, so these are not cold
specialization measurements.

| Package | Total size, including frontend | American English frontend |
| --- | ---: | ---: |
| v1.1, 96/192 | 22,095,594 bytes (22.1 MB) | 11.0 MB |
| v1.1, 512/2,048 | 22,202,159 bytes (22.2 MB) | 11.0 MB |

Sizes use decimal MB and exclude authoring fixtures, generated audio and compiled
caches. The packaged graphs have compiler source-location/debug metadata removed;
ordinary-text measurements above use those exact packages.

The host implementation uses exact mixed-radix transforms for the author's
600- and 150-point FFTs. The 600-point transform decomposes into five 120-point transforms;
the 150-point transform decomposes into five 30-point transforms. Each 30-point
subtransform uses the even bins of a zero-padded 60-point DFT.
Scoped buffer access and unrolled noise contributions reduce inner-loop
overhead while preserving the original four-term accumulation order.
These changes retain the source equations and are checked by the model-free
source fixtures.

## Candidate architecture and execution

The checkpoint has 7,884,450 learned parameters: 4,231,828 text-side and
3,652,622 decoder-side, including the 990,018-parameter source-filter head.
Counts precede weight-normalization materialization and exclude fixed tables
and Misaki. The model is American English, with one learned Heart voice.

Both packages use four W8A16 Core AI assets, FP16 CPU weight storage and
native recurrence/signal processing. Fresh bounded captures of the exact
packages measured five calls to each stage:

| Package | Stage | Calls | ANE predictions | GPU intervals |
| --- | --- | ---: | ---: | ---: |
| 96/192 | Text | 5 | 5 | 0 |
| 96/192 | Prosody | 5 | 5 | 0 |
| 96/192 | Acoustic | 5 | 5 | 0 |
| 96/192 | Head | 5 | 5 | 0 |
| 512/2,048 | Text | 5 | 5 | 0 |
| 512/2,048 | Prosody | 5 | 0 | 23 |
| 512/2,048 | Acoustic | 5 | 0 | 25 |
| 512/2,048 | Head | 5 | 5 | 0 |

The compact profile executes all four neural stages on ANE. The larger
prosody/acoustic assets failed ANE specialization on this M3, so that profile
explicitly requests GPU for those stages. Hardware intervals show execution
placement rather than ALU utilization. Placement on other devices requires
measurement.

A separate fresh capture of the v1.0 96/192 baseline confirmed five ANE
predictions each for text, prosody and acoustic, with no GPU intervals in those
stages. Its five vocoder calls produced 62 GPU intervals and no ANE predictions.
The matched 96/192 profiles use identical capacities with different accelerator
splits. The larger v1.1 profile also changes graph capacities.

V1.1 replaces the upsampling waveform generator and phase filter with a
frame-rate source-filter head. Native reconstruction preserves the original
64-harmonic source, four pitch-modulated noise terms, plain noise and short-window
burst path. It uses centered reflect-padded 600-point/150-sample and
150-point/75-sample STFTs, FP64 cumulative fundamental phase and the author's
FP32 interpolation. All 26,654 fixed window/warp values are retained exactly.
The padded FP32 graph wrappers match the author's stage outputs at less than
`7.3e-7` relative RMS on the exported source fixture. Model-free source controls
separately check the native signal reconstruction, including unvoiced frames,
high pitch and a large initial phase.

## Full-text coherence

Whole JFK waveforms generated by the exact optimized packages were transcribed
by `coder543/cohere-transcribe-glade` revision
`76b8b23e8607f35f0265a23d481b338fb0e26aea`. Whisper English normalization
reconciles spoken and written numbers.

| Package | Word errors / normalized reference words | WER |
| --- | ---: | ---: |
| v1.1, 96/192 | 14 / 2,220 | 0.63% |
| v1.1, 512/2,048 | 13 / 2,220 | 0.59% |

Both outputs coherently cover the complete source. The compact result contains
seven substitutions, three deletions and four insertions; the larger result has
eight substitutions, three deletions and two insertions. This sanity check
includes Cohere's recognition errors and does not establish a perceptual quality
ranking between profiles, v1.0 or the Kokoro teacher.

Recognition uses newly generated packaged outputs, with separate invocation
and binary hashes retained. The synthesis executable SHA-256 is
`5a5e2d85de6feeca8c7e5efc92610f97e48f093eec6224eb7e842048159f19e8`;
the Cohere harness SHA-256 is
`fb67561cadb4860653682db842b3070653224611432fdb6c4e0f618687e4803e`.
Both round-trip reference hashes match the benchmark's source text.

## Separate upstream ONNX control

The released int8 ONNX model, ONNX Runtime 1.31.0, one CPU thread, generates
4.525 seconds of audio in a 99.94 ms three-pass median (**45.3×**). The input is
precomputed IPA for “Hello, this is a test of speech synthesis on the Apple
Neural Engine.” Its timing excludes phonemization and preparation. This is a
separate phonemes-to-audio control and does not use either text input in the
comparison above.

## Reproduction and provenance

Use the [export/runtime instructions](../../Models/Paradee/README.md) for schema 2.
The candidate export requests:

```sh
python Models/Paradee/export.py --checkpoint /path/to/upstream \
  --source /path/to/author-repo --output /path/to/new-bundle \
  --misaki /path/to/frontend --tokens 512 --frames 2048 \
  --precision w8a16 --cpu-fp16-storage \
  --text-device ane --prosody-device gpu --acoustic-device gpu --head-device ane
```

The ordinary-text benchmark uses the public CLI:

```sh
glade benchmark tts --model /path/to/bundle --text-file /path/to/input.txt \
  --batches 1 --policies overlapped --modes complete --runs 3 --output result.json
```

Checkpoint: `sahilmahendrakar/Paradee-8M-v1.1` revision
`330617ad1f097b4f6b02c103e54b39006c090b45`.
Author source: `606e16e12f53bc6dfb814fe89fef338726687161`.
Raw reports, source/checkpoint inventories, exact executables, metadata snapshots,
trace and generated WAVs are retained in private scratch storage. The v1.0 control uses its
archived Release executable and bundle; the v1.1 candidate uses the updated
Release runtime. Weights, full-model authoring fixtures and generated audio remain outside Git.
Model weights, generated audio and compiled caches are not stored in Git.
