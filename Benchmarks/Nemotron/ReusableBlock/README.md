# Nemotron English encoder specialization

Measured on an M5 Max MacBook Pro with 64 GB unified memory and macOS 27.2.1
(26B8132). Each design ran the 24-layer streaming encoder through Core AI with
Neural Engine preference. Both audio cadences were available at first use.

| Encoder design | First specialization | 160 ms encoder update | 1.12 s encoder update |
| --- | ---: | ---: | ---: |
| Published W8A16, two shapes | 40.55 s | 7.17 ms (22.3×) | 7.22 ms (155.1×) |
| W8A16, one masked shape | 20.48 s | 7.84 ms (20.4×) | 7.80 ms (143.5×) |
| One block reused with external FP16 weights, two shapes | 1.73 s | 98.85 ms (1.62×) | 98.33 ms (11.4×) |

The published encoder has one entrypoint per cadence. Each entrypoint contains
all 24 blocks. The masked variant has a single 14-position entrypoint. A
two-position update pads the input, masks the 12 inactive keys, and advances
each layer's K/V and causal convolution histories by two positions. The caller
consumes the two valid outputs. Quality updates advance all 14 positions.

The reusable graph accepts each layer's dense projections, learned relative
position projections, depthwise taps, normalization parameters and attention
biases as tensor inputs. The host specializes one block per cadence, binds 24
distinct weight banks to it in turn, keeps each layer's streaming caches, and
calls the final projection once per update. The graph asset is 1.5 MB. The
resident FP16 weight tensors have 1.17 GB of logical payload across the two
cadences. Constructing the banks from locally staged files took 0.15 s in the
first trial. All three compiler manifests flagged every entrypoint as fully
placed on ANE with no GPU activity. These measurements do not separate dispatch,
weight layout, or bandwidth costs.

## Measurement

Each specialization time is one public-cache miss, measured up to the return
of AIModel. Underlying OS compiler caches may survive. Function loading took
8–16 ms. Warm timings are medians of three passes after one warmup, using
reused encoder output buffers. The probe starts each stream with contiguous
zeroed state and uses descriptor-layout spare buffers. These two banks then
alternate as outputs. Production initializes both state banks in descriptor
layout, so absolute latencies may differ. The standalone projection in the
reusable variant allocates its output. Masks and input NDArrays were prepared before
timing, including host padding for the single-shape candidate. RTFx is nominal
encoder audio duration divided by encoder time. Frontend and RNN-T decoding
are outside this scope.

The public 20-second JFK Rice excerpt supplied the input for 224 encoder
positions, equivalent to 17.92 seconds of nominal update intervals. The
independent FP32 Transformers oracle managed subsampling, attention and
convolution state. Each cadence ran through history rollover. A separate
correctness pass used six quality updates, fourteen preview updates, then
eight quality updates with the state carried across both transitions.

A common FP32 RNN-T predictor and joint head decoded the three candidates'
projected frames and the upstream reference. All three candidates matched the
reference token IDs for all three schedules. The masked candidate also matched
the published encoder's individual token emission frames throughout. The
reusable FP16 candidate matched the FP32 source's emission frames. This is
one excerpt and does not establish corpus WER or complete app latency.

The pinned NVIDIA checkpoint is
`nvidia/nemotron-speech-streaming-en-0.6b@ebe59e5a817142986528bbbee5dba8db7b38ed50`.
The published control is
`coder543/nemotron-speech-streaming-en-0.6b-glade@c0e3daa690d004d70962bc42cf5e2f4d42ac156d`.
AITracker stores the cold observations and the individual warm passes with
both allocating and reusable encoder output buffers under **Glade Nemotron
encoder specialization study**.

## Reproduction

From the repository root, use an authoring venv with PyTorch 2.9.0,
Transformers 5.16.0, coreai-torch 0.4.2, coreai-opt 0.2.1 and SoundFile.
Stage the source checkpoint and published bundle locally.

```sh
study=Benchmarks/Nemotron/ReusableBlock
python "$study/export.py" "$checkpoint" "$jfk20" "$trial"
python "$study/export_padded.py" "$checkpoint" "$trial/padded.aimodel"
swiftc -parse-as-library -O "$study/Measure.swift" \
  Sources/Glade/{STTModelPlacement,STTModelCache,ModelLoadEvidence,ModelPreparationLog}.swift \
  -o "$trial/Measure"
"$trial/Measure" "$trial" "$published/encoder.aimodel" published "$trial/published.json" --reuse-outputs
"$trial/Measure" "$trial" "$trial/block.aimodel" shared "$trial/shared.json" --reuse-outputs
"$trial/Measure" "$trial" "$trial/padded.aimodel" padded "$trial/padded.json" --reuse-outputs
```

Omit the last option to measure allocating calls. Replace it with a fresh
capture directory to retain projections for the two homogeneous schedules and
the mixed schedule. Pass the three capture directories to `compare.py` after
its checkpoint directory, trial directory and output JSON arguments.
