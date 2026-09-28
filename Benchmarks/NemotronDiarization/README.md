# Nemotron 3 Diarization qualification

The library implements fast32/live and fast128/final streaming policies through
public Core AI, with an FP16 encoder and embedding graph. The independent
oracle loads NVIDIA's checkpoint through Transformers. FluidAudio is measured
through its public API and its implementation is unchanged.

Source identities and the authoring contract are recorded in
[Models/NemotronDiarization](../../Models/NemotronDiarization/README.md).

The separate [human-boundary diagnostic](../Alignment/README.md#nemotron-3-diarization-boundaries)
measures matched turn starts/ends, missed boundaries and Lexeme's duration
filter. It finds slightly wider speech regions, not the late emission bias of
the Nemotron ASR models. This controlled diagnostic is not a meeting DER score.

The black-box reference uses FluidAudio revision
`5c51c5c93afff0d89594a2a93c3103e790ba648c`, with model files from
`FluidInference/nemotron-3-diarization-coreml` at
`25a90f97f254428d4b30374b76af9c74fdee8327`. It selects the monolithic fast32
and fast128 graphs, `.all` compute units, and the same declared-output-type
adapter used by the app. It does not modify the model or its state updater.

## Measured comparison

Final stripped assets: [public model repository](https://huggingface.co/coder543/nemotron-3-diarization-coreai).
Machine-readable evidence: [release-qualification-2026-09-27.json](release-qualification-2026-09-27.json).

M3 MacBook Air, 16 GB, macOS 27 build 26A428. Median of three runs after
warmup, with nominal thermals. Input is delivered as consecutive 2.56-second
PCM blocks without real-time pauses; each runtime maintains its configured
update cadence and cache. Frontend, inference, cache updates and probability
delivery are included. Preparation and file I/O are excluded.

| Policy | JFK Moon speech input | Core AI FP16 | FluidAudio FP16 | Speedup |
| --- | --- | ---: | ---: | ---: |
| fast32 | 20 seconds | 0.101 s | 0.131 s | 1.30× |
| fast32 | 18 min 15 s | 5.445 s | 7.430 s | 1.36× |
| fast128 | 20 seconds | 0.038 s | 0.062 s | 1.65× |
| fast128 | 18 min 15 s | 2.103 s | 3.551 s | 1.69× |

The recording is JFK's **“We choose to go to the Moon”** speech. These are
processing times without real-time pauses, not the configured live update delay.
Native output matches the source's 109,531 valid frames on the full recording;
FluidAudio emits two additional tail frames (20 ms). Its public implementation
is used unchanged. Native repeats are bit-identical, including when PCM delivery
changes between 80 ms, 2.56 s and the full 20-second clip.

### Preparation, placement and memory

The first observed FP16 preparations were **23.99 seconds** (fast32) and
**39.67 seconds** (fast128). FluidAudio's corresponding observations were
29.27 and 12.56 seconds. Cache histories differ; these are not controlled
fresh-install compilation comparisons. Native cached loads were 0.02–0.08 seconds. The stripped release graphs first loaded
in 3.71 / 3.69 seconds with related driver caches already present; full-recording
and short-clip outputs remained bit-identical after packaging.

Bounded hardware traces attach after preparation and warmup. On a 60-second
prefix, all **24 fast32 updates / six fast128 updates** contain the expected two
ANE predictions (embedding + encoder), totaling **48 / 12 predictions**. Neither
trace has a GPU interval for the target process. Core AI's function-event table
was empty; attribution uses the runtime's public stage signposts and hardware
interval containment. This establishes placement, not arithmetic utilization.

The initial FP16 full-file runs show about **442 / 436 MB** of client footprint
plus separately attributed non-footprint neural allocations, including preloaded
PCM. These are endpoint ledger snapshots, **not peak total-system memory**.
The benchmark records both frameworks' memory fields in the JSON evidence.

### iPhone 15 Pro Max

iOS 27 (24A437), Release, three warm runs with nominal thermal state. Phone
processing includes bounded file reading/conversion. The 20-second / full speech
medians are **0.104 / 5.532 s** for fast32 and **0.041 / 2.129 s** for fast128.
The full rates are **198.0× / 514.4×**. Initial observed preparation took
24.45 / 26.20 s; cached loads were about 0.04–0.16 s.

Both short and full probability arrays match the Mac **bit for bit**. Full-file
traces recover all 428 / 107 update scopes, with ANE activity in every update
and no target GPU intervals. This does not prove placement of every operation:
small embedding calls have sparse hardware-event coverage on the phone.
Recorded peak client footprint is about 290 / 285 MB, excluding unattributed
external/system allocations. Neither phone energy nor phone FluidAudio speed
was measured.

### Source accuracy and precision

The independent oracle uses the original FP32 NVIDIA checkpoint through
Transformers, with the same cache and lookahead policy. Thresholds below are
0.5, and disagreement is measured relative to the union of active speaker/frame
decisions, comparing arrival-order slots directly.

| Policy / precision | Full Moon speech disagreement | 97.6s multi-speaker disagreement |
| --- | ---: | ---: |
| fast32 W8A16 | 1.50% | 13.35% |
| **fast32 FP16** | **1.32%** | **0.085%** |
| fast128 W8A16 | 0.78% | 0.85% |
| **fast128 FP16** | **0.198%** | **0.105%** |

The multi-speaker fixture comes from
`hf-internal-testing/dummy-audio-samples/diarization_example.mp3`, decoded to
16 kHz mono. W8A16 fast32 assigns some audio to an extra speaker slot; FP16
retains the source's six active slots. FP16 fast128 retains its source's seven
slots. Full-recording fast32 still has 36 threshold crossings in a second slot
where FP32 has none; the port is not bit-identical to FP32. Mean absolute
probability error is 0.00123 / 0.000221 on the full recording and
0.000388 / 0.000500 on the multi-speaker fixture, for fast32 / fast128.
These are **source-agreement checks, not human-annotated DER**.

FP32 authoring matches the independent model within 0.000001 relative RMS;
FP16 frozen native fixtures are approximately 0.06–0.21% relative logit RMS.
The complete streaming checks include frontend, cache decisions and final flush;
matching isolated logits alone does not establish recurrent accuracy.

The host cache matches the independent source exactly in synthetic fast32 and
fast128 tests covering FIFO overflow, 14 updates, compression and overlapping
activity. A stable full sort selected different copies of equally scored frames;
matching the source CPU partial-selection strategy fixed their subsequent order.

## Encoder experiments

Fast128 FP16, full recording, three-run warm medians from the experiment batch:

| Graph | Processing | First observed preparation | Output versus baseline |
| --- | ---: | ---: | --- |
| Separate Q/K/V, full queries | 2.093 s | 39.67 s | Baseline |
| Fused Q/K/V projection | 2.138 s | 26.29 s | Identical probabilities |
| Queries tiled in groups of 128 | 2.196 s | 52.06 s | Identical probabilities |

Neither variant improved throughput; the simple graph remains selected. These
are individual preparation observations, not a controlled compiler-time ranking.
Quantization also gave no useful measured throughput advantage. Keep FP16's
better source agreement; the smaller INT8 graph is an experiment only.

## Commands

```sh
xcodebuild -scheme diarization-coreai-bench -destination 'platform=macOS,arch=arm64' \
  -configuration Release -derivedDataPath .build/out -jobs 2 build
.build/out/Build/Products/Release/diarization-coreai-bench \
  --model /path/to/fast32 --audio /path/to/audio.wav --output /tmp/coreai.json --runs 3

cd Benchmarks/Parakeet/FluidAudioReference
swift build -c release --product DiarizationFluidReference --jobs 2
.build/release/DiarizationFluidReference --model /path/to/fluid-models \
  --profile fast32 --audio /path/to/audio.wav --output /tmp/fluid.json --runs 3
```

Run builds and measurements sequentially. `--fixtures` on the native benchmark
checks captured independent embeddings/logits without updating the streaming
cache; `--diagnostics DIRECTORY` captures the warmup's frontend, embeddings,
logits and cache for explicit qualification. Instrumented and uninstrumented
measurements must remain distinct.
