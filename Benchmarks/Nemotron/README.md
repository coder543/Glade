# Nemotron streaming measurements

M3 MacBook Air, 16 GB, macOS 27, September 27, 2026. Both selected bundles
use W8A16 encoders and FP16 ANE recurrent/vocabulary graphs, with persistent
source-correct state at the **1.12-second** tier. CPU decoding remains a control.
Energy has not been measured; the ANE preference for live use is a placement
choice rather than a measured power-saving claim.

Independent [word-boundary qualification](../Alignment/README.md) finds that
source-faithful token emission frames are too late to treat as precise acoustic
word boundaries. The report compares both streaming models with Parakeet V3 and
a dedicated forced aligner; it does not introduce a runtime timestamp correction.

JFK's **“We choose to go to the Moon”** speech: a 20-second excerpt and the full
1,095.3-second recording. Three Release runs after one warmup; preloaded PCM,
no realtime sleeps. Includes features, all graph calls, greedy decoding,
partial transcript retrieval and final flush; excludes loading and file I/O.

| Runtime | 20s excerpt | Full speech | Full RTFx |
| --- | ---: | ---: | ---: |
| **English Core AI, ANE decoder** | **0.265 s** | **14.676 s** | **74.6×** |
| English FluidAudio | 0.374 s | 22.479 s | 48.7× |
| **Multilingual Core AI, ANE decoder** | **0.300 s** | **17.097 s** | **64.1×** |
| Multilingual FluidAudio | 0.444 s | 25.258 s | 43.4× |

Observed packaged preparation was 25.72 s English / 26.54 s multilingual;
subsequent new processes prepared in 0.054 / 0.061 s. Related driver caches
may have been reused: these are not guaranteed pristine-install times.
Every packaged short/full run exactly matches its corresponding prepackaging
ANE decoder's text, token IDs and emission frames. Timing changes between
unchanged runs are variation, not evidence of another optimization.

Separate bounded traces show 414/414 English and 435/435 multilingual graph
calls with one ANE prediction, and zero target GPU intervals. Compiler cache
manifests mark all five functions in each bundle fully placed on the ANE.
These observations do not measure occupancy or rule out CPU host work.
In particular, very short English joint-head hardware intervals should not be
used to derive an arithmetic ceiling. Energy remains unmeasured.

## iPhone qualification

iPhone 15 Pro Max, iOS 27 (24A437), Release, nominal thermal state. Three
unpaced runs after warmup include bounded WAV reading and conversion as well as
the complete streaming pipeline. English: **0.356 s / 18.894 s** (58.0× full);
multilingual: **0.386 s / 21.785 s** (50.3× full). First observed preparation
was 28.61 / 29.37 s, with subsequent loads around 0.082 s.

Both full traces contain all 979 encoder and 979 subsampling calls with ANE
predictions. All 4,414 / 5,506 predictor-step calls also contain ANE predictions,
and both traces have zero app GPU intervals. Multilingual has 978/978 standalone
joint calls with ANE events; English has only 16/978, so placement of every
tiny English joint invocation is unresolved. The trace warned of log-stream
drops; expected encoder/subsampling counts and complete recording scopes pass.

English text and tokens match Mac; 16 of 4,413 emission frames differ by up to
0.32 s. Multilingual short tokens match; full tokens differ stably, with the same
Whisper-normalized WER of 71/2,220 (3.20%) as Mac and FP32. Its benchmark-normalized
phone score is 124/2,219 versus Mac 122 and source 121. Phone language qualification
here is English only. See [release qualification](release-qualification-2026-09-27.json).

## Decoder choice and buffer reuse

The best English CPU control was 14.646 s, so CPU decoding has no substantial
advantage over the selected ANE bundle in these runs. Multilingual CPU scalar
decoding took 24.464 s; batching 14 frames and using contiguous vocabulary
outputs improved it to 22.674 s. Every nonblank invalidates later speculative
frame decisions. The ANE predictor/head improved that result further.

Allocating decoder outputs on every call gave 17.303 s English / 20.020 s
multilingual. Compiler-preferred strides, separate current/next state banks,
and releasing stored references before mutable access improved the candidates
to 15.163 / 17.578 s, without changing any token or emission frame. The final
packaged runs above independently verify the same output.

## Multilingual source qualification

The independent oracle is Transformers 5.16.0 `Nemotron3_5AsrForRNNT`, FP32
CPU/SDPA, source revision `ea30d66debe3740a08b573244286791d423d6b3e`.
Semantic attention history is 56 positions; physical cache storage is 70 with
older entries masked. The direct 56-slot graph failed ANE compilation on this
Mac; padding storage preserves the source computation while enabling ANE use.
The vocabulary is 13,088 and the model has a language-conditioned projector.
FluidAudio's multilingual metadata declares 42 history positions, so its speed
comparison does not isolate otherwise identical graphs.

The projected native encoder output exceeded a 5% relative-RMS gate, reaching
about 17%. Keeping the small projector FP16 did not resolve it. An independent
FP32 reference using identical dequantized W8 weights reproduced the error
amplification; native error versus that quantized reference was 0.18–1.99%.
This diagnostic distinguishes weight error from native arithmetic error; it
must not replace transcript comparisons against the original FP32 checkpoint.

Whisper-normalized WER on the full speech is **71/2,220 (3.20%)** for both the
original source and Core AI, versus **81/2,220 (3.65%)** for FluidAudio. The
benchmark normalizer gives 121/2,219 source, 122/2,219 Core AI and 134/2,219
FluidAudio. One speech does not establish a general accuracy ranking.

Thirteen short cases cover English and explicit/automatic prompts for German,
Chinese, Arabic, Japanese, Korean and Ukrainian. Eleven exactly match official
source token IDs; the remaining differences are German punctuation and one
Chinese character. ANE and CPU decoder controls match all 13 texts and token
sequences; two cases differ in token emission frames. This is limited coverage,
not comprehensive multilingual WER qualification. Emission frames are not
qualified word-boundary alignments. Upstream prompt slots include languages
intended for adaptation as well as transcription-ready/broad-coverage languages.

Compact packaged evidence: [release qualification](release-qualification-2026-09-27.json).
Source/CPU language comparison: [short cases](multilingual-cases-2026-09-27.json).
ANE/CPU comparison: [decoder cases](multilingual-ane-decoder-cases-2026-09-27.json).
Current source packaging and licenses are described in
[authoring](../../Models/Nemotron/README.md). Both bundles are public on HF;
[release pins and verification](../RELEASES.md) identify the exact assets used by Lexeme.

---

# English CPU-decoder controls

M3 MacBook Air, 16 GB, macOS 27, September 27, 2026. Experimental public Core AI
runtime for `nvidia/nemotron-speech-streaming-en-0.6b`, revision
`ebe59e5a817142986528bbbee5dba8db7b38ed50`. The 1.12-second tier processes 14 new
encoder frames per update, with 70 cached attention positions and persistent
convolution/RNNT state. No independent-utterance batching or history resets.
This section records the earlier CPU-decoder control; the current selected bundles above use ANE decoding.

## Full streaming throughput

JFK's **“We choose to go to the Moon”** speech, 1,095.3 seconds. Release builds,
preloaded PCM, no realtime waits. Includes features, causal subsampling, encoder,
CPU RNNT, partial transcript delivery and final flush. Excludes loading and one
warmup. Three measured recordings per configuration, all nominal thermal state.
Each Core AI recording performs 979 encoder updates.

| Implementation | Median processing | RTFx |
| --- | ---: | ---: |
| FluidAudio 1.12s tier, public streaming API | 22.479 s | 48.7× |
| Initial Core AI implementation | 18.721 s | 58.5× |
| Core AI with reusable, correctly strided outputs | 15.526 s | 70.5× |
| **Core AI with compact subsampling caches as well (CPU control)** | **14.646 s** | **74.8×** |
| Fused subsampling + encoder experiment | 14.960 s | 73.2× |

Selected runs: 14.646 / 14.507 / 14.756 seconds. Every token and emission frame
matches the initial implementation, including the fused experiment. Combined
Q/K/V projection showed no clear latency gain in an encoder probe. Fusion did
not improve end-to-end speed; slightly lower graph-call time was accompanied by
more CPU time. Separate runs do not prove fusion itself makes decoding slower.

FluidAudio library revision `5c51c5c93afff0d89594a2a93c3103e790ba648c`, converted
model revision `e673531caa6d25ab7baf5a8c14c9b99ba1551838`. It is a black-box speed
baseline, not the correctness oracle. Timing includes `getPartialTranscript()`;
the earlier run without this accessor is superseded. Neither FluidAudio source
nor models were modified. Original checkpoint identity inside its converted
bundle was not independently verified.

Selected last client-plus-neural memory ledger snapshot: approximately 972 MB,
versus 1.81 GB initially. These are snapshots, not peak memory or RSS. Selected
observed load: 0.469 s with an already prepared encoder. Initial separate encoder
preparation was 27.5 s; the fused experiment prepared in 53.5 s. No pristine-cache
whole-bundle cold-start claim is available.

## Correctness and cadence

The independent oracle is Transformers 5.16.0's `NemotronAsrStreamingForRNNT`,
loaded directly from NVIDIA's checkpoint in FP32 with SDPA. The installed eager
path produces nonfinite initial output; SDPA is finite. FP32 authoring matches
12 successive source updates, including history rollover, within 0.001% relative
RMS. Native W8A16 encoder relative RMS is 1.46–4.73%; native subsampling is about
0.31–0.33%. Swift frontend relative RMS against source is 8.5e-8.

The 20-second excerpt exactly matches source tokens. On the full speech:

| Implementation | Benchmark-normalized WER | Whisper-normalized WER |
| --- | ---: | ---: |
| Official Transformers FP32 | 113/2,219 = 5.09% | 56/2,220 = 2.52% |
| Core AI W8A16 | 112/2,219 = 5.05% | 55/2,220 = 2.48% |
| FluidAudio | 115/2,219 = 5.18% | 58/2,220 = 2.61% |

Reference: the adjacent transcript in `coder543/stt-bench-matrix`, revision
`4689df1aec5dd0e96b223caf3a9a176675c10fa5`. Small differences on one speech do not
establish a general accuracy advantage. RNNT token emission frames are exposed;
these are not qualified word alignments.

PCM delivery every 80 ms preserves the same 1.12-second encoder cadence and exact
tokens/frames; it is not the model's native 80 ms attention tier. With actual
1.12-second waits on the 20-second clip, one measured recording gave median/p95
update costs of 22.1/33.2 ms for Core AI and 30.7/51.6 ms for FluidAudio. Sleeps
are excluded. Paced behavior is slower; no energy savings have been measured.

## Useful arithmetic efficiency

Count two FLOPs per multiply-add. The 24 encoder blocks have width 1,024, two
feed-forward modules of width 4,096, Q/K/V/O projections and a gated convolution
module. Dominant matrix/conv parameters total
`24 × (4 × 1024 × 4096 + 7 × 1024² + 9 × 1024) = 579,035,136`.
They require 16.213 GFLOPs per 14-position update. Attention products, exact
relative-position Fourier operations and output projection bring the encoder
to 16.459 GFLOPs. Subsampling adds 0.299 GFLOPs. The original relative-position
projection of constants is folded during export, not runtime work.

Scaling steady-state work to actual audio excludes the final padded tail and
gives **16.39 TFLOPs of ANE arithmetic**, including 16.10 TFLOPs for the encoder.
Startup history changes this estimate negligibly. CPU work, physical alignment
padding, normalization, nonlinearities and copies are excluded.

| Measurement scope | Useful throughput | Fraction of provisional 18.6 TFLOP/s |
| --- | ---: | ---: |
| Entire 14.646 s pipeline | 1.12 TFLOP/s | 6.0% |
| Encoder calls, 10.531 s in that recording | 1.53 TFLOP/s | 8.2% |
| Encoder ANE hardware interval, separate short trace | 1.60 TFLOP/s | 8.6% |

Selected short trace: 108 unique ANE predictions across 108 graph calls, zero
target-process GPU intervals. Encoder median call/ANE duration: 10.918/10.312 ms.
Subsampling: 1.515/0.519 ms. Full-recording times use separate untraced runs.

These ratios are **useful-FLOP efficiency, not ALU occupancy**. The denominator
is an externally supplied provisional reference, not a locally validated peak.
Only 14 query positions give ideal W8 weight-only reuse of 28 FLOPs/byte. Even
an optimistic 100 GB/s available to this workload limits this simplified model
to 2.8 TFLOP/s, before activation/other traffic. One read of each block weight
per update implies about 56 GB/s at the observed encoder hardware time. This is
a traffic estimate, not measured DRAM bandwidth or proof of the bottleneck.

`estimate_utilization.py` reproduces the arithmetic. `analyze_placement.py`
attributes exported Instruments tables. Compact evidence is in
`measurements-2026-09-27.json`; full local reports and bounded traces are in
`/tmp/nemotron-coreai-2026-09-27`.

## Run

```sh
swift build -c release --product nemotron-coreai-bench
python3 Benchmarks/Granite/run_clean.py \
  .build/out/Products/Release/nemotron-coreai-bench \
  --model /path/to/nemotron-bundle --audio /path/to/audio.wav \
  --output /path/to/new-result.json --runs 3
```

Use `--paced` for realtime waits; `--allocate-outputs` disables output reuse as
a control. Normal library/CLI behavior enables reuse. The CLI recognizes the
bundle with `glade asr audio.wav --model ... --json`; JSON includes final text, token IDs
and emission frames. All 51 current model-free library tests pass. Lexeme integration passes 72 targeted macOS tests and builds for arm64 iOS Simulator. iPhone execution remains unqualified for these Nemotron bundles.
