# Physical device benchmark

Glade Benchmark is a disposable SwiftUI test app for iPhone and Apple Watch.
It runs the public Glade recording API on an installed model, separately from
Lexeme and routine unit tests. On iOS, its only UIKit use is `ScreenSleepService`,
which disables automatic screen lock for preparation and testing and restores
the idle timer afterward. Keep the app in the foreground; this does not override
manual locking or grant background inference time. watchOS has no equivalent
general-purpose idle timer override, so keep the Watch app active during tests.

The harness also detects `granite-turboctc-coreai-v1` bundles and constructs the
specialized `TurboCTCTranscriber`. Pass `--model` with that bundle's Documents
directory. TurboCTC runs one encoder pass; `--two-pass` is rejected. Its shared
shape functions remain loaded across warm repetitions. Preparation and idle
prevention use the same harness, without changing either model's computation.
The recording adapter preserves the runtime's batch capability and ordered
results, so the harness uses the same bounded concurrent scheduling as the
library. TurboCTC reports frontend and graph-call durations separately; sums of
concurrent graph durations are not elapsed wall time.

For a matched TurboCTC comparison, `--native --model MODEL_Q8_0.gguf` selects
Lexeme's packaged transcribe.cpp with Metal and four CPU threads. The same
recording reader, chunker and timing scopes wrap both runtimes. This opt-in
benchmark project therefore needs the sibling `Lexeme/Packages/TranscribeCpp`
package; the Glade shipping library has no transcribe.cpp dependency.

Build sequentially, selecting your own signing team in Xcode or passing
`DEVELOPMENT_TEAM=<your-team>` to `xcodebuild`; no team is tracked in the
project.
If a local signing profile uses a different harness bundle identifier, pass that
identifier to `run_device.py --app-identifier`; it is also used for trace preflight.
The standalone harness uses `@testable import Glade` to exercise our own
internal two-pass stage boundary; build with `ENABLE_TESTABILITY=YES` even in
Release. This does not enable private Apple APIs or change Lexeme's build.

The iPhone target also joins `group.zeropascals.Models` for explicit cache diagnostics.
It normally uses Core AI's app-private cache. `--group-model RELATIVE_PATH` reads
an installed bundle directly from the group instead of copying weights into
Documents. For a single graph, use `--cache-probe shared` or `--cache-probe
private`, `--group-asset RELATIVE_PATH`, and `--output REPORT.json`. This hashes
the source package, measures specialization separately from function loading,
and reports full Swift/NSError diagnostics without cache invalidation or retries.
`--copy-probe-source` creates a uniquely named source copy in the harness's own
Documents to test another source path without altering any installed model.
These checks establish load behavior, not accelerator placement or inference
accuracy. Never replace or clear the App Group container when deploying inputs.

The harness uses the public `com.apple.developer.kernel.increased-memory-limit`
entitlement, as Lexeme already does. On the tested iPhone 15 Pro Max this raises
the reported application allowance to 6 GiB; availability varies by device.
It does not reserve memory or prevent an OS termination.

```sh
STT_DEVICE='your-connected-device-UDID'
xcodebuild -project Benchmarks/Device/GladeBenchmark.xcodeproj \
  -scheme GladeBenchmark -configuration Release -destination "id=$STT_DEVICE" \
  -derivedDataPath /tmp/glade-iphone-build -allowProvisioningUpdates \
  -collect-test-diagnostics never ENABLE_TESTABILITY=YES build
xcrun devicectl device install app --device "$STT_DEVICE" \
  /tmp/glade-iphone-build/Build/Products/Release-iphoneos/GladeBenchmark.app
```

Copy the verified source bundle and mono 16-kHz benchmark audio into the app's
Documents directory. Model weights and audio are not bundled into the executable
or committed to Git. These commands preserve other contents of the container:

```sh
xcrun devicectl device copy to --device "$STT_DEVICE" \
  --source /path/to/verified-release --destination Documents/granite-w8a16 \
  --domain-type appDataContainer --domain-identifier zeropascals.GladeBenchmark
xcrun devicectl device copy to --device "$STT_DEVICE" \
  --source /path/to/jfk_rice_16k.wav --destination Documents/jfk_rice_16k.wav \
  --domain-type appDataContainer \
  --domain-identifier zeropascals.GladeBenchmark
xcrun devicectl device copy to --device "$STT_DEVICE" \
  --source /path/to/jfk_rice_16k_20s.wav --destination Documents/jfk_rice_16k_20s.wav \
  --domain-type appDataContainer \
  --domain-identifier zeropascals.GladeBenchmark
python3 Benchmarks/Device/run_device.py --device "$STT_DEVICE" \
  --model granite-w8a16 --audio jfk_rice_16k_20s.wav --verify-bundle --runs 3 \
  --reference /path/to/mac-short-result.json --output /path/to/new-short-results
```

For Apple Watch, use the standalone `GladeBenchmarkWatch` scheme and the
Watch's device UDID. This target has no transcribe.cpp or increased-memory
entitlement. Its App Group allows explicit probes of shared model directories;
normal benchmark models can remain in the app's Documents folder. The library builds against
the public watchOS 27 SDK.

```sh
STT_WATCH='your-connected-watch-UDID'
xcodebuild -project Benchmarks/Device/GladeBenchmark.xcodeproj \
  -scheme GladeBenchmarkWatch -configuration Release -destination "id=$STT_WATCH" \
  -derivedDataPath /tmp/glade-watch-build -allowProvisioningUpdates \
  -allowProvisioningDeviceRegistration -collect-test-diagnostics never \
  ENABLE_TESTABILITY=YES build
xcrun devicectl device install app --device "$STT_WATCH" \
  /tmp/glade-watch-build/Build/Products/Release-watchos/GladeBenchmark.app
```

Copy inputs as above, using the Watch bundle identifier
`zeropascals.GladeBenchmark.watch`, then run:

```sh
python3 Benchmarks/Device/run_device.py --platform watch --device "$STT_WATCH" \
  --model parakeet110m --decoding ctc --audio jfk_rice_16k_20s.wav \
  --verify-bundle --runs 3 --reference /path/to/mac-ctc-short-result.json \
  --output /path/to/new-watch-results
```

`parakeet-hybrid-coreai-v1` supports `--decoding tdt` and `--decoding ctc` with
the same weights. Foreground, thermal and memory evidence is retained on both
platforms. An interrupted Watch run is not a clean performance measurement.
For a strict CPU control, add `--cpu-only`: both acoustic graphs use
`SpecializationOptions.cpuOnly`, and TDT uses its CPU decoder. The report names
this policy explicitly. Other model families reject this benchmark option.

`--probe-asset PATH --probe-compute-unit default|cpu|gpu|neuralEngine` runs a
single-asset diagnostic directly in the app. It records public Core AI and
Core ML device discovery, specialization/loading errors, and memory. The asset
is relative to Documents; no shared storage or cache invalidation is involved.
`export_compute_probe.py` creates deterministic convolution controls as `.aimodel`
and precompiled `.mlmodelc` packages. Only the Core ML control performs inference
and checks every output against 1.125. `--depth` generates a fused convolution/ReLU
chain. `run_compute_probe.py` runs matched CPU-only and CPU+ANE controls and can
capture Instruments with `--trace`. Every call is validated, with prediction time
recorded separately from loading and output checks. The first call is retained
but excluded from warm medians. Its compute plan is scheduling evidence, not a
hardware execution trace. These assets and reports stay outside Git.

`Models/Parakeet110M/export_watch_probe.py` exports an experimental Core ML encoder
and real-speech reference tensors for diagnosing watchOS Core AI failures. Pass
`--fixtures DIRECTORY --skip-plan` to the control driver: the latter avoids loading
a second copy to query its compute plan. This probe measures the encoder only, without
frontend/subsampling or TDT decoding. Numerical error and CTC frame IDs are
recorded for every call. Export the subsampling graph with `--stage subsampling`
to exercise the complete pipeline: `run_device.py --coreml-hybrid DIRECTORY`
uses those precompiled Core ML graphs alongside the original hybrid bundle
for frontend constants, vocabulary and CPU decoder weights. Add `--cpu-only`
for the matched control. `--coreml-concurrency 1|2|3|4` selects the maximum
number of in-flight acoustic requests (default one). One loaded instance of
each graph serves concurrent calls through Core ML's public async prediction
API, with separate request buffers. The recording queue holds at most eight
15-second chunks; results are returned in audio order. Frontend extraction and
TDT decoding remain actor-isolated on the CPU, and can overlap other chunks'
accelerator work. The report records concurrency, queue size and API choice.
This is an experimental benchmark backend; it does not replace the shipping
Core AI runtime or its qualified artifacts.

The larger Watch experiments also accept self-contained Core ML bundles through
the ordinary `--model DIRECTORY` option. Their metadata selects
`parakeet-tdt-coreml-v1` (V2 TDT), `nemotron3-diarization-coreml-v1`, or
`nemotron-rnnt-streaming-coreml-v1` (English streaming ASR). Compile their source
`.mlpackage` files for the target platform before transferring the resulting
`.mlmodelc` directories and metadata/frontend/decoder sidecars. Retain source
compilation time separately from app loading; a precompiled package can still
include opaque on-device specialization in its measured load.

Run each model independently, beginning with the 20-second audio and one timed
pass. `--prepare-only` provides a separate load/peak-memory check. `--cpu-only`
selects the matched CPU control, and V2 accepts `--coreml-concurrency 1|2|3|4`.
Stateful models preserve serial update order and reject acoustic concurrency
overrides. The Watch still needs to remain active; progress shows each loading
stage and a periodic elapsed/memory/thermal heartbeat during preparation.

```sh
python3 Benchmarks/Device/run_device.py --platform watch --device "$STT_WATCH" \
  --model nemotron-streaming-coreml --audio jfk_rice_16k_20s.wav \
  --warmup jfk_rice_16k_20s.wav --runs 1 --preparation-timeout 180 \
  --reference /path/to/reference-transcript.json --output /path/to/new-watch-run
```

The V2 and English streaming runtimes support retaining model handles or loading
one encoder stage at a time through `runtime.json`. Retaining handles avoids
repeated model initialization; the English exporter defaults to that policy.
Stage loads are included in inference time and recorded individually when
`one_stage_at_a_time` is selected. Cuts preserve full attention within the V2
chunk, and the streaming ASR keeps every layer's projected attention and causal
convolution state at the qualified 1.12-second cadence. Both use the original
CPU recurrent decoder; this policy is recorded in the report and `runtime.json`.
The diarization backend keeps its published speaker cache and cadence, writes
raw probabilities beside the JSON, and supports `--reference-probabilities
/path/to/source.f32` for numerical and 0.5-threshold comparison. Transcript,
numerical, foreground and memory evidence are separate from accelerator
placement; requesting CPU+ANE is not an execution trace.

Streaming FP16 cache and hidden tensors pass directly between predictions,
preserving the producer's strides, ownership and finite-value checks. Only the
final encoded features are converted for the CPU decoder. See the
[Watch experiment results](../WatchCoreML/README.md) for measured policy costs
and memory observations.

`Models/Nemotron/export_coreml_watch.py` and
`Models/Nemotron/validate_coreml_watch.py` provide the English source export and
explicit Core ML fixture replay, including attention-cache rollover. The macOS
`STTHybridBenchmarkCLI` also recognizes all three self-contained formats and
uses the same bounded recording/stateful PCM path. Its diarization report writes
`OUTPUT.json.probabilities.f32` for matching source checks. Keep models, source
audio, converted packages and retained measurement evidence outside Git.

The `STTHybridBenchmarkCLI` macOS command-line target reuses that Core ML runtime
and the public bounded recording API for matched cross-device measurements.
Build it with `ENABLE_TESTABILITY=YES`, then pass `--model BUNDLE --audio WAV
--warmup SHORT_WAV --runs 3 --decoding ctc|tdt --output REPORT.json`. Add
`--coreml-hybrid COMPILED_GRAPHS --coreml-concurrency 4` for Core ML; omit those
options for the normal Core AI runtime. Compile the same source `.mlpackage`
files separately for `macos` and `ios` with `coremlcompiler`. The iPhone Core ML
path supports the normal `--trace` option; it validates both acoustic call counts.
Watch tracing continues to use `run_compute_probe.py` because its hardware table
does not expose complete inference intervals.

For a Mac-only Core ML TDT decoder experiment, add `--coreml-batched-decoder`
to use the existing CPU matrix-matrix decoder over the bundle's bounded
recording batch. Without the flag, chunks decode separately. This does not
change shipping runtime defaults, model weights, encoder concurrency or cuts.
The CLI records the selected path, thermal state and native token/word timings
so a scalar/batched comparison can check more than text. Compare full recordings
with the same `--coreml-strategy`, model directory and concurrency. The index of
[runtime comparisons](../Comparisons/README.md) links the separate analyses.
`--coreml-single-threaded-blas` additionally selects Accelerate's public
thread-local single-thread policy only during synchronous decoder work, then
restores the previous policy. It is a separate memory/throughput experiment.

### Watch GGUF experiment

The Watch benchmark target links the sibling SwiftLlamaCPP package. Its Watch
slice uses CPU and Accelerate; no Metal or Neural Engine backend is built.
Install the chosen GGUF into this benchmark app's Documents directory, then launch:

```sh
xcrun devicectl device process launch --device "$STT_WATCH" --terminate-existing --console \
  zeropascals.GladeBenchmark.watch \
  --run-benchmark --llm-model LFM2.5-230M-QAD-Q4_0.gguf \
  --output watch-llama.json --exit-after-run
```

Keep the Watch unlocked and this app in the foreground. This mode skips speech
model preparation. It warms each workload before three measurements, with fresh
contexts for 128-, 512- and 1,024-token prefill and 10-/64-token decode. Decode
evaluates a fixed token count without sampling or early EOS, matching the native
benchmark's scope. Separate title checks exercise the actual Swift session, chat
template and Liquid's suggested sampling (temperature 0.1, top-k 50, repetition
penalty 1.05) using a required `set_note_title` call. The native
tool grammar is eager, arguments are validated and no textual follow-up is
generated. The 64-token cap includes call syntax and a brief title. The report records each
phase's throughput, complete title latency, memory footprint and thermal state.
Model weights and result files remain outside Git.

`--llm-context 1024 --llm-title-transcript REFERENCE.txt` qualifies the Watch
app's smaller context using three short notes and the beginning of the supplied
real transcript. Copy the reference to the exact path `Documents/REFERENCE.txt`;
a single-file copy's destination is a file path, not its parent directory.
The harness reserves 64 output tokens for each complete call, starts directly
with the eager tool envelope and checks a single validated title.
The longest prefill control is 960 tokens for this context. These model runs
are explicit hardware experiments and are excluded from routine unit tests.

`--llm-shared-watch-models` reads the title GGUF from the benchmark app's
configured App Group under `CoreMLWatch/Models/lfm-350m-watch/`, instead of
copying it into Documents. `--llm-speech-release-control` constructs the shared
Watch speech runtime wrappers, calls their full unload, and retains those
wrappers through the LLM test to verify CPU-weight release independently of
object destruction. It does not prepare or predict speech graphs.
`--llm-client-reserve-mib 32` retains a touched 32 MiB allocation as an explicit
client-memory stress control (accepted range: 0–64 MiB). The JSON identifies
both controls; these are opt-in benchmarks, not normal application policies.

Use `--audio jfk_rice_16k.wav --vad granite-w8a16/silero` for the complete
recording with CPU Silero. `--reference` compares every successful segment's
token IDs, boundaries, text, and consumed sample count with a Mac report.
Differences are recorded for investigation, not silently treated as an accuracy
pass. The default warmup is the separate 20-second clip. Each run retains the
prepared Granite functions but uses the normal recording chunker and capacity
retry policy. The wrapper defers runtime unloading until all repetitions finish.

For the recording-wide memory experiment, add `--two-pass --all-shapes --runs 1`
and supply `--vad granite-w8a16/silero`. It runs CPU Silero first, encodes all
segments to the same lossless local FP16 spool as the Mac experiment, releases
the acoustic stage, then loads the editor and emits every segment in order.
One fresh process produces one complete pass. Preparation, per-stage warmup,
acoustic/editor passes, stage switching, app footprint and scene lifecycle are
reported separately. The screen remains awake and shows chunk progress in both
passes. Progress rendering and persistent checkpoint writes are included in
these diagnostic timings. As on the Mac experimental path, a capacity miss is
an error rather than permission to truncate a draft. `--prepare-only` and
Instruments tracing currently use the interleaved benchmark path.

The interleaved benchmark and direct per-chunk iOS runtime default to retaining
the selected shape's functions. The public recording API instead defaults to
two passes with an in-memory handoff and all shapes within each active stage. It releases previous shape handles when changing capacity,
without changing attention, audio, weights, or predictions. `--all-shapes`
retains all functions for comparison; `--active-shapes` explicitly selects the
iOS default. Initial preparation still allocates model-wide backend resources;
selecting fewer handles does not by itself reduce that initial allocation.

Preparation emits starting/completion events for every `.aimodel`, including
the number of shape functions and its load duration. Completed assets can reuse
their normal Core AI caches after an interrupted run. The progress UI also shows
elapsed time, process footprint, app memory headroom, and thermal state.
Per-asset timing does not distinguish a cache hit from a fast compilation.
If loading fails and the runtime rebuilds an asset's public Core AI cache,
a separate retry event records the elapsed time and original error. Completion
time includes both attempts; the report retains the retry alongside completions.

Bundle verification streams each manifest-listed file through SHA256 using
bounded autorelease scopes. Without those scopes, bridged `FileHandle` read
buffers can remain alive through subsequent preparation and distort memory
measurements. Inference uses bounded file reads and verifies that every audio
sample reaches the ordered segments. Memory counters are diagnostic only;
the harness lets iOS enforce its memory limits and does not apply Lexeme's LLM
memory target or an additional benchmark memory cutoff.

Reports separate preparation, warmup, and each timed pass. `task_info` process
footprint is sampled every 50 ms; `os_proc_available_memory` measures the app's
remaining allocation allowance, **not system free RAM**. Neither reports all
external ANE driver/service allocations. Compare thermal states and treat the
first preparation separately from cached launches. Progress UI rendering is
suppressed during warmup and timed inference to avoid contaminating GPU traces.
SwiftUI scene-phase events identify foreground interruptions during preparation
and each pass. A phone call can suspend the app even with the idle timer disabled.
Exclude passes whose `lifecycle.uninterrupted_foreground` is false from clean
timing comparisons; the harness preserves their outputs and elapsed times.
`host_build_configuration` identifies Debug versus Release. Relaunching an
installed Debug app without a debugger does not enable Release optimization.

For a separate placement run, add `--trace /tmp/granite-phone.trace --runs 1`.
The driver first completes a preparation-only launch through CoreDevice, saving
its report and progress under `preflight/`. Instruments then launches the app
itself through `xctrace --launch`, with the same model and unique output file.
This avoids wireless process-discovery failures encountered when attaching to
a CoreDevice-launched app, including a PID that CoreDevice confirmed alive.
Device-wide CLI recording also disconnected before starting, while an
Instruments-owned launch recorded normally. The recording-start Darwin
notification confirms startup; complete runtime scopes and graph counts verify
coverage. No sleep or stale PID substitutes for that validation. The placement
profile uses the Logging template with Neural Engine, GPU, Metal Performance
Overview and runtime signposts. It avoids the CPU sampling included implicitly
by the Core AI template; `--trace-template "Core AI"` retains that diagnostic
option. All capture uses public Xcode tools. Traced timings are diagnostic;
report clean timing runs separately. Export and analyze the relevant tables with
`Benchmarks/Granite/analyze_signposts.py`, using process name
`GladeBenchmark`. Keep traces outside Git, archive with verified hashes, and
remove local diagnostic intermediates after analysis.
Device traces launch a new benchmark process, then stop when it exits.
Analysis filters signposts and GPU activity by
`--process-name GladeBenchmark`; ANE intervals have temporal attribution only. Review trace data-loss warnings and confirm
that the recording and expected model scopes are complete. The driver rejects
a disconnected trace even when xctrace exits with status zero, exports the
hardware/signpost tables, and requires a complete timed recording scope matching
the benchmark's duration. A preferred ANE
setting alone does not establish placement: an ANE compiler failure can leave
a successfully loaded model executing on the GPU.

`--preparation-timeout 180` rejects configurations that exceed three minutes
of preparation. The driver starts its deadline from the app's elapsed-time
heartbeat, terminates the benchmark app on expiry, and marks the saved status
as timed out. This limit excludes later warmup, tracing and transcription.

## Additional published model families

The same harness recognizes Parakeet TDT V2/V3 fast and quality, Cohere,
Nemotron streaming ASR, and Nemotron 3 Diarization from `metadata.json`.
It also recognizes experimental `qwen3-asr-coreai-v1` bundles. Qwen uses the
bundle's audio capacity and independent decoder lanes through the public batch
recording adapter. Its ASR benchmark does not invoke forced alignment. Graph
timings distinguish prefill from decode and each cache capacity. The memory
sampler reports the peak simultaneous client footprint plus neural allocations
attributed outside that footprint; neural allocations already included in the
client footprint must not be added again. These ledgers differ between macOS
and iOS. Source audio and weights should be copied into a new benchmark-only
Documents subdirectory, preserving every installed shared model.
Parakeet scheduling and shape selection use the bundle's `runtime.json` through
its public factory. Streaming ASR and diarization retain their state throughout
one recording, reset between repetitions, and use their fixed published cadence.
They stream bounded file reads and include I/O/frontend/output delivery in phone
processing time; they do not use real-time pauses. Diarization writes raw speaker
probabilities after timing so source-agreement checks can be performed off device.

The wrapper retrieves that optional `.probabilities.f32` file beside `result.json`.
The retained batch wrapper also forwards model-native chunk planning, so Ultra
uses the same speech-head boundaries as the ordinary recording API.
It checks repeated token/probability stability; source accuracy and ANE placement
remain separate explicit checks. Trace both short and long audio for bundles with
multiple input shapes. Keep preparation outside traces, retain foreground and
thermal diagnostics, and do not label a preferred-ANE run as verified placement
without matching the hardware intervals to the runtime scopes.

For a targeted compiler-cache diagnostic, `--invalidate-asset-cache
subsampling.aimodel` uses the public `AIModelCache.deleteEntry` API for that
asset and the ANE-preferred specialization options before loading. It does not
invalidate other assets, remove model weights, or clear the system cache tree.
The invocation and report record this explicit operation; ordinary runs preserve
the caches. A successful load after an ANE compiler error can still be a cached
GPU fallback, so rerun the hardware trace after such an experiment.

Measured September 27 phone results for nine published profiles are in
[the qualification report](release-qualification-2026-09-27.json), including
accuracy comparisons, per-asset preparation, thermal states and separate
hardware-placement captures. Hot first-preparation runs are excluded from
reported transcription medians.

## Forced alignment

Qwen bundles use `--text transcript.txt` for one supplied transcript, or
`--segments plan.json` for the Mac alignment benchmark's contiguous segment plan
(`startSample`, `sampleCount`, `text`). Paths are relative to Documents. This mode
aligns the entire supplied plan for warmup and each measured repetition; the ASR
`--warmup` audio option does not apply. As in the Mac benchmark, file reading is
excluded from alignment time. `--settle SECONDS` allows the phone to cool after
initial specialization before warmup.

`--reference` accepts a `qwen-aligner-coreai-bench` JSON report. It compares input
tokens, audio bounds, raw timestamp classes and repaired word boundaries, and
records disagreements instead of treating plausible timings as a correctness
pass. A separate `--trace` run checks the complete recording scope and expected
counts for subsampling, audio, text/prefill and timestamp-head graph calls.
Preparation is sequential, reports each asset, and retains the normal public
cache. These alignment measurements do not include speech recognition.

Nemotron `--dual-preview` runs the bundle's six 160 ms provisional updates per
1.12 s quality update. Both quality-only and dual controls use 160 ms file reads
and record a digest of every authoritative token/frame history. Compare those
digests and final tokens/timestamps, not just final text. Trace validation checks
quality and preview encoder scopes separately plus all subsampling calls.

`--install-nemotron-preview SOURCE_DIRECTORY` is an explicit deployment action
for a qualified English dual bundle in Documents. It validates the source,
stages a copy, verifies every copied file, and atomically replaces only
`SpeechModels/NemotronCoreAI/nemotronEnglish`. It cannot accept a destination or
replace the App Group root. Other installed model directories remain untouched.

## TTS phone qualification

The iPhone target also links the optional `GladeMOSS` product and supports
`--tts-family kokoro|paradee|pocket|moss|mossLocal|mossNano`. `--tts-input` is a Documents-relative
UTF-8 text file or JSON array of submissions. The `run_tts_device.py` driver
runs clean timing separately from Instruments-owned placement captures, preserving
all other model storage and caches. `--app-identifier` selects an explicitly
signed disposable fixture when the default bundle identifier is unavailable.

Ordinary text and the common synthesis interface are the default. Explicit
`--backend-only --phonemes` controls retain the supplied phoneme plan and seeds.
Use `--streaming` for
immediate-demand incremental output, and `--memory phased|resident` plus `--batch`
for the supported policies. MOSS additionally accepts encoded reference conditioning
with `--voice-audio`/`--voice-codes`, a bounded `--kv-mib`, and `--prefill 1...128`.
Default prefill remains 128; a smaller bound retains the full prompt/KV history.

Local Transformer and Nano use the common session with single-lane qualification.
Their `--voice-codes` diagnostic input is a JSON array of frame-major IDs from the
matching codec: twelve IDs per frame for Local, sixteen for Nano. Local supports
`--memory phased` to release GPU language weights during codec rendering. Nano
uses its bundled compute policy for both transformers and the codec. Stereo
48 kHz output remains interleaved in the collector and is saved without changing
its channel count.

Traced timed passes wait for a unique Documents marker written only after the
Instruments recording-start notification. Nano validation checks every expected
transformer invocation and all four codec groups; Local checks all twenty-three
codec groups. Preparation and warmup finish before the timed scope.

Preparation, warmup, WAV output and thermal/foreground evidence are separate.
The harness saves a preparation checkpoint before warmup and samples public
MLX/task counters every 250 ms during warmup, so a killed process retains useful
evidence. The phone result distinguishes logical mapped GPU allocation from
physical footprint and does not use app allocation headroom as system-free RAM.

A unique `--transfer-ready` marker can keep the app awake and visibly waiting
while model files arrive. Create that marker only after copying the complete
verified source; transfer wait is excluded from preparation. This never clears
or replaces an App Group container.

[October 9 phone results](../TTS/Phone-2026-10-09.md) include full Moon-speech
controls and per-entrypoint placement for Kokoro, Paradee and Pocket, plus the
unsuccessful memory-constrained MOSS test. Raw traces/audio/crash logs stay
outside Git. The trace analysis derives the target PID from the recording scope
and validates expected stage counts. Its model-free checks run with:

```sh
python3 Benchmarks/Device/test_tts_trace_driver.py
```
