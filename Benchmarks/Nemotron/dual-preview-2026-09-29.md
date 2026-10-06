# Nemotron English dual preview experiment

Qualification on a 16 GB M3 MacBook Air, macOS 27.0.1
(26A434). The source is NVIDIA's English streaming checkpoint, revision
`ebe59e5a817142986528bbbee5dba8db7b38ed50`. Uses public Core AI APIs.

The authoritative branch runs [70,13] / 1.12-second updates. A separate
[70,1] / 160-millisecond branch copies its state after each authoritative
update and supplies only a provisional suffix. Six speculative updates run
between authoritative updates; the seventh is omitted. Speculative state
never feeds the authoritative branch. Catch-up bypasses preview entirely;
returning to live waits for a fresh quality boundary instead of replaying
backlog through the preview state.

## Standalone 160 ms control

Public audio: excerpts from John F. Kennedy's **“We choose to go to the Moon”**
speech, 20 seconds and the full 1,095.3-second recording. Timings exclude
preparation and PCM loading, include frontend, state handling, decoder,
partial delivery and final flush. Each uses 160 ms PCM delivery. Short results
are medians of three passes after one warmup; full results are one pass after
one full warmup. No real-time pauses in this table.

| Mode | 20 s processing | Full recording processing |
| --- | ---: | ---: |
| Quality only, same new bundle | 0.277 s | 17.601 s |
| Standalone continuous 160 ms | 1.516 s | 89.992 s |
| Six 160 ms previews + one quality update | 1.588 s | 90.922 s |

The full recording uses 6,847 encoder calls in either low-latency design:
6,847 short calls for standalone, or 5,868 short + 979 quality calls for dual.
The dual design costs about 1% more than continuous low-latency on the full
recording. It costs about 5% more on the short excerpt. Small shapes do not
make the weight-heavy encoder proportionally cheaper: measured short and
quality encoder calls are both approximately 10.5 ms on this Mac.

Every authoritative partial and final token/frame in dual mode matches
quality-only **within the new bundle**, including the full recording, paced
short delivery, partial catch-up, and complete catch-up. Entirely catch-up
processing takes 0.274 s on the short excerpt and performs no preview work.
`compare_preview.py` checks histories, final results and scheduling.

The published single-shape bundle takes 17.218 s on the full recording. Its
final text/token IDs match the new bundle, but 14 of 4,413 token emission
frames differ (mostly one 80 ms frame, maximum four). One partial differs in
token history before converging. Thus exact timestamp equivalence to the
published export is **not** established; the re-export has small emission-timing differences.

## State and placement

Initial checkpoint restoration discarded the compiler's preferred tensor
layout and allocated extra staging buffers. Reusing the existing state banks
and copying contiguous logical rows reduced short dual processing from
1.954 s to 1.588 s. Generic element-wise strided copies were slower than bulk
row copies. Checkpoints own their state, preserve tensor strides, and do not
alias the authoritative buffers.

A bounded Instruments trace of the unchanged dual graphs recorded 523 graph
calls, 523 ANE predictions and no target-process GPU intervals. It included
108 preview encoder calls and 18 quality encoder calls. Median ANE intervals
were 10.262 ms and 10.150 ms respectively. This was before the host buffer
copy improvement; host timings from that trace are not the final timings.
Placement evidence does not measure DRAM bandwidth or ALU occupancy.

Raw measurement reports and trace exports are archived under
`/Volumes/aiscratch/sttcoreai-work/archives/local-cleanup-2026-10-03/reports/nemotron-preview-2026-09-29/`.

## iPhone qualification

September 29, iPhone 15 Pro Max (A17 Pro), Release, iOS 27.0.1. Bounded
160 ms file reads and authoritative partial-history hashing are included; no
real-time waits. Three short repetitions and one full repetition, each after a
20 s warmup. All timed runs stayed foregrounded at nominal thermal state.

| Mode | 20 s clip | 1,095.3 s “We choose to go to the Moon” speech |
|---|---:|---:|
| Quality 1.12 s | 0.359 s | 21.070 s |
| Dual 160 ms + 1.12 s | 1.990 s | 117.545 s |

Initial preparation of the new dual bundle was 55.293 s (encoder 53.067 s).
Subsequent fresh-process cached preparation was 0.138–0.190 s in clean timing
runs. Peak dual-mode client footprint on the full recording was 756.6 MB;
this does not include all accelerator-service allocations. These are processing
times, not measured live word latency or energy consumption.

Every authoritative partial token/frame digest and final token/frame sequence
matched the quality-only control on the same phone, on both clips. The full run
performed 979 quality updates plus 5,868 preview updates.

A separate trace using the driver's ordinary `--trace` command captured all
18 quality encoders, 108 preview encoders, and 126 subsampling calls with ANE
predictions. It captured 147/147 predictor step calls with ANE predictions;
only 1/124 tiny joint-only scopes contained an ANE prediction, so this trace
**does not establish ANE execution for the joint-only path**. There were zero
GPU intervals attributed to the benchmark process. No ALU or energy claim is
inferred from the hardware intervals.

The physical-device trace driver now records device-wide by default and filters
app signposts/GPU events during analysis. Remote-PID attachment was removed from
this path after repeatedly failing to find an alive wireless app. The trace
start notification still gates inference; complete scope duration and both
encoder call counts are mandatory. The updated default succeeded on its first
invocation; no special retry flag was used. ANE attribution is temporal.

The qualified dual bundle is published at [a8c91d5](https://huggingface.co/coder543/nemotron-speech-streaming-en-0.6b-coreai/commit/a8c91d5fc16d70f4590f4ae7946dae410a680323).
The local evaluation receipt and authoring qualification JSON were excluded.
All 17 published payload/card files match the Hub checksums. Installed-model
update checks compare runtime payloads and ignore README-only changes. Phone
results and bundle hashes are in `phone-preview-2026-09-29.json`.

## Live punctuation regression

The initial display forwarded every speculative token, including sentence
punctuation. Quality rebasing could remove a speculative mark during silence,
then the next preview would re-predict it. The raw 20 s JFK replay contained
four such disappear-and-return cycles (5.60, 7.84, 10.08 and 15.68 s), even
without smooth typing.

The display now withholds standalone speculative sentence punctuation until
quality confirms it. It preserves quality punctuation, speculative words,
apostrophes, hyphens, numerical separators and interior abbreviation dots.
Decoder state and final output are unchanged. A repeat Mac diagnostic replay
had zero such cycles and identical authoritative partial hashes, final token
IDs and token frames. This was a Debug correctness replay, not a new speed
measurement. Model-free tests also cover repeated silent updates and keeping
native word timings consistent with the displayed tokens.

Clients can disable speculative work with
`NemotronLiveTranscriber(..., lowLatencyPreview: false)`. The default remains
enabled when the bundle supports it; older bundles use quality-only execution.
