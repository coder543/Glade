# English word alignment pilot

Measured on an Apple M3 MacBook Air, October 6, 2026. This is a small accuracy
pilot and CPU feasibility experiment, not an iPhone/Watch qualification or a
change to the shipping aligner.

## Boundary accuracy

Twenty-six public clips contain 315 manually annotated words in 90.5 seconds.
Most words come from one conversational speaker; two additional public
examples cover read and accented English. Clips were selected before reviewing
any model outputs. Human boundaries are the reference, not another aligner's
output. No private recordings or sample audio are stored in this repository.

Each forced aligner receives either reference text or exactly the text emitted
by the indicated recognizer. Every column scores the same intersecting set of
correctly matched words across candidates. The metric averages absolute start
and end error; transcript errors are excluded and coverage is reported below.
These are timing errors, not WER or a score charging every ASR mistake.

| Timing source | Reference text | Parakeet V2 text | Nemotron English text |
| --- | ---: | ---: | ---: |
| MFA 3.4.2, English US ARPA v3 | 16.0 ms | 15.5 ms | 16.9 ms |
| Loaded CPU prototype, same acoustic model | 18.7 ms | 17.8 ms | 18.0 ms |
| Charsiu English Tiny, 10 ms checkpoint | 29.9 ms | 28.9 ms | 29.9 ms |
| Current Qwen3 ForcedAligner Core AI bundle | 30.3 ms | 29.8 ms | 30.0 ms |
| Native recognizer timings | — | 69.2 ms | 251.9 ms |
| Common correctly matched words / 315 | 314 | 293 | 289 |

Native recognition uses the current shared Glade Core ML runtimes used by
the Watch. Nemotron uses 1.12-second updates. Its times are raw RNN-T emission
frame positions, not corrected acoustic boundaries. The large delay here does
not measure the diarization model's timing. Recognition errors and alternative
word segmentation also affect coverage. No Core AI/Core ML placement trace was
collected for the Qwen accuracy run.

MFA's CLI uses per-speaker normalization and its unadapted first-pass model in
this version. The logs contain no fMLLR pass. The loaded prototype uses
per-utterance normalization, MFCC/LDA features, and the original probabilistic
pronunciations, GMM/HMM model and alignment scales. It is separately scored;
it is not described as exactly reproducing MFA's complete desktop workflow.

## Loaded CPU feasibility

The full dictionary's two serialized FSTs occupy approximately 102 MiB. Building
graphs from only each supplied transcript's dictionary pronunciations produced
at most 14 KB of serialized lexicon graphs in this pilot. Every returned word
boundary and label is exactly identical across full, pilot-vocabulary and
per-transcript graph versions on all 78 inputs.

The first-pass alignment uses `final.alimdl`. Removing the unused adapted GMM
avoids retaining both acoustic models. The two original transition models have
identical serialized bytes, and all 78 outputs remain exactly identical with
only the first-pass acoustic model loaded. No weights were altered or quantized.

| CPU research configuration | Warm alignment of 90.5 s | Peak process RSS | Peak footprint |
| --- | ---: | ---: | ---: |
| Full prebuilt dictionary graphs, two acoustic models | 0.31–0.35 s | 863 MB | 604 MB |
| Per-transcript graph construction, two acoustic models | 1.65–1.72 s | 411 MB | 308 MB |
| Per-transcript graphs, first-pass acoustic model only | 1.64–1.70 s | 361 MB | 252 MB |

Times sum the median of three calls per clip for each transcript track.
Per-transcript times include pronunciation graph construction. CPU measurements
use the upstream Kalpy C++ implementation through Python, one BLAS thread, and
sequential calls. RSS/footprint include Python imports, a full dictionary lookup,
all C++ allocations and allocator retention; they are not estimates of a native
Watch implementation. No GPU or ANE resources are used by this CPU prototype.
The single-model prototype initialized in 0.29 seconds after imports/staging.
These short-clip sums do not establish long-recording throughput.

The desktop MFA CLI took approximately 39 seconds per complete pilot. Its
dictionary/database/process/export setup dominates, so embedding that CLI is
not the intended mobile implementation. The same pilot's warm Qwen alignment
took approximately 1.9–2.1 seconds; its observed model preparation on this Mac
took 13.3 minutes, excluded from inference. Charsiu took approximately 1.9–2.2
seconds on CPU after load. The latter checkpoint lacks a weight license
declaration; no redistribution is proposed.

## Conclusion and remaining qualification

MFA is the strongest measured English candidate. Prefer a native CPU port of
its first-pass alignment for English if device qualification confirms these
results. Keep Qwen as an explicit alternative and for its qualified non-English
languages. The existing `STTForcedAligning` interface can accept either.

Before changing defaults, implement and qualify native pronunciation lookup,
out-of-dictionary handling, text-to-word mapping, feature/decoder parity,
bounded processing of long recordings, and iPhone/Watch memory and runtime.
The current experiment preserves upstream `<unk>` acoustic handling for missing
dictionary words; a robust names/numbers/G2P policy remains necessary. It does
not establish incremental/live alignment or noise and speaker-change robustness.
Native live timestamps remain the current Watch path; the iPhone Qwen policy
has not changed.

This direction agrees with [MFA's English benchmark](https://mfa-models.readthedocs.io/en/latest/benchmarks/english_alignments.html)
and the independent [FA-Bench comparison](https://arxiv.org/html/2609.32396v1),
which test much larger human-annotated datasets. Their corpus, scoring and model
settings differ, so their absolute numbers are not interchangeable with this pilot.

Raw results, model provenance, corpus construction, scoring and runner scripts
are retained in private scratch storage in `sttcoreai-work/research/cheap-alignment`. Nothing
has been committed, pushed or uploaded from this experiment.
