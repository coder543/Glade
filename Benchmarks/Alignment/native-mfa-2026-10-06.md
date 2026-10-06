# Native English MFA qualification

October 6, 2026. Original Montreal Corpus Tools English US ARPA 3.3.0 model,
resolved upstream revision `9c8d5d8e1dd5d9cf188a5571203de0e09ca6bede`.
Apps resolve latest `main`; this revision only records benchmark provenance.

The native CPU runtime embeds Kaldi/OpenFst with Accelerate. It uses the original
unadapted `final.alimdl`, tree, LDA transform and probabilistic pronunciation
dictionary. There is no neural conversion, quantization, Python, specialization,
or inference warmup. Loading parses the acoustic model and dictionary once.
Per-transcript graph construction is included in alignment time. Per-utterance
CMVN and first-pass alignment are used; this is not the complete desktop MFA
speaker-adaptation/database workflow.

## Final alignment

26 public clips, 315 manually annotated words, 90.5 seconds. Same reference-text
pilot as `english-pilot-2026-10-06.md`; no private recordings are included.
Each time sums per-clip medians of three runs, excluding initial load.

| Device | Warm alignment | RTFx | Boundary MAE | Peak app footprint |
| --- | ---: | ---: | ---: | ---: |
| M3 MacBook Air | 0.213 s | 425× | 16.2 ms | Not sampled for this current-model run |
| Apple Watch Ultra 4 | 0.688 s | 132× | 16.2 ms | 69.5 MiB |

Watch model load: **0.991 s**. The entire benchmark remained active in the
foreground, with nominal thermal state before/after. Watch measurement includes
native allocations in the app; Neural Engine/GPU allocations are zero because
this is a CPU runtime. It does not include concurrent ASR/diarization models.
A subsequent SSD-staged Mac run loaded in **0.171 s**. The earlier network-drive loading measurement is excluded from this comparison.

A separate old-model run matched the loaded Python prototype's 18.7 ms aggregate
boundary MAE. Its mean boundary difference from that prototype was 0.87 ms,
with a 130 ms maximum on ambiguous pronunciation boundaries: exact output
identity is not claimed.

## Partial-window feasibility

Watch: 68 supplied-text prefix updates at 1.12-second intervals, using at most
8 seconds of audio and 100 ms of reference-word lookahead. Median call **15.1 ms**,
p95 **36.8 ms**, maximum **48.5 ms**. Boundary MAE **25.7 ms**.

This is an oracle-prefix timing/accuracy control, not a qualified live ASR policy.
It reruns bounded windows, not the complete recording. An append-only live
implementation can align newly emitted words and their audio with left overlap;
it must avoid forcing an incomplete trailing word into a finalized boundary.
The native aligner does not expose persistent streaming decoder state.
The subsequent combined Watch test ran actual Nemotron English streaming ASR,
fast speaker detection and the native MFA tail policy together. The full run
remained active in the foreground. Across 291 correctly matched words, native
boundary MAE was **252.0 ms** and live MFA MAE was **29.4 ms**. Recognition text
was identical before and after alignment. Alignment-call median **19.3 ms**,
p95 **34.4 ms**, maximum **87.9 ms**. The sum of alignment calls was **1.65 s**;
this is live window overhead, not a full-recording offline alignment time.

Peak app footprint was **177.4 MiB**, including all three live runtimes. Core ML
also reported **736.6 MiB** of Neural Engine allocations outside that footprint;
these accounting fields are not proof every byte is simultaneously resident.
The combined run includes model loading, whereas per-update times exclude it.
Core ML preparation dominated startup; MFA loading took **0.807 s** in this run.

The live policy retains at most 10 seconds of PCM and aligns an at-most-8-second
window when new words arrive. It refines at most two earlier words for overlap,
while retaining older timings. Cropping to the previous acoustic boundary is
critical: including earlier speech without its transcript can force it into the
new words. A broad left overlap produced 392 ms MAE and was rejected; freezing
all first estimates produced 195 ms MAE and was also rejected. The accepted
policy changes timings only, never ASR text. Final alignment is a separate pass
with more context after all ASR weights are released.

English final alignment uses MFA by default on iPhone and Watch. Live diarized
English previews use MFA when installed, with native timings as a fallback if a
window fails. The Watch offers no alignment selection; the phone retains Qwen
as an explicit English alternative and for non-English alignment.

Short-clip results do not establish hour-long throughput or general English
accuracy. Numbers, names, OOV words, varied accents and ASR errors need broader
coverage. Cancellation, bounded windows, text normalization and download integrity
have separate model-free tests. Original transcripts are never rewritten by the
alignment pass.


## App integration and delivery

English final alignment defaults to native MFA in Lexeme phone and Watch. Live English speaker assignment uses the qualified bounded tail refinement, falling back to native timings if a window cannot align. Original upstream model and dictionary files download through SwiftModelHub; there is no specialization or inference warmup. The phone retains an explicit Qwen English alternative and its existing non-English policy.

Release builds installed and launched in place on iPhone 15 Pro Max and Apple Watch Ultra 4. Dedicated MFA model folders were validated and seeded without replacing any existing model directory or clearing caches. Model-free validation passed: 510 phone app tests, 78 Watch core tests, 2 shared speaker-core tests, 102 STTCoreAI tests and 50 SwiftModelHub tests. Watch native rename entry uses public SwiftUI TextFieldLink; physical keyboard interaction remains a manual UI check.
