# English word-alignment robustness pilot

The [expanded speaker-held-out evaluation](WordAlignmentBroadEvaluation.md) covers 28,970 source-word instances and 44 speakers. This page retains the initial pilot and its smaller-sample findings.

Measured November 15, 2026 on an M5 Max MacBook Pro (64 GB), macOS 27.2.1, Release builds, High Power mode.

The pilot does not establish a consistent advantage for making native/Qwen timings a mandatory first pass. Independent MFA gives the sharpest typical clean boundaries. Qwen-guided local refinement gives small clean F1 gains but does not eliminate large errors and can increase their tail. Native-guided refinement is substantially worse on the joined contexts. Selective backup helps when MFA cannot align noisy speech.

## Corpus and protocol

The source is 26 public clips, **315 source-word instances and 90.51 seconds**: an official public TIMIT sample, a manually corrected L2-ARCTIC example, and 24 Buckeye excerpts from the public CorpusTools test fixture. This small pilot is dominated by one Buckeye recording; it does not represent a broad speaker population. Source provenance and original human boundaries are retained with the evidence.

Five synthetic joined contexts insert pauses of 0.15, 0.8 and 2.5 seconds. References are shifted by exact integer-sample offsets. Two contexts combine different source recordings; three join excerpts of the same Buckeye recording. These are not natural meetings, and their corpus-based source-group labels are not new human speaker annotations.

Each case has four versions: clean, additive white Gaussian noise at **10 dB SNR**, white noise at **0 dB SNR**, and two-speaker speech interference at **10 dB SNR**. SNR uses full-clip RMS, including pauses. At 0 dB the source and added noise have equal average power. Interference uses held-out LibriSpeech speakers 6930 and 1320, with source attribution and CC-BY-4.0 notices retained. Augmentation does not time-stretch or shift audio; peak normalization avoids clipping. Seeds and waveform hashes are frozen. Noise realizations are condition-specific, so method comparisons are paired within each condition.

The resulting **124 cases contain 804.47 seconds**. Joined/noisy versions repeat the same 315 source-word instances and are not independent annotation samples. User recordings are not included.

The reference-text track supplies the same human transcript to every aligner. The ASR-text track freezes Fluid Speech Pro Clean's transcript and gives that exact text to all alignment approaches. Native ASR consumes only audio. Recognition failures never borrow reference text.

## Methods

- **Independent MFA:** Glade's unadapted English US ARPA GMM/HMM pass, comparing beam 10/retry 40 with beam 40/retry 160. The wider path is retained; disagreement over 100 ms is marked estimated. No automatic backup improves this baseline, and estimated words remain scored. This does not exercise the desktop MFA speaker-adaptation workflow.
- **Qwen:** the published Glade Qwen3-ForcedAligner bundle.
- **Native:** Fluid Speech Pro Clean's native TDT timings.
- **Guided local MFA:** fixed four-second target word groups with 1.5 seconds of surrounding audio and neighboring transcript words as context. Each word has one owner. This is padded local re-alignment, not a decoder with soft timing priors.
- **Selective local repair:** keep stable MFA words; use initial timings for unresolved words or words whose overlapping contexts disagree by over 100 ms. Expand repairs when mixed sources cross a boundary. No human timestamps choose repairs.
- **MFA-first repair controls:** use the same selective repair on full-MFA output, invoking native/Qwen backup only when needed. This separates backup benefits from local-window benefits.

Whole-case fallback controls (retry full MFA or retain the entire original guide) are also retained in the complete results. They often erase local refinements on joined contexts. These are benchmark policies; no shipping app default was changed.

## Scoring

Word labels are normalized and matched by text-only minimum edit distance. Predicted timestamps never choose a more favorable match. Threshold comparisons include a one-nanosecond numerical tolerance, far below one PCM sample, so exact boundary ties are counted consistently. Both word starts and ends are scored. **Boundary F1 at 50 ms** includes every predicted and reference edge, so missing words and failed alignments reduce the score. MAE, median and p95 score exact matched words only and must be read with coverage. Estimated words remain in the scores. This is this pilot's word-start/end protocol, not a claim of equivalence to another benchmark's boundary conventions.

Native, Qwen and MFA outputs were identical across all three repetitions, including timing values and failures. Uncertainty describes competing search/context results, not nondeterminism.

## Short clips, fixed ASR transcript

Boundary F1 (%), tolerance 50 ms; higher is better. Each column has the same 26 source clips and 315 reference words.

| Approach | Clean | White noise, 10 dB SNR | White noise, 0 dB SNR | Speech interference, 10 dB SNR |
| --- | ---: | ---: | ---: | ---: |
| Native Fluid | 34.8 | 37.1 | 24.5 | 35.5 |
| Qwen | 81.8 | 59.2 | 19.0 | 77.5 |
| Independent MFA | 87.4 | 64.7 | 8.5 | 83.0 |
| Native → local MFA, selective repair | 87.1 | 64.5 | 23.5 | 81.7 |
| Qwen → local MFA, selective repair | 87.7 | 63.8 | 18.7 | 82.6 |
| Full MFA → native repair | 87.4 | 65.0 | 23.5 | 83.0 |
| Full MFA → Qwen repair | 87.4 | 64.8 | 18.5 | 83.0 |

On clean short clips, median errors are **8.8 ms for independent MFA**, **23.4 ms for Qwen**, and **66.5 ms for native timings**. Both selectively repaired guided variants have 8.9 ms medians.

Severe noise exposes coverage loss. Independent MFA returns no timings for 15/26 ASR-text clips at 0 dB SNR. Its surviving matched-word median cannot describe whole-corpus success. Native backup restores much of the missing timing coverage, but native timing alone still has the highest 50 ms F1 there. On the reference-text track, independent MFA fails on 21/26 clips at 0 dB SNR. These failures remain in the denominator.

## Joined contexts, clean fixed ASR transcript

All approaches match the same 290 of 315 reference words. Tail counts are matched start/end boundaries, not words.

| Approach | Median error | p95 error | F1 at 50 ms | Boundaries over one second |
| --- | ---: | ---: | ---: | ---: |
| Native Fluid | 75.4 ms | 238.8 ms | 32.8% | 0 |
| Qwen | 21.9 ms | 75.6 ms | 81.2% | 2 |
| Independent MFA | 8.5 ms | 200.0 ms | 80.8% | 5 |
| Native → local MFA, selective repair | 11.0 ms | 221.2 ms | 70.3% | 5 |
| Qwen → local MFA, selective repair | 9.7 ms | 221.2 ms | 81.9% | 7 |
| Full MFA → native repair | 9.1 ms | 188.1 ms | 78.5% | 5 |
| Full MFA → Qwen repair | 8.5 ms | 188.1 ms | 80.9% | 5 |

Qwen-guided refinement raises F1 from 80.8% to 81.9%, while increasing p95 error from 200.0 to 221.2 ms and over-one-second boundaries from five to seven. With speech interference, it lowers F1 from 79.6% to 75.1%. This is not a consistent robustness improvement. Native-guided refinement lowers clean joined-context F1 to 70.3%.

## Human-transcript control, clean short clips

| Approach | Median error | F1 at 50 ms |
| --- | ---: | ---: |
| Qwen | 24.3 ms | 85.2% |
| Independent MFA | 8.7 ms | 94.4% |
| Qwen → local MFA, selective repair | 8.9 ms | 94.6% |
| Full MFA → Qwen repair | 8.8 ms | 94.4% |

The 94.4% → 94.6% change from guided refinement is one additional successful boundary out of 630. It is exploratory evidence, not demonstrated general superiority.

## Timing and retained evidence

Each model was initially prepared and given one prediction warmup, then each clip/job was called three times serially. Processing-work comparisons sum the same repetition index across prepared calls; they are not complete app wall-clock latency. Guided Qwen always includes its initial alignment work. Stable MFA-first controls do not charge Qwen. ASR-text comparisons include the same recorded recognition component. Identical local jobs are reused; early fallback does not charge unexecuted later windows.

Initial preparation, per-call MFA re-preparation, file I/O and app model-switch overhead are excluded from those prepared-call sums and retained separately where measured. MFA's uncertainty wrapper can release weights; the runner explicitly re-prepares it outside each call timer. Fast failed alignment attempts must not be read as successful throughput. No new placement trace or memory-peak claim is made.

Exact inventories, runtime/binary fingerprints, original predictions, per-policy word outputs, human references and evaluation source are retained in AITracker. Three suite-level shared inputs represent audio, human transcripts and frozen ASR transcripts; per-condition details live in the dataset/results instead of hundreds of shared-input dropdown entries.

## Reproduction

Build the explicit harness and run its model-free scoring/planning tests:

```sh
xcodebuild -scheme word-alignment-bench -configuration Release \
  -destination 'platform=macOS' -derivedDataPath .build build
python3 -m unittest discover -s Scripts/Tests -p test_alignment_benchmark.py -v
```

`Scripts/alignment_benchmark.py` provides `prepare`, `asr-manifest`, `plans` and `score`; each has `--help`. Source manifests contain `id`, `audio`, `text` and `gold: [{text, start, end}]`. Preparation expects canonical 16 kHz mono 16-bit WAVs plus two held-out interference recordings. Fresh output paths protect retained evidence.

Run `word-alignment-bench --mode native` on the prepared corpus; freeze its text with `asr-manifest`; run `--mode qwen` on human and ASR manifests separately; generate padded contexts with `plans`; run `--mode mfa` on those jobs; then `score` compares the frozen predictions. Data/models remain outside the checkout.

A larger set with independent human boundaries, more speakers, natural noisy meetings and held-out tuning/evaluation splits is needed before selecting a new default.
