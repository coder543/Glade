# English word alignment: expanded speaker-held-out evaluation

Measured November 15, 2026 on an M5 Max MacBook Pro (64 GB), macOS 27.2.1, Release builds, High Power mode.

This expands the [315-word pilot](WordAlignmentExperiments.md) to **28,970 annotated source-word instances across 44 speakers**. Noise variants and narrative windows do not count as additional independent speakers. These are source-word occurrences, not distinct vocabulary types or an assertion that model pretraining excluded the corpora.

The corpora have different reference coverage and must be interpreted separately. **Buckeye's references contain only the foreground speaker, while its waveforms can contain substantial interviewer speech.** Its supplied-reference track is partial-transcript alignment, not alignment given a complete transcript. Its ASR-track F1 also penalizes correctly transcribed interviewer words that have no reference labels, so it is not ordinary full-recording ASR or word-timing accuracy. There is no meaningful pooled accuracy score across these reference types.

## Read-speech reference agreement

The clean held-out L2-ARCTIC read subset contains 216 utterances, 2,055 annotated words and 18 speakers. With the manually reviewed supplied transcript:

| Approach | Boundary F1 within 50 ms | Median error | p95 error | Boundaries over 1 s |
| --- | ---: | ---: | ---: | ---: |
| Independent MFA | 93.8% | 10.0 ms | 60.0 ms | 0 |
| Qwen | 80.0% | 30.0 ms | 100.0 ms | 0 |
| Qwen → local MFA, selective | 93.7% | 10.0 ms | 60.0 ms | 0 |

This measures agreement with the reviewed read-speech references. Across all selected read clips, 96.4% of the original reference boundaries remain on a 10 ms grid; the narrative subset has 89.0%. This is consistent with retained aligner initialization, although grid placement alone does not prove whether a boundary was reviewed. Independent human-redrawn timing is not established, so these labels may favor MFA-family timing conventions. These results cannot establish a universal accuracy ranking, complete-conversation accuracy, or the value of desktop MFA speaker adaptation.

## Partial-transcript conversational stress

The Buckeye numbers below remain useful for studying resilience when the supplied text does not cover the speech. They cannot establish that an aligner ordinarily loses seconds despite receiving a complete correct transcript. For example, `s0601b_005` has a foreground reference word “yeah” at 0.1–0.6 s, then “well” at 20.2 s; the ASR hypothesis contains a substantial intervening interviewer passage absent from that reference. A globally forced path can assign foreground words to the wrong intervening sounds.

In this stress condition, the supplied-reference MFA output has 846 over-one-second discrepancies among 37,456 reference boundaries, spread across 129/320 clips. These are not evidence of millisecond-scale uncertainty becoming second-scale error on ordinary complete-transcript input. The distinction also changes the interpretation of the earlier guidance comparisons: their Buckeye F1 is agreement with partial foreground labels, not an overall quality ranking for ordinary conversation transcription.

At 0 dB SNR, independent MFA returns no timings for 28/32 Buckeye, 11/36 read and 21/30 narrative clips on the ASR track. Fallback restores coverage in these stress cases; good surviving-word errors alone do not establish whole-corpus success.

## Corpus and split

| Corpus | Source speakers | Clean cases | Source-word instances | Held-out speakers | Held-out clean words |
| --- | ---: | ---: | ---: | ---: | ---: |
| Foreground-reference conversation | 20 | 400 | 23310 | 16 | 18728 |
| Accented read English | 24 | 288 | 2696 | 18 | 2055 |
| Accented spontaneous English | 21 | 66 | 2964 | 15 | 2092 |

The complete suite has **1,144 cases and 5.04 hours**. The clean source set has 754 clips; the held-out full suite contains 584 clean clips from 34 held-out speakers. The remaining ten speakers are development-only. Speakers exposed in the first pilot stay in development. Scripted prompt IDs are also disjoint across development/evaluation, with the previously exposed prompt explicitly reserved for development. All pilot policies, four-second target windows and 1.5-second padding were frozen before expanded-corpus inference; no new settings were selected on this evaluation set.

- **Buckeye:** 20 excerpts per speaker from the 20-speaker public [alignment mirror](https://huggingface.co/datasets/alexwengg/buckeye), selected by fixed hash order. References derive from the corpus's human phonetic annotations. Waveform durations are read from PCM frames; the mirror's `duration_s` measures the annotated speech span and excludes edge padding.
- **L2-ARCTIC:** 12 manually reviewed read utterances per speaker, plus the spontaneous suitcase narratives, from the [v5.0 release mirror](https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0). Only `/annotation/` word tiers are used; automatically forced-aligned `/textgrid/` files are excluded. The [corpus authors](https://psi.engr.tamu.edu/l2-arctic-corpus/) describe corrected word/phone boundaries and six first-language backgrounds. One spontaneous narrative is excluded before inference because its word tier contains a nonlexical backtick label; its speaker remains represented in the read subset. Original selected TextGrids and the exclusion audit are retained.
- **Longer contexts:** spontaneous narratives are partitioned at annotation word gaps into windows no longer than 27 seconds, preserving every annotated word and PCM sample in accepted recordings. This common, model-independent segmentation is given to all approaches. It is not an ASR-derived alignment boundary.
- **Noise:** two fixed source clips per corpus/speaker receive white Gaussian noise at 10 dB and 0 dB full-clip RMS SNR, or held-out two-voice LibriSpeech interference at 10 dB SNR. At 0 dB, added noise and source speech have equal average power. Peak normalization prevents clipping; no time shift/stretch is applied. The same source subset is used in all three noisy conditions. Clean/noisy comparisons below restrict clean to exactly that subset.

Source revisions, archive and waveform hashes, split assignments, selected annotations, interference attribution and corpus licenses are retained with the evidence. The corpus expansion is research data, separate from downloadable app models; user recordings are not included.

As a provenance cross-check, 21 of the 24 earlier independently curated Buckeye excerpts are wholly contained in individual mirror segments and match their PCM exactly. Their adjusted reference boundaries differ by at most 0.077 ms. The other three were not compared as complete waveforms. This checks the mirror's offset/rounding conventions on the available common recording, not every recording in the corpus.

## Protocol and scoring

Native Fluid Speech Pro Clean recognizes each waveform once. Every ASR-track aligner receives that exact frozen transcript. Nemotron diarization is not run here; this isolates word timing from speaker classification. A separate supplied-reference track removes recognition from the aligner input; the read-speech cohort has complete utterance text, but its reviewed timing references are not established as independent of aligner initialization. Buckeye remains a partial-transcript stress test in both tracks. Each model is called serially; one measured accuracy pass is sufficient after the pilot's three repetitions established deterministic output. Each 100-input process batch has its own initial prediction warmup, recorded separately from the measured calls. Input audio, executable and model hashes are bound to batch receipts and checked on resume.

The MFA path is **Glade's unadapted English US ARPA GMM/HMM implementation**, including its ordinary/wide acoustic-search comparison. It does not run the desktop MFA speaker-adaptation workflow. Guided refinement is the pilot's padded local re-alignment, not soft timing priors inside the decoder. Selective repair retains stable local MFA words and repairs disputed boundaries from the guide. Full-MFA-first repair controls distinguish fallback benefits from local-window benefits. Complete whole-case fallback variants remain in the result dataset.

Exact normalized word labels are matched using text-only edit distance. All predicted/reference start and end boundaries enter **F1 within 50 ms**; absent words, failed alignments and estimated boundaries are not silently removed. Errors/quantiles use exact matched words and must be read with coverage. Inclusive threshold checks allow only a one-nanosecond numerical tolerance. This is the pilot's protocol, not a claim of equivalence to FA-Bench's scoring.

Confidence intervals are descriptive 95% percentile intervals from 2,000 paired bootstrap draws, resampling physical speakers within each corpus/condition/split. Every clip, narrative window and noisy replica for a selected speaker stays in its cluster. Treatment and baseline use the same draws and cases. Intervals are conditional on the sampled prompts and unadjusted for multiple policy comparisons. Corpus results remain separate.

## Held-out ASR-track agreement with available references

Boundary agreement F1 (%), with speaker-bootstrap 95% intervals. Buckeye labels omit interviewer speech, so its scores are stress diagnostics, not full-recording accuracy. Read-speech scores use the complete utterance reference.

| Approach | Foreground-reference conversation | Accented read English | Accented spontaneous English |
| --- | ---: | ---: | ---: |
| Native Fluid | 31.1 [30.0, 32.1] | 43.8 [41.1, 46.7] | 30.2 [27.6, 33.5] |
| Qwen | 73.0 [70.7, 75.2] | 81.8 [78.9, 84.7] | 72.2 [68.1, 76.1] |
| Independent MFA | 79.3 [77.1, 81.4] | 87.3 [84.7, 89.7] | 79.2 [75.6, 83.2] |
| Native → local MFA | 68.7 [66.3, 70.9] | 85.7 [82.7, 88.3] | 66.0 [61.8, 70.6] |
| Qwen → local MFA | 77.6 [75.2, 80.0] | 87.3 [84.6, 89.7] | 77.1 [73.0, 81.1] |
| Full MFA → native repair | 72.0 [68.3, 75.4] | 87.1 [84.5, 89.5] | 69.9 [63.0, 78.0] |
| Full MFA → Qwen repair | 77.8 [75.4, 80.2] | 87.3 [84.7, 89.7] | 76.6 [71.7, 81.4] |

Paired change from independent MFA, in percentage points; brackets are the paired speaker-bootstrap 95% interval.

| Corpus | Native → local MFA | Qwen → local MFA | Full MFA → Qwen repair |
| --- | ---: | ---: | ---: |
| Foreground-reference conversation | -10.6 [-11.5, -9.9] | -1.7 [-2.6, -0.9] | -1.5 [-2.2, -0.9] |
| Accented read English | -1.6 [-2.4, -1.0] | -0.0 [-0.3, +0.2] | -0.0 [-0.3, +0.2] |
| Accented spontaneous English | -13.2 [-14.9, -11.5] | -2.1 [-3.8, -0.7] | -2.6 [-4.5, -1.0] |

## Clean matched-word errors and large shifts

These errors concern exact matched words; coverage and the all-boundary F1 above prevent a failed aligner from looking accurate merely by returning fewer words. Tail counts are boundaries, not words.

| Corpus / approach | Median (ms) | p95 (ms) | Boundaries >1 s | Matched reference words (%) |
| --- | ---: | ---: | ---: | ---: |
| Foreground-reference conversation / Native Fluid | 75.2 | 296.3 | 94 | 89.8 |
| Foreground-reference conversation / Qwen | 25.0 | 293.8 | 902 | 89.8 |
| Foreground-reference conversation / Independent MFA | 11.0 | 213.1 | 682 | 89.1 |
| Foreground-reference conversation / Qwen → local MFA | 13.0 | 260.0 | 867 | 89.8 |
| Foreground-reference conversation / Full MFA → Qwen repair | 12.5 | 259.8 | 815 | 89.8 |
| Accented read English / Native Fluid | 60.0 | 190.0 | 0 | 92.8 |
| Accented read English / Qwen | 25.7 | 76.5 | 0 | 92.8 |
| Accented read English / Independent MFA | 10.0 | 60.0 | 0 | 92.8 |
| Accented read English / Qwen → local MFA | 10.0 | 60.0 | 0 | 92.8 |
| Accented read English / Full MFA → Qwen repair | 10.0 | 60.0 | 0 | 92.8 |
| Accented spontaneous English / Native Fluid | 80.0 | 310.0 | 14 | 88.4 |
| Accented spontaneous English / Qwen | 30.0 | 370.0 | 68 | 88.4 |
| Accented spontaneous English / Independent MFA | 10.0 | 210.0 | 48 | 88.4 |
| Accented spontaneous English / Qwen → local MFA | 20.0 | 300.9 | 65 | 88.4 |
| Accented spontaneous English / Full MFA → Qwen repair | 15.1 | 390.0 | 72 | 88.4 |

## Matched clean/noisy source subsets

Boundary F1 (%). Each table uses identical source clips across its four columns. Augmentations are dependent copies, not additional source words.

### Foreground-reference conversation

| Approach | Matched clean | White,10 dB SNR | White,0 dB SNR | Speech,10 dB SNR |
| --- | ---: | ---: | ---: | ---: |
| Native Fluid | 31.9 | 31.8 | 30.0 | 31.8 |
| Qwen | 75.8 | 60.9 | 27.7 | 65.6 |
| Independent MFA | 80.7 | 58.9 | 3.8 | 70.7 |
| Native → local MFA | 72.1 | 57.0 | 33.9 | 62.5 |
| Qwen → local MFA | 79.9 | 63.8 | 30.1 | 69.4 |
| Full MFA → native repair | 74.5 | 58.7 | 31.0 | 63.7 |
| Full MFA → Qwen repair | 80.2 | 64.0 | 28.4 | 69.9 |

### Accented read English

| Approach | Matched clean | White,10 dB SNR | White,0 dB SNR | Speech,10 dB SNR |
| --- | ---: | ---: | ---: | ---: |
| Native Fluid | 46.1 | 43.7 | 38.9 | 46.2 |
| Qwen | 81.6 | 56.0 | 27.6 | 70.5 |
| Independent MFA | 87.7 | 54.7 | 21.5 | 76.4 |
| Native → local MFA | 86.3 | 54.7 | 29.4 | 75.5 |
| Qwen → local MFA | 87.9 | 54.8 | 26.0 | 76.4 |
| Full MFA → native repair | 87.6 | 54.2 | 29.4 | 76.4 |
| Full MFA → Qwen repair | 87.9 | 54.7 | 26.3 | 76.4 |

### Accented spontaneous English

| Approach | Matched clean | White,10 dB SNR | White,0 dB SNR | Speech,10 dB SNR |
| --- | ---: | ---: | ---: | ---: |
| Native Fluid | 30.7 | 32.1 | 27.9 | 31.8 |
| Qwen | 71.7 | 46.9 | 17.7 | 57.9 |
| Independent MFA | 80.0 | 49.3 | 5.3 | 65.2 |
| Native → local MFA | 67.8 | 46.3 | 28.5 | 54.7 |
| Qwen → local MFA | 77.2 | 50.5 | 19.6 | 63.3 |
| Full MFA → native repair | 71.3 | 45.9 | 27.1 | 52.2 |
| Full MFA → Qwen repair | 77.2 | 50.5 | 18.9 | 61.3 |

## Supplied-reference track: partial foreground / complete read / subject narrative

Boundary agreement F1 (%); the reference text is supplied in this track. Buckeye text is partial, rather than a complete conversation transcript. Native ASR is not a forced aligner and has no row here.

| Approach | Foreground-reference conversation | Accented read English | Accented spontaneous English |
| --- | ---: | ---: | ---: |
| Qwen | 84.1 | 80.0 | 83.0 |
| Independent MFA | 88.6 | 93.8 | 89.8 |
| Qwen → local MFA | 88.6 | 93.7 | 88.7 |
| Full MFA → Qwen repair | 88.7 | 93.8 | 89.4 |

Matched-word tails on the supplied-reference track (Buckeye remains partial-transcript stress):

| Corpus / approach | Median (ms) | p95 (ms) | Boundaries >1 s |
| --- | ---: | ---: | ---: |
| Foreground-reference conversation / Qwen | 24.0 | 101.0 | 692 |
| Foreground-reference conversation / Independent MFA | 11.2 | 126.3 | 846 |
| Foreground-reference conversation / Qwen → local MFA | 12.9 | 100.0 | 672 |
| Foreground-reference conversation / Full MFA → Qwen repair | 12.0 | 106.3 | 721 |
| Accented read English / Qwen | 30.0 | 100.0 | 0 |
| Accented read English / Independent MFA | 10.0 | 60.0 | 0 |
| Accented read English / Qwen → local MFA | 10.0 | 60.0 | 0 |
| Accented read English / Full MFA → Qwen repair | 10.0 | 60.0 | 0 |
| Accented spontaneous English / Qwen | 29.7 | 95.0 | 2 |
| Accented spontaneous English / Independent MFA | 10.0 | 83.0 | 4 |
| Accented spontaneous English / Qwen → local MFA | 15.0 | 81.5 | 2 |
| Accented spontaneous English / Full MFA → Qwen repair | 10.0 | 85.0 | 2 |

Text-only edit matching can have ambiguous associations when recognition removes repeated words. The ASR track uses the same frozen text-only matching rule for every aligner, but its tail counts can reflect that ambiguity as well as actual alignment errors. Supplying the reference removes recognition-edit ambiguity in the aligner input, but does not make an incomplete foreground transcript complete. The read-speech cohort avoids that coverage problem, but retains the annotation-independence limitation described above.

## Scope and retained evidence

This is substantially broader than the pilot, but is not a natural overlapping-meeting benchmark. Buckeye provides conversational excerpts with foreground-only labels. Untranscribed interviewer speech can create substantial transcript/audio mismatch; ASR words that correctly describe it must not be called recognition errors. Speech interference is controlled mixing, not independently annotated simultaneous speakers. L2-ARCTIC deliberately tests accented speech; it should not be pooled with Buckeye to claim a universal English accuracy ranking. Speaker holdout protects this experiment's development/evaluation distinction, not a claim that the original models never trained on these speakers or corpora.

Processing-work totals sum recorded prepared component calls, including fixed ASR and only reached repair/fallback jobs. They exclude initial/per-batch preparation, per-call MFA re-preparation, warmups, file I/O and app model switching. Derived policies reuse raw calls, rather than representing additional end-to-end application runs. Ordinary system background work was present; this is an accuracy study, not a fresh placement, peak-memory or controlled throughput qualification.

Complete raw outputs, failed/estimated words, per-policy word predictions, development/evaluation results, speaker-clustered intervals, input media and exact model/software inventories are retained in AITracker. The mixed-reference profiles are diagnostic stress records without pooled accuracy scores; read-speech reference-agreement results are indexed separately. There are three suite-level shared inputs (audio, human transcript, frozen ASR transcript); per-clip data remains in opaque datasets, outside the shared-input dropdown.

Reproduce curation, deterministic augmentation, resumable serial inference and clustered statistics with `Scripts/alignment_broad.py`; the frozen policy planner/scorer remains in `Scripts/alignment_benchmark.py`. Both expose `--help`. Run the model-free checks with:

```sh
python3 -m unittest discover -s Scripts/Tests -p 'test_alignment*.py' -v
```

No app alignment policy was changed by this study.

## Candidates for a better alignment stage

[Zyphra's FuseAlign reproduction](https://huggingface.co/Zyphra/fusealign) is a promising permissively licensed candidate, with [Apache-2.0 Python and C++/ggml implementations](https://github.com/Zyphra/fusealign-multilingual). It jointly localizes audio and text, then predicts each word's boundaries and presence independently. This is designed to limit propagation from a mismatched or absent word. The publisher reports lower English boundary errors than Qwen, under a different scoring protocol; those are not Glade measurements. Available weights include a 1.34 GB PyTorch checkpoint and a 0.51 GB Q8 GGUF. Apple-device performance and quality remain unqualified.

[Where Words Begin and End](https://arxiv.org/html/2610.17782v1) reports a stronger Whisper-based aligner than MFA, but its released models are CC BY-NC 4.0 rather than permissively licensed. Its training also includes Buckeye speakers s05–s20, so most of this study's Buckeye evaluation speakers would not be held out from that model. It is a research comparison, not a straightforward permissively licensed replacement.

Nemotron 3's 10 ms output stride describes its speaker-activity grid, not a guarantee that every word or turn boundary is accurate to 10 ms. [NVIDIA's paper](https://arxiv.org/html/2611.12246v1) evaluates time-based diarization error, with zero collar on most sets and a 0.25-second collar on CALLHOME. The model classifies speaker activity directly; it does not have to locate an externally supplied, possibly incomplete sequence of words. These are different accuracy questions.
