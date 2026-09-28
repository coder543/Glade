# Silero chunking beyond JFK

**Decision: keep fixed cuts as the default for both V2 and V3 quality.** Neither
tested Silero policy improved aggregate accuracy on these additional recordings.
V2's 30-second policy was nearly tied: it improved five recordings under Whisper
normalization, but one larger regression erased those gains. Both policies made
V3 worse on five of six recordings. Including the earlier JFK result still leaves
fixed cuts with the lowest aggregate word-error count for both models.

This is an internal decision about these two specific cut-selection policies.
The small English sample set does not establish that other VAD policies cannot
help, and its WER values are not being published on HF.

Six complete recordings, selected before inference, test whether the JFK result generalizes.
Total audio: **149.6 minutes**. M3 MacBook Air, 16 GB; unchanged published V2/V3 quality bundles.

All policies use identical continuous, complete audio and reference transcripts.
Recording identities, individual results and detailed provenance are retained
outside the repository.

## Aggregate accuracy

WER is reference-word-weighted, with JFK excluded. Whisper normalization uses the same settings as the earlier experiment.

| Model | Fixed | Silero 5 s | Silero 30 s |
|---|---:|---:|---:|
| V2 | 5.91% (1383 errors) | 6.14% (1438 errors) | 5.94% (1390 errors) |
| V3 | 9.31% (2178 errors) | 9.73% (2277 errors) | 9.82% (2298 errors) |

Per-recording wins/losses/ties relative to fixed cuts:

| Model | Policy | Improved | Worse | Tied |
|---|---|---:|---:|---:|
| V2 | silero5 | 3 | 3 | 0 |
| V2 | silero30 | 5 | 1 | 0 |
| V3 | silero5 | 1 | 5 | 0 |
| V3 | silero30 | 1 | 5 | 0 |

The alternative benchmark normalization retains more orthographic differences:

| Model | Fixed | Silero 5 s | Silero 30 s |
|---|---:|---:|---:|
| V2 | 7.31% (1684 errors) | 8.13% (1871 errors) | 8.06% (1855 errors) |
| V3 | 9.91% (2282 errors) | 10.36% (2386 errors) | 10.41% (2396 errors) |

Timing is not used to choose the policy in this accuracy experiment.

## Validation and reproduction

Each of the 36 configurations ran separate-chunk decoding followed by batched decoding, with exact token parity required.
The first 20 cases had three measured repetitions; the remaining 16 used one after the experiment focused exclusively on the accuracy decision.
All repeated cases had stable tokens/text. All cases retained every sample once and passed finite/ordered/in-bounds word and token timestamp checks.
Each policy produced the same boundaries for V2 and V3.
Policy order rotates by recording to reduce order effects. Model executions were sequential. No new placement traces were collected.

The exact five-/thirty-second search semantics are described in [the JFK experiment](SILERO_CHUNKING.md).
The runtime and published fixed-cut defaults are unchanged by this comparison.

```sh
python Benchmarks/Parakeet/compare_chunk_policies.py \
  --manifest INPUT_MANIFEST_JSON --releases RELEASES_DIRECTORY \
  --vad SILERO_BUNDLE --executable .build/release/parakeet-coreai-bench \
  --output PRIVATE_RESULTS_DIRECTORY --runs 1
```

Scoring requires `rapidfuzz` and `transformers`. RapidFuzz word-distance results were checked against the earlier scorer and the JFK error counts.
[Structured results](silero-generalization-2026-09-27.json) contain aggregate scores,
paired win/loss counts and validation results. Keep input manifests and generated
raw reports outside the repository; they contain recording identities and transcripts.
