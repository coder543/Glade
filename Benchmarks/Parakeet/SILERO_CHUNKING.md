# Silero-guided quality chunks

Follow-up: the [six-recording comparison](SILERO_GENERALIZATION.md) did not
support enabling either policy by default. Fixed cuts remain the choice for
both V2 and V3; the positive V3 result below did not generalize to that set.

On the M3 MacBook Air, allowing cuts in the final **30 seconds** of each
four-minute chunk improved Parakeet V3 quality on JFK's “We choose to go to the
Moon” speech. V2 did not improve. These are results from one 18-minute 15-second
English recording, not evidence of a general or multilingual improvement.

The experiment used the published V2/V3 quality bundles without changing weights
or graphs: W8A16, 45-second/four-minute shapes, CPU decoding, batch four and four
concurrent encoders. Both Silero policies still produced five chunks, all using
the existing four-minute shape. No recompilation or additional shapes were needed.

## Accuracy and cost

Three warm inference runs per configuration, all at nominal thermal state.
Inference includes features, encoder and decoder. Combined time adds a separately
measured WAV-reading, VAD and chunk-planning pass to the inference median; it is
not the median of three repeated complete file-processing passes. Preparation,
warmup, report serialization and process launch are excluded.

| Model | Cut policy | Inference | Combined time | Combined RTFx | Benchmark WER | Whisper-normalized WER |
|---|---|---:|---:|---:|---:|---:|
| V2 quality | Fixed 240 s | 6.329 s | 6.373 s | 171.9× | 2.43% (54) | 2.03% (45) |
| V2 quality | Silero, final 5 s | 6.366 s | 7.031 s | 155.8× | 2.43% (54) | 2.12% (47) |
| V2 quality | Silero, final 30 s | 6.436 s | 7.127 s | 153.7× | 2.43% (54) | 2.12% (47) |
| V3 quality | Fixed 240 s | 7.821 s | 7.859 s | 139.4× | 4.10% (91) | 3.65% (81) |
| V3 quality | Silero, final 5 s | 7.941 s | 8.607 s | 127.3× | 3.33% (74) | 2.88% (64) |
| V3 quality | Silero, final 30 s | 7.968 s | 8.675 s | 126.3× | 2.75% (61) | 2.30% (51) |

Parentheses give word errors: benchmark normalization has 2,219 reference words;
Whisper normalization has 2,220. Both score against the same pinned
stt-bench-matrix transcript. V3's 30-second window reduces Whisper-normalized
errors by 37% at approximately 10% more combined time. V2 ties with benchmark
normalization and gains two errors with Whisper normalization.

CPU Silero analysis took 0.609–0.616 seconds for the complete recording.
Reading and planning, including that analysis but excluding VAD preparation,
took 0.665–0.707 seconds. The fixed controls took 0.038–0.044 seconds to read and
split. VAD preparation was 0.157 seconds for the first case and 2–3 ms afterward;
ASR preparation reused existing caches and took 0.023–0.266 seconds. These are
observed cached loads, not cold specialization measurements.

Peak client-plus-neural-nofootprint ledgers during ASR were 1.09 GB fixed versus
1.12–1.13 GB with Silero for V2, and 1.28 versus 1.32 GB for V3. This includes
retained PCM chunks, excludes VAD preparation peaks and does not account for
unattributed driver/compiler memory. VAD unloads before ASR.

## Exact policy

Starting at the current chunk boundary, search between 235 and 240 seconds, or
between 210 and 240 seconds. On a 20-ms grid, prefer the lowest-energy 400-ms
window whose mean Silero speech probability is below 0.35. If none qualifies,
use the lowest-energy window in the allowed range. The cut is the window center.
Silero retains recurrent state across the recording and runs on CPU.

Every sample is retained once, including silence. There is no overlap or text
deduplication. Each subsequent search starts from the selected boundary, so
shifts accumulate instead of remaining anchored to the original fixed grid.

| Policy | Interior cuts, seconds from recording start |
|---|---|
| Fixed | 240.00, 480.00, 720.00, 960.00 |
| Final 5 s | 235.08, 470.82, 707.96, 945.14 |
| Final 30 s | 224.30, 435.80, 673.08, 910.84 |

Both models generated identical cut plans. Transcript changes extend beyond
words at the cuts because shifting a chunk also changes its acoustic context.
Recovering omitted passages contributes to V3's improvement; this is not simply
a count of repaired split words.

## Validation and reproduction

All six cases retained all 17,525,122 audio samples, respected the shortening
limits, matched separate-chunk decoding and emitted stable tokens in all three
runs. Word/token timestamps were finite, ordered and within their chunk bounds;
adding chunk offsets preserved recording order. The Release benchmark build and
54 model-free library tests passed. This experiment reused previously qualified
assets; it did not collect new placement traces.

```sh
swift build -c release --product parakeet-coreai-bench -j 2
.build/release/parakeet-coreai-bench \
  --model QUALITY_BUNDLE --audio JFK_FULL_WAV --output RESULT_JSON \
  --chunk-seconds 240 --chunk-policy silero --boundary-search-seconds 30 \
  --vad SILERO_BUNDLE --decoder cpu --batch 4 --encoder-concurrency 4 \
  --runs 3 --profile --chunks CHUNK_PLAN_TXT
```

Use `--boundary-search-seconds 5` for the shorter window. For the control, use
`--chunk-policy fixed` and omit `--vad` and `--boundary-search-seconds`.
Score with `Benchmarks/Granite/score_reference.py` against
`stt-bench-matrix/samples/jfk_rice_16k.txt`.

[Machine-readable results](silero-quality-2026-09-27.json) include individual
times, exact commands, input/model/report hashes, sample boundaries and the
verified raw-evidence archive location. Published model policies remain fixed.
These results support further evaluation of the 30-second policy for V3; they
do not support adding its VAD cost to V2 on this recording.
