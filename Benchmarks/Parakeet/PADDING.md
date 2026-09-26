# Parakeet quality input-shape experiment

M3 MacBook Air, 16 GB, macOS 27 build 26A428, September 26, 2026.
Measured final source assets have authoring debug locations removed, unchanged
operation statistics/signatures, and normal thermal state during timed runs.

| Original published bundle | 20s transcription median | 20s RTFx | 1,095.32s transcription median | Full RTFx |
| --- | ---: | ---: | ---: | ---: |
| Fast, 192 positions, fixed 15s chunks | 0.149917 s | 133.4× | 1.875650 s | 584.0× |
| Quality, 3,776 positions, fixed 300s chunks | 1.336350 s | 15.0× | 7.044387 s | 155.5× |

Transcription includes frontend, encoder and decoder after preparation/warmup;
file reading and chunk planning are excluded. The short fast median uses five
runs; other medians use three. Full-file token IDs exactly reproduce the prior
winners in all chunks, with Whisper-normalized WER 79/2,220 and 44/2,220.

The quality graph is 8.91 times slower on the short clip, but this comparison
also changes attention implementation and decoder placement. Fast uses Fourier
attention and the batched FP16 ANE decoder; quality uses sinusoidal attention
and the FP32 CPU decoder. The same-quality shared-shape experiments below
isolate padding without changing those other choices.

The 20s clip has about 250 valid encoder positions. The five-minute capacity
allocates 3,776, so masking is not evidence that padded matrix work is skipped.
The additional shared-shape experiment measures warm short/long performance,
first preparation, cached preparation, source size, and peak attributed memory.
First-use timings must state cache history; invalidating the public Core AI cache
does not prove that all underlying ANE caches are cold.

The original published quality release's first benchmark preparation took
607.479 s (607.157 s in its encoder); its next process prepared in 0.0367 s.
Fast's first preparation took 32.991 s and its next process took 0.0596 s.
These are observed cache states, not a randomized cold-start comparison.

Fresh-process cached CLI wall time on the 20s fast bundle was 0.209959 s median
(three runs), including preparation, file decode, chunk planning, inference and
JSON output. Its first CLI process took 35.125 s. The quality CLI's cached
median was 1.416875 s (14.1× real time), versus 0.209959 s (95.3×) for fast:
quality was 6.75 times slower in this complete-process scope. The first quality
CLI process took 642.301 s; that is reported separately from cached operation.


## Shared 256/3,776-position quality result

Both functions share the same learned weights and preserve complete attention
within each chunk. The short shape reduces the 20-second speech excerpt from
**1.336 s to 0.0798 s** (16.75×), reaching **250.7× real time**. The full
18-minute 15-second “We choose to go to the Moon” recording takes **6.986 s**,
versus 7.044 s with the single long shape. Every output token matches the
single-shape quality bundle, on both inputs and all three timed repetitions.
All runs report normal thermal state.

Source assets grow by **1,837,373 bytes (about 1.84 MB, 0.27%)**. Encoder
weights are shared, not duplicated. First observed preparation grows from
**607.48 s to 694.80 s** (+87.32 s, 14.4%). The two-shape run spends 659.80 s
constructing the encoder model and 34.96 s constructing the subsampler; loading
the already-specialized named functions then takes milliseconds. This supports
an up-front cost for the added shape, but the two launches are not a randomized,
guaranteed-cold compiler comparison. A subsequent process prepares in **0.0364 s**.

The simultaneous client-plus-neural-nofootprint peak is about **1.043 GB** for
the short run and **1.126 GB** for the full run, versus approximately 0.996 GB
and 1.113 GB for the single long shape. These public attribution counters exclude
unattributed system/compiler memory; they are not total physical-memory demand.

Raw reports and exact operation-level preparation times are retained in
`quality-shapes-2026-09-26.json`. This two-shape experiment is not the shipping
choice; the requested one-/three-/five-minute capacities below supersede it.

## One-, three- and five-minute capacities

The V2 quality bundle with 768/2,272/3,776 encoder positions processes the
20-second clip in **0.1743 s (114.7×)** and the full speech in **6.962 s (157.3×)**.
All tokens match the original single-shape quality bundle in three repetitions
of each input, with normal thermal state. The smaller shape makes the short
clip **7.67× faster**; the full recording retains the same five-minute contexts.
Source size grows by approximately **14 MB (2%)**, rather than duplicating the
learned weights for each shape.

First observed preparation takes **1,015.077 s (16 min 55 s)**: 949.072 s in the
encoder and 66.004 s in the subsampler. This is 407.6 s longer than the earlier
single-shape observation, with the same cache-state caveat above. The next
process prepares in **0.0382 s**. A twenty-second input exercises the first
capacity and the full speech exercises the largest; a separate three-minute
fixture qualifies the middle function before publication.

Word alignments are retained through this run: 2,220 words and 4,359 tokens
across four chunks. They are ordered, bounded by each chunk, text-preserving,
and identical across the three repetitions. This verifies timestamp transport,
not human-annotated boundary accuracy.
