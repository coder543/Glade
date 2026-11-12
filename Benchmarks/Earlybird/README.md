# Earlybird streaming qualification

Earlybird is a native optional `GladeEarlybird` backend, with its original packed
weights and either an MLX FP32 encoder or a fused Core AI FP16 encoder. Both use
the MLX FP32 frontend and autoregressive decoder. The complete bundle containing
both encoder options is 32.7 MB; the original packed checkpoint is 16.8 MB.

Measured on an M5 Max MacBook Pro (18 CPU cores, 40 GPU cores, 16 Neural Engine
cores, 64 GiB), macOS 27.2.1, High Power mode. These are active-speech prefixes
beginning at 17 seconds of the JFK speech, delivered every 80 ms without real-time
sleeping. Each cell is the median of three complete passes after a full warmup.
Preparation and JSON writing are excluded; frontend, decoding, word confidence
and final flush are included. All Earlybird rows disable optional post-EOS word
guesses, which are separate from its predictive recognized words.

| Pipeline | 5 s RTFx | 15 s RTFx | 30 s RTFx |
|---|---:|---:|---:|
| Official PyTorch, one CPU thread | 16.35 | 10.94 | 3.96 |
| Glade, MLX GPU, 128 MiB buffer cache | 15.92 | 11.29 | 4.36 |
| Glade, ANE encoder + MLX GPU, 128 MiB buffer cache | 15.36 | 11.44 | 4.84 |
| Earlybird ANE + Nemotron 1.12 s refinement | — | 10.25 | 4.40 |
| Nemotron 160 ms + 1.12 s dual preview | — | 21.47 | 21.48 |
| Nemotron 1.12 s only | — | 116.46 | 114.96 |

The combined Earlybird/Nemotron row runs independent engines on the same audio;
it does not include a UI merge policy. This comparison measures processing cost,
not aligned word latency or accuracy across a representative corpus. Earlybird
does not currently beat the existing Nemotron dual preview in compute cost.

## Matched-endpoint recent-word accuracy

Six ordinary-speech samples end at the same source sample for all three context
lengths. The final five seconds of PCM are byte-identical within each case;
15- and 30-second modes receive only additional **preceding** audio. The opening
list of names is excluded. Only complete reference words starting within those
final five seconds contribute to WER.

| Context supplied | Errors / reference words | Pooled final-five-second WER |
|---|---:|---:|
| 5 seconds | 7 / 76 | 9.21% |
| 15 seconds | 8 / 76 | 10.53% |
| 30 seconds | 6 / 76 | 7.89% |

| Speech endpoint | Scored words | 5 s errors | 15 s errors | 30 s errors |
|---|---:|---:|---:|---:|
| 1:57, “outstrip our collective comprehension” | 6 | 3 | 3 | 1 |
| 5:01, “determined and cannot be deterred” | 14 | 1 | 1 | 1 |
| 7:56, “a new terrifying theater of war” | 13 | 0 | 0 | 0 |
| 10:59, “two lengths of this field” | 14 | 1 | 1 | 1 |
| 13:47, “a large scientific and engineering community” | 11 | 1 | 1 | 1 |
| 17:03, “at this college and university” | 18 | 1 | 2 | 2 |

Thirty seconds saved one error overall relative to five seconds. Most of its
benefit came from the first excerpt; five seconds did better on the last one.
This small same-speaker sample supports trying a five-second preview context,
without establishing a reliable general accuracy difference or testing continuous
window handoff. Word-emission latency is also outside this comparison.

The reference was frozen before Earlybird inference. Source text comes from the
published JFK transcript. Independent Nemotron timings locate the passages;
bounded MFA alignment refines word boundaries. Natural sentence endpoints were
selected near predeclared 2-, 5-, 8-, 11-, 14- and 17-minute anchors, with an
endpoint 50 ms after the last aligned word. Each context runs at the native 80 ms
streaming cadence, then stops at that exact endpoint, without following audio.

Scoring uses Whisper's English normalizer 0.1.15 and a deterministic full-window
word edit alignment. Earlier-context edits are discarded; insertions attach to
the following reference word, including the first scored word, and trailing
insertions count. Pooled WER divides total errors by total reference words.

[tail-wer.json](tail-wer.json) retains individual edits and the 18 AITracker run
IDs. [tail-corpus.json](tail-corpus.json) freezes reference spans, context offsets
and input hashes. The AITracker dataset preserves original inputs, full outputs,
reference preparation and scoring evidence. `score_tail_wer.py` reproduces the
measurement/scoring with a local corpus, bundle and benchmark executable; its
eight model-free tests cover prefix errors, missing tails, repeated words and
insertion boundaries.

## What limits it

The encoder keeps bounded local history, but the decoder checks the entire prior
hypothesis on every update. An early correction can trigger regeneration of much
of the following text. In the 30-second ANE run, a final 70-token hypothesis
required 3,059 visible token emissions/revisions across updates, including 47
updates revising one of the first five tokens. The slowest update took 212 ms,
and the 95th percentile was 78 ms, against an 80 ms delivery cadence. Aggregate
RTFx alone therefore understates possible preview stalls.

At 60 seconds of uninterrupted speech, both the official streaming wrapper and
its offline `transcribe()` API omit a substantial tail; the port agrees. The
81.86-second positional capacity is not an accuracy-qualified utterance length.
A preview integration needs explicit short-utterance endpointing. The public
low-level session rejects oversized input and does not silently roll its learned
position table or invent transcript joins.

## Placement, preparation and memory

Instruments captured 126 fused encoder scopes and 126 contained ANE prediction
intervals: exactly one per scope, with no target GPU intervals inside those
scopes. Frontend and decoder GPU work remains outside them. Total ANE execution
was 12.3 ms across those calls; this establishes execution, not arithmetic
utilization. The first observed fused-encoder preparation plus packed-weight
loading took 0.91 s; subsequent whole-model loads were about 0.14–0.15 s.

With MLX's unmodified buffer-pool policy, the ANE configuration reached about
3.9 GiB sampled process footprint on the 30-second control. A 128 MiB cache
budget in the **harness** reduced this to about 510 MiB, with 146 MiB of active
MLX arrays after the run and a 258 MiB cumulative active-allocation peak. RTFx
changed from 5.03 to 4.84. The library does not modify process-wide MLX memory
policy; an embedding app owns that shared policy. Footprint sampling excludes
unsampled internal peaks and unattributed accelerator service allocations.

## Correctness and evidence

- Native MLX CPU matches every partial token array on the 20-second control:
  250/250 updates. Its timing was excluded from the performance table.
- MLX GPU and fused ANE paths match the official final text in all three measured
  5-, 15- and 30-second passes. Some provisional choices differ with GPU/FP16
  arithmetic.
- On the 60-second diagnostic, final encoder relative RMS error versus the source
  is 0.44% for MLX GPU and 0.51% for ANE. Teacher-forced decoder-logit relative
  RMS error is 0.27% and 0.22%, respectively.
- Delivering the 20-second audio in 347-sample pieces produces the same 250 ANE
  token updates as 1,280-sample delivery. The optional two-word guessing path also
  matches all 63 source hypothesis arrays in a 5-second check.

[results.json](results.json) preserves per-pass rates, summaries, provenance
hashes, numerical comparisons, placement counts and AITracker result IDs. The
69 useful short-utterance measurements are stored in AITracker. Long-window
omission, CPU token parity and numerical/placement evidence are retained in a
separate diagnostic dataset, without advertising incomplete transcripts as
full-coverage throughput results.

See [the model authoring and API guide](../../Models/Earlybird/README.md).
Phone performance and application integration have not been qualified here.
