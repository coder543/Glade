# Word and speaker boundary qualification

Measured September 27, 2026, on an M3 MacBook Air with 16 GB RAM and macOS 27.
These are independent human-boundary checks, separate from agreement with the
upstream implementations. Recording identities, transcripts, audio and individual
recording results remain in private evidence, outside this repository. This is
an English read-speech diagnostic, not broad multilingual or meeting qualification.

**Decision:** Nemotron's current token frames are faithful emission coordinates,
but should not be advertised as precise acoustic word boundaries. The diarizer
does not share their late bias. Qwen3 ForcedAligner supplies a more accurate
independent alignment pass. The source comparison below is complemented by a
qualified short-input Core AI implementation described later in this report.
No empirical timing offset is applied to the streaming recognizers or diarizer.

## Word boundaries on identical audio

Five bounded excerpts total **272.7 seconds**, with **792 human-annotated words**.
Every system processes the identical PCM. Nemotron uses its persistent 1.12-second
streaming configuration; Parakeet uses fixed 15-second chunks; Qwen aligns each
approximately 55-second excerpt with its supplied reference transcript.

The table uses the **704 reference words correctly recognized by every ASR
system**, so each boundary comparison covers the same reference positions.
Punctuation/case normalization precedes lexical edit alignment. These statistics
are conditional on a correct lexical match; an ASR omission or substitution
cannot acquire a trustworthy timestamp by matching a different recognizer's text.

| System | Median absolute start error | Median absolute end error | 95th-percentile start error | 95th-percentile end error |
| --- | ---: | ---: | ---: | ---: |
| Nemotron English, native emission spans | 167.7 ms | 139.1 ms | 442.4 ms | 506.1 ms |
| Nemotron 3.5 multilingual, native emission spans | 267.2 ms | 188.1 ms | 465.2 ms | 470.5 ms |
| Parakeet V3 Fast, native TDT spans | 63.4 ms | 62.6 ms | 207.6 ms | 221.6 ms |
| Qwen3 ForcedAligner, FP16 reference | **23.3 ms** | **25.3 ms** | **70.9 ms** | **76.1 ms** |

English Nemotron matches 773/792 reference words, multilingual 762/792, and
Parakeet 722/792. Qwen receives the reference words rather than recognizing them;
its 792/792 coverage is **not an ASR accuracy result**. Artificial utterance joins
and this small sample should not be used to rank general transcription quality.

All **1,584 Qwen boundaries are identical between FP16 and FP32**. Nine words
have zero-duration spans, which must be accounted for before integration. The
model's timestamp class interval is 80 ms; a 23 ms median error does not imply a
23 ms timestamp grid. On the native streaming outputs, two English and four
multilingual word ends exceed the valid final audio duration because of the last
padded emission frame. Any future emission-span API must clamp this tail.

The broader native-only check covers five approximately five-minute inputs,
**25.1 minutes / 4,048 reference words**. On 3,550 common lexical matches, median
absolute start/end errors are 163.7/140.4 ms for English Nemotron,
273.9/178.2 ms for multilingual, and 64.0/62.7 ms for Parakeet. Qwen was not run
on those complete inputs. The shorter excerpts are subsets of these recordings,
not a second independent test set.

### Same-audio reference speed

| Implementation | Processing 272.7 s of audio | RTFx |
| --- | ---: | ---: |
| Parakeet V3 Fast, Core AI W8A16, ANE preference | 1.869 s | 145.9× |
| Qwen3 ForcedAligner, Core AI W8A16 | **1.808 s** | **150.8×** |
| Qwen3 ForcedAligner, official Transformers FP16, MPS GPU | 6.757 s | 40.4× |
| Qwen3 ForcedAligner, official Transformers FP32, MPS GPU | 11.406 s | 23.9× |

Parakeet is the sum of per-input medians from three warm Release runs, with
nominal thermal state throughout. Encoder concurrency is four, decoder batch
size 128, and outputs/features are reused. The longer native-only boundary
check used decoder batch size 32. The Core AI aligner uses three-run warm
medians. The original Qwen reference uses SDPA, one warmup and one measured
pass per input, and synchronization around each measurement. Its speed therefore
has less repeat coverage. Both measurements include feature extraction, model
execution and word/timestamp construction, excluding loading and audio-file
decoding. Parakeet also excludes chunk planning. No real-time pauses are used.

The FP16 Qwen reference takes **3.6 times** Parakeet's processing time here.
The Core AI aligner is **3.7 times** faster than that FP16 source implementation
on these inputs. No phone timing is available for the aligner.

## Why Nemotron's frames are insufficient

The upstream [NeMo RNNT timestamp implementation](https://github.com/NVIDIA-NeMo/Speech/blob/main/nemo/collections/asr/parts/submodules/rnnt_decoding.py)
assigns a token emitted at frame `s` the interval `[s, s + 1]`. Grouping
SentencePiece tokens into a word takes its first start and last end. For these
models, one encoder frame is 80 ms. This is an emission span, not a learned
word-onset/duration prediction. It can begin after much of the word was spoken.

On the existing full Moon-speech source comparison, 97.55% of 4,404 matched
English tokens and 97.70% of 5,520 matched multilingual tokens have exactly the
same frame as the independent original-checkpoint FP32 implementation. Median
and 95th-percentile absolute frame differences are zero for both. Thus the
observed delay is predominantly upstream emission behavior, rather than a
constant Core AI frame-index error. Agreement is not bit-exact for every token.

The library currently exposes `tokenFrames`. Lexeme's Core AI live driver
consumes text, without exposing those frames as final word alignments. Retain
that distinction until an alignment method is independently qualified. A single
global subtraction cannot recover variable word extents, and these measurements
do not establish timing quality in the multilingual model's other languages.

## Nemotron 3 Diarization boundaries

A separate controlled **86.6-second**, four-speaker fixture contains 24 complete
utterances and 211 annotated words, with known speaker order and varied inserted
gaps. Complete utterances retain their original edge silence. There is no speech
overlap. Reference speech regions run from the first annotated word onset to the
last word end; breathing or annotation conventions can affect this comparison.

Both profiles produce 10 ms speaker-activity frames. Slot identity is matched
once across the recording using maximum total overlap. Boundary errors are
measured only for overlapping, correctly mapped activity with an endpoint within
750 ms. Misses and fragmentation are reported separately; this is **not DER**.

| Profile | Matched starts / ends, out of 24 each | Median signed start error | Median signed end error | Median absolute start / end error |
| --- | ---: | ---: | ---: | ---: |
| fast32 | 21 / 21 | **−45.3 ms** | **+38.6 ms** | 45.3 / 52.1 ms |
| fast128 | 22 / 22 | **−44.1 ms** | **+43.0 ms** | 44.1 / 51.8 ms |

Negative means early; positive means late. The matched speech regions are
slightly wider than the reference word extents, **not delayed like RNNT words**.
The 95th-percentile absolute errors are approximately 68 ms at starts and
108 ms at ends. There are six unmatched boundaries for fast32 and four for
fast128, so the small conditional errors do not imply every turn is correct.

Lexeme applies a strict probability threshold above 0.5 and discards activity
segments shorter than 200 ms. It does not shift surviving boundaries. This
filter removes 13 short fragments in fast128 and none in fast32; all retained
matched boundary statistics are unchanged. Warmup and measured probability
arrays are identical for each profile.

On **this same audio**, the 199 words correctly matched by both Nemotron ASR
models have median signed start errors of **+197.9 ms** (English) and
**+299.9 ms** (multilingual). This directly contradicts a shared late timing
offset between the recognizers and diarizer. Do not add a compensating diarizer
shift. A combined word-to-speaker assignment still needs realistic meeting
testing, especially around overlapping speech and missed/short turns.

The live profiles need approximately 2.88 seconds (fast32) or 10.56 seconds
(fast128) of audio for an initial update including lookahead. That availability
latency is separate from the acoustic coordinate attached to an emitted frame.

## Alignment choices for Granite 4.1 and Cohere

[Qwen3 ForcedAligner](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B-hf)
predicts timestamps for supplied text without generating another transcript.
The [technical report](https://arxiv.org/html/2601.21337v2) compares it favorably
with MFA, NFA and other alignment baselines; this is developer-reported evidence,
not proof of a universally best aligner. The checkpoint contains about 918
million parameters including its components, despite the 0.6B name.

The specialized W8A16 Core AI implementation aligns these five English clips
at **151× real time**, with median boundary errors of **23.3 ms / 25.2 ms**.
Of 1,584 boundaries, 1,579 agree exactly with the original FP16 source; the
remaining five differ by 80 ms. All 72 measured graph calls in a separate short
input trace contain ANE predictions, with no GPU intervals. See the
[aggregate native qualification](qwen-coreai-2026-09-27.json) for scope.
Long-context execution is qualified separately from this short-input result.

Both Granite 4.1 NAR and Cohere use this independent alignment pass when callers
request word timings. Their original transcripts remain authoritative. Re-running
Parakeet produces its own transcript and cannot reliably time a word it omitted
or replaced. Granite's editor-slot positions are not acoustic timestamps.

Qwen advertises 11 languages and up to five minutes per input. Its network does
not require a language-conditioning token, so the advertised list is not a
fundamental input restriction. A small Dutch probe outside that list produced
broadly sensible spans for five of six sentences, with one poor example in both
the original model and the Core AI port. This was a sentence-boundary screening,
not a qualification against human word boundaries. Outside qualified coverage,
callers retain native timings if available and otherwise receive best-effort
Qwen alignment. Broader multilingual timing, inaccurate supplied transcripts and
realistic overlapping meeting speech still need independent evaluation.

## Reproducing the scoring

[qualification-2026-09-27.json](qualification-2026-09-27.json) preserves aggregate
metrics, model/runtime identities and scope. Detailed provenance and per-input
evidence stay outside the repo. Exact revisions identify the measurements;
they are not model pins for client downloads.

`score_timestamps.py` consumes a private JSON list of cases. Each case has
`reference: [{text, start, end}, ...]` and
`predictions: {system: [{text, start, end}, ...]}` with times in seconds. It
reports lexical coverage and errors on each system's own matched words and on
the intersection of matches shared by every system. It requires NumPy and
RapidFuzz. No recording labels or transcript text appear in its output.

```sh
python score_timestamps.py --input /private/cases.json --output /private/scores.json
```

`score_speaker_boundaries.py` consumes private reference `turns` with integer
`speaker`, `start` and `end`, plus time-major little-endian FP32 probabilities
with eight slots per 10 ms frame. It requires NumPy, SciPy and RapidFuzz. It
reports raw and 200 ms-filtered boundaries, including unmatched counts.

```sh
python score_speaker_boundaries.py --reference /private/turns.json \
  --probabilities /private/probabilities.f32 --output /private/boundaries.json
```
