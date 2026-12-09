# MOSS multilingual functional checks

Native Release Swift runtime on the 16 GB M3 MacBook Air. Each sample contains
ordinary prose and a second passage with times, years, counts and prices. All
use the same English Kokoro Heart conditioning, seed 42, one lane and phased
execution. These are intelligibility checks through ASR, rather than human
pronunciation scores or qualification of all 31 upstream languages.

## Representative sample

| Language | Recognition check | Finding |
| --- | --- | --- |
| French | Cohere | Essentially the complete source, including numbers; formatting differences. |
| Spanish | Cohere | Essentially the complete source, including numbers. |
| German | Qwen3-ASR | Essentially the complete source, including numbers. |
| Arabic | Qwen3-ASR and Cohere | Main content preserved. Neither reliably recovered the final 12-dollar price. |

The representative harness defaults to these four languages. No separate
language weights or phonemizer were needed; the native prompt uses the upstream
language names. Arabic number faithfulness remains unresolved. Automatic
recognition alone does not distinguish a TTS pronunciation error from an ASR
error, particularly with cross-language voice conditioning.

## Supplemental checks

Mandarin preserved the content and numbers in both recognizers. Japanese was
intelligible, but the recognizers disagreed on its final 1,200-yen price. Checking
the last ten seconds independently did not resolve that discrepancy; a separate
short numeral/kanji control was correctly recognized by Cohere. Qwen also emitted
an extra short response for the 160 ms remainder after its 30-second cut.

Thai's prose, meeting time, year and seat count were recovered by Qwen, while
the final 120-baht price was not recovered reliably. These regional checks are
supplemental, rather than the majority of the representative set. No claim of
general superiority between the recognizers follows from these samples.

## Preparation and resources

The GPU-decoder Qwen attempt stopped at the 20 GiB free-space reserve after
about 457 seconds, before inference. Ending it released roughly 14 GiB of
temporary storage. GPU-option-specific public cache lookups returned no
completed GPU entries. The default ANE-preferred path then prepared in 8.826 s
after prior cache work; the next Japanese pass prepared in 0.457 s. These are
not cold-start timings, and preference does not establish hardware placement.

The later Thai/German/Arabic generation mapped its weights from SMB rather than
the local SSD. Its timing is not a comparable runtime benchmark. Every generated
waveform is finite and non-silent. Long-input budgets in these languages were
not tested.

Original language revision: `cdd3b911b1585e3f2dbc7775ef10f9926f58850a`.
Original codec revision: `3cd226ba2947efa357ef453bcad111b6eafba782`.
Raw inputs, WAVs, transcripts, storage measurements and the consolidated report
are retained in private scratch storage. Model-free tests cover the storage guard; no model
tests run during routine verification.
