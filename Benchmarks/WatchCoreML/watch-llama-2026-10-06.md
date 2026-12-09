# Small GGUF experiment on Apple Watch

The initial experiment uses
[LFM2.5-230M-QAD-Q4_0.gguf](https://huggingface.co/LiquidAI/LFM2.5-230M-GGUF/blob/main/LFM2.5-230M-QAD-Q4_0.gguf)
through the sibling SwiftLlamaCPP package. The 149 MB file's local SHA-256 matches
the Hub digest: `e75f83268de11b2a1bcfab5f3b5c5c0c97569ddbbc0990aad88437e45b8ba292`.
The native source pin is `4ceb1719101f32637b841206c172f3f058ffc182`.

The Watch device and simulator slices link CPU and Accelerate backends, with
Metal disabled. Native subprocess support is disabled because watchOS forbids
the upstream helper's process-spawning APIs. The Watch CPU memory query uses
public `sysctlbyname("hw.memsize")`; the SDK does not expose `_SC_PHYS_PAGES`.
No private API or Neural Engine backend was added to llama.cpp.

The physical target is Apple Watch Ultra 4 on watchOS 27.0.1. The Release
benchmark completed in uninterrupted foreground on October 6, 2026, using two
CPU threads. The GGUF and benchmark app were installed without removing other
models or app data. Thermal state was nominal before and after the run.

## Measured performance

Each synthetic workload had one warmup and three measured fresh-context
repetitions. These are median phase timings; context allocation, model loading
and sampling are outside these timers. Decode starts after one prefill token,
so these decode rates do not represent a long, populated context.

| Phase | Tokens | Median time | Median tok/s |
| --- | ---: | ---: | ---: |
| Prefill | 128 | 0.329 s | 389.1 |
| Prefill | 512 | 1.409 s | 363.3 |
| Prefill | 1,024 | 2.974 s | 344.4 |
| Decode | 10 | 0.122 s | 81.8 |
| Decode | 64 | 0.818 s | 78.3 |

Initial benchmark load took **0.753 seconds**, with the GGUF already present on
the Watch. Peak process physical footprint was **209.5 MiB (219.7 MB)**. The
50 ms sampler observed 209.5 MiB and the process lifetime peak ledger confirmed
the same rounded value. All neural-memory ledgers were zero, consistent with
the CPU-only backend. This is process footprint rather than total allocated
address space or a claim that every mapped weight page remained resident.

## Title checks

These used the model's chat template and greedy generation, capped at ten
tokens. They are individual functional checks, not a title-quality benchmark.
The first latency includes a fresh LlamaSession load and context setup; later
checks reset the existing session without reloading the model.

| Note topic | Unedited output | Generated tokens | End-to-end time |
| --- | --- | ---: | ---: |
| Release schedule and retry tests | Note Title: Test Retry Handling | 8 | 0.801 s |
| Kyoto travel plans | Note Title: Kyoto Visit | 5 | 0.350 s |
| “We choose to go to the Moon” | Note Title: Moon Go to the Moon | 8 | 0.412 s |

Title prompt processing measured 331–360 tok/s over 83–94 prompt tokens;
generation measured 71–79 tok/s. Speed is sufficient for this short task, but
the outputs added an unwanted prefix despite the instruction and the Moon
title was awkward. Broader title quality remains unqualified; the structured
follow-up below also exercises the beginning of a real long transcript.

## Harness

The benchmark uses a 2,048-token context, F16 KV and disabled speculation:

- Prefill: 128, 512 and 1,024 tokens, one warmup then three fresh-context timings
  per workload. Context allocation is outside the phase timer.
- Decode: 10 and 64 fixed single-token evaluations after one prefill token,
  one warmup then three timings. Sampling and early EOS are excluded.
- Titles: three short synthetic/public-source note fixtures, actual chat
  template and greedy sampling, capped at ten generated tokens. Complete title
  latency and phase timing are recorded separately.
- App and neural memory ledgers are sampled every 50 ms. Load time, CPU thread
  count, thermal state and scene lifecycle are recorded. An interrupted
  foreground run is rejected rather than reported as a qualified benchmark.

Use the instructions in [the device harness README](../Device/README.md#watch-gguf-experiment).
The raw model, logs and completed JSON report are in private scratch storage, outside Git,
under `sttcoreai-work/experiments/watch-llama-2026-10-06/`.
## Structured title follow-up

The selected Watch title model is
[LFM2.5-350M-QAD-Q4_0.gguf](https://huggingface.co/LiquidAI/LFM2.5-350M-GGUF/blob/main/LFM2.5-350M-QAD-Q4_0.gguf),
a 219 MB file with SHA-256
`3d10b6ab8fc91a919534b9558e266255aca0bbc7f6d015963599aa9e74e05b1d`.
An uninterrupted Release run on the same Watch, with a 2,048-token context,
measured the following medians:

| Phase | Tokens | Time | tok/s |
| --- | ---: | ---: | ---: |
| Prefill | 128 | 0.567 s | 225.6 |
| Prefill | 512 | 2.404 s | 213.0 |
| Prefill | 1,024 | 4.951 s | 206.8 |
| Decode | 10 | 0.178 s | 56.2 |
| Decode | 64 | 1.165 s | 54.9 |

Load took 1.145 seconds; peak process physical footprint was 290.0 MiB,
with zero neural-memory ledger usage. Sampling used Liquid's temperature 0.1,
top-k 50 and repetition penalty 1.05. All three short fixtures completed a
validated `set_note_title` call: “Release Schedule Review” (1.688 s),
“Kyoto April Trip” (1.183 s) and “Hard Goals” (1.192 s). The first latency
includes model/session loading; subsequent checks retain the loaded weights.
The similarly structured 230M run passed two of three short fixtures; its
third title copied a 108-character sentence and was rejected by the app.
This is a small functional sample, not a general title-quality comparison.

LexemeWatch now has a separate optional title-model download and runs titling
after its speech models unload. It allocates a 1,024-token context, counts the
complete tool-bearing prompt before inference and preserves manual titles.
It starts directly with the required tool envelope and reserves 64 output
tokens for the complete call. Failures retain the finished transcript and
opening-words title.

The final system instruction is: “You create concise titles for notes. Call
set_note_title with a short noun phrase describing the main topic.” The user message is `Note:`
followed by the bounded opening transcript. The single tool argument is
`title`, a string; application validation enforces one completed call and
a nonempty title of at most 80 characters.

The native required-call parser originally allowed unbounded ordinary text
before the tool envelope, even with required tool choice. A pinned patch
removes that path for direct required calls. An optional preamble experiment used
llama.cpp's budget sampler to force the envelope at the limit or an early
end-of-response, then applies the existing tool grammar. An explicit Mac
integration check asking for a long explanation observed exactly 1 and 50
ordinary content tokens at the corresponding limits, followed by valid calls.

On the M3 Mac, matched 785-token prefixes of the public “We choose to go to
the Moon” transcript (908 full prompt tokens) produced “Progress and Change”
in 2.88 seconds with direct calling and “Progress Through Knowledge” in
3.12 seconds with the 50-token allowance. Each uses a fresh production title
provider/session. These are single functional measurements, not medians or
Watch timings. The smaller context's Watch results are recorded separately
in the next section.

## 1,024-token Watch comparison and final local checks

The revised Watch run completed in 60.25 seconds, with nominal thermals and
uninterrupted foreground. Load took 0.775 seconds; peak process physical
footprint was **276.7 MiB**. Neural-memory ledgers remained zero. Median prefill
was 220.8 / 217.2 / 210.5 tok/s at 128 / 512 / 960 tokens; fixed-count decode
was 55.6 / 55.2 tok/s at 10 / 64 tokens.

Using the earlier 3–6-word/do-not-copy instruction, six of eight title checks
passed. Both approaches copied an 83-character sentence from the short Moon
excerpt; validation rejected it. Both produced valid titles for the long
785-token opening transcript, with a 908-token full prompt: direct calling
returned “Progress and Change” in 5.105 seconds, while the preamble option
returned “Progress Through Knowledge” in 5.070 seconds. The latter's only
plain text was that same title in quotation marks. This does not demonstrate
a useful planning step or a speed advantage. The native phase timings showed
an extra 160 ms of generation for the repeated title, alongside normal
prefill variation. The first short title in the run includes loading;
subsequent requests retain the loaded weights.

The final implementation removes the preamble option and uses the noun-phrase
instruction above. Local production-harness checks passed all five inputs:
the long Moon-speech prefix, release planning, Kyoto travel, the short Moon
excerpt and garden maintenance. Outputs were “Progress and Change”,
“Release Schedule Review”, “Kyoto Trip”, “Moon Decade Goal” and
“Garden Tomatoes Wilting”. The long input now fits 838 transcript tokens /
958 full prompt tokens with the same 1,024-token allocation and 64-token call
reserve. These are functional checks, not broad quality statistics. Prompt
experiments run locally with the same GGUF and patched grammar; the final
prompt is now qualified on the Watch in the separate
[final-processing memory check](watch-final-memory-2026-10-06.md), with four
passing title inputs and the smaller prefill batch.
