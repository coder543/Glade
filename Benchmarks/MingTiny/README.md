# Ming 3.0 TTS Tiny on the M3 MacBook Air

Measured on the 16 GB M3 MacBook Air with the complete ordinary-text pipeline.
The shared input is “Sunlight pours through the trees. A gentle breeze moves
across the clearing. Welcome to Glade.” The voice is the upstream `US_James`
preset, seed 1234. This is a short-utterance qualification, not a long-form test.

The language backbone uses mapped 4-bit routed-expert weights, BF16 dense
weights and FP32 recurrent state through MLX on the GPU. Core AI runs the
audio aggregation, flow network and waveform decoder; Swift implements the
ten-step flow sampler. The default
phased policy releases language weights before waveform decoding.

| Measured pass | Generated audio | Generation time | RTFx |
| --- | ---: | ---: | ---: |
| 1 | 6.72 s | 14.895 s | 0.451× |
| 2 | 6.72 s | 18.717 s | 0.359× |
| 3 | 6.72 s | 13.535 s | 0.497× |
| Median | 6.72 s | 14.895 s | **0.451×** |

Initial preparation and a same-text warmup are excluded. Recurring phase loads
are included. Each pass stopped normally and produced the same waveform bytes.
For the median pass, language prefill took 1.684 s, language decoding 6.643 s,
flow sampling 5.929 s, and aggregation 0.246 s. Waveform-decoder graph calls
totaled 0.111 s and inverse-FFT reconstruction took 0.023 s.

A separate Instruments capture confirmed GPU execution during language
prefill/decoding and ANE execution for all 840 flow calls, 83 aggregator calls
and 22 waveform-decoder calls. No GPU intervals appeared inside those audio
graph scopes. The capture's timings are excluded from the throughput table.
GPU intervals identify the process; the exported ANE intervals do not, so
their attribution uses exact call counts and temporal containment.
This does not measure arithmetic or bandwidth utilization.

Memory accounting needs care with mapped GPU weights. The language weight
file is 5,764,546,560 bytes. MLX reported up to 5.89 GB of active allocations
and 0.86 GB of cached allocations; these are independently sampled peaks and
are not a measured combined peak. The process physical-footprint plus
non-footprint Neural Engine ledger peaked at 1.425 GB. That ledger is **not
the complete memory requirement** of the mapped GPU model. Retained reports
keep these separate counters rather than summing overlapping views.

Cohere Transcribe recovered all 15 source words from the native output,
ignoring case and punctuation. The original BF16 implementation also matched;
the original implementation using the exact packed W4 weights produced one
extra recognized word. This is a coherence check on one passage, not a
perceptual-quality ranking or evidence that quantization improves speech.

Separate CLI checks recovered the intended English, Chinese and German text
using the included Reader B reference. Reader B is the default reference in
the demo and CLI; the throughput table above uses the native `US_James` preset.
The final runtime also reproduced that preset's benchmark waveform byte for
byte after separating the reference and flow random-number streams.

Reference choice can materially affect output. One German sentence with the
English Kokoro Heart sample stopped after 1.04 seconds and produced unrelated
words in both Glade and the original BF16 implementation. The same sentence
worked with Reader B, which is also an English reference. A second German
sentence worked in both implementations with a German reference. These checks
do not establish a same-language restriction, nor qualify every voice/language
combination. Their generation timings are not included in the throughput table.

Numerical qualification uses original task/tokenizer fixtures, speaker
features/network outputs, recurrent-attention states, flow sampling,
reference-audio conditioning and codec outputs. Original-code controls with
the exact packed expert weights separate quantization from porting differences.
Their remaining final-condition RMS differences were 3.31–12.42% across the
retained language steps and prefill partitions. Discrete expert choices can
amplify small arithmetic differences. These internal errors are not audio
quality scores.

The source checkpoint is `inclusionAI/Ming-3.0-tts-tiny` revision
`b170071302cb0b06435ea784787b119f40a08be8`; source implementation revision is
`e999c39fa676722aaa9ea29b5aa19a90525b271f`. Original reports, waveforms,
build/source fingerprints, numerical controls and placement exports are
retained under `/Volumes/aiscratch/glade-ming-tiny-2026-10-20/`.

`analyze_placement.py` validates measured call counts before attributing hardware
intervals. Its model-free tests cover incomplete/nested scopes and missing or
unexpected calls. Reference-conditioned traces need explicit prompt graph
counts before they can use this analyzer; the qualified capture uses a native
preset.
