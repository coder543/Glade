# Pocket TTS on M3

October 8, 2026; M3 MacBook Air, 16 GB, macOS 27.0.1 (26A434), Swift 6.4
Release. Specialized implementation and original-author control; no FluidAudio
source was used to develop Pocket. The selected conversion is distributed for Glade.
Current multilingual/common-session qualification is in [the October 9 report](Multilingual-2026-10-09.md).
The measurements below record the October 8 optimization controls.

## Complete-text synthesis

The input is the complete 2,201-word “We choose to go to the Moon” reference
from stt-bench-matrix commit `454f8edb6bf69b9c6630bafadda1da0c0a919614`.
RTFx uses **generated audio duration**, rather than the original 18-minute
recording. All runs use alba, temperature 0.3, one-step LSD, original sentence
chunking/EOS conventions, and all 90 text chunks. Tokenization and prepared
chunk tokens match the original source exactly in model-free tests.

| Implementation | Generated audio | Warm synthesis | RTFx |
| --- | ---: | ---: | ---: |
| **Core AI, W8 language / FP16 codec, tuned host** | **10 min 39 s** | **26.48 s** | **24.1×** |
| Core AI, FP16 language / codec with FP32 ELU | 10 min 39 s | 46.67 s | 13.7× |
| Core AI, W8 language / codec with FP32 ELU | 10 min 39 s | 36.41 s | 17.6× |
| Same W8 graph with GPU language / ANE codec | 10 min 40 s | 62.34 s | 10.3× |
| GPU Linear/SDPA W8 language / ANE codec | 10 min 40 s | 84.48 s | 7.6× |
| Kyutai original PyTorch CPU, one thread | 10 min 37 s | 78.30 s | 8.1× |

The selected layout also measured **27.24 s (23.5×)** before fixed mask/frequency
reuse. That output and the final 26.48-second run are byte-identical. A complete
Instruments pass measured **27.29 s (23.4×)**; traced timing is not substituted
for the untraced control. The prototype is about 3× faster than this original
CPU control. Duration differences arise from backend rounding and different
Gaussian PRNG sequences, not dropped input.

Both GPU controls keep the codec on ANE and move language prefill/decoding to
GPU. The second uses a GPU-specific linear/SDPA representation, with native
FP32 Transformer normalization and FP16 interfaces/flow normalization. Neither
improves this M3's serial decoding. These results do not establish behavior on
newer GPUs with matrix accelerators or batched independent-utterance decoding.

Warm synthesis includes text preparation, tokenization, all autoregressive
calls, codec work, noise, projection and host cache updates. Model loading,
the initial warmup and WAV writing are separate. The original runtime retains
its native decoder worker and batching. Long results are complete passes,
rather than estimates from the short sentence.

The standard 13-word sentence generates 3.84 seconds of audio in **174.6 ms
(22.0×)**, a five-run warm median. The original CPU control generates 3.92 seconds
in **501.4 ms (7.8×)**. Cached preparation for the selected sentence run is
0.385 seconds. Short-input timing does not replace the complete-text result.

## Time, bandwidth and copies

The selected untraced pass spends:

| Work | Time | Share |
| --- | ---: | ---: |
| Language decode: 8,082 calls | 19.96 s | 75.4% |
| Codec, including all short tails | 4.13 s | 15.6% |
| Text prefill: 157 calls | 0.45 s | 1.7% |
| Host work outside graph calls | 1.93 s | 7.3% |

Host cache appends and codec updates are included in the last row and take
**0.097 seconds** together. Earlier scalar-copy implementations took roughly
1.8 seconds. All 16,478 language cache updates retain their allocation's pointer:
there are no observed whole-cache host copy-on-write reallocations.

The language matrices contain approximately **84.44 million weights** and do
roughly **169 million weight multiply/add operations per latent**. The full KV
input is 12.58 MB; only 24.58 KB of new language KV is returned/appended per step.
The full trace measures an average 1.833 ms inside ANE predictions and a median
1.761 ms, versus a median 2.453 ms for the surrounding graph scope. Thus dispatch,
synchronization and framework work remain significant even after host copies
are reduced. This gap does not identify one specific transfer or runtime call.

Assuming each step fetches its W8 weights once gives an equivalent **46 GB/s**
from mean ANE prediction time. Adding one full KV read raises that estimate to
about **53 GB/s**, compared with Apple's [100 GB/s chip-wide M3 specification](https://support.apple.com/en-us/118551).
These are traffic models, **not measured memory-controller utilization**. Weight
packing, SRAM reuse, compiler padding/copies, other traffic and actual ANE
bandwidth are not exposed. They do not establish saturation.

Weight arithmetic is roughly **0.067 TFLOP/s** over the decode calls and
**0.092 TFLOP/s** over their aggregate ANE intervals; attention/elementwise work
is additional. Against the provisional 18.6-TFLOP/s reference this is well below
1% useful compute efficiency, not hardware occupancy. Low arithmetic intensity
and serial single-position inference are consistent with that result. INT8's
improvement supports sensitivity to parameter traffic; it does not establish
doubled integer ALU throughput.

Independent-utterance batched language decoding remains a possible way to reuse
weights across more positions. It was not used in these results. Codec batching
already preserves sequential state and is fully qualified.

## Size, memory and preparation

The selected download is **117.5 MB**, versus **201.8 MB** for the FP16 control.
These include both shared-weight graph packages, tokenizer, embeddings, alba
prefix caches, metadata and licenses, and exclude qualification fixtures.

After clearing only this bundle's entries with the public cache API,
preparation measured **11.03 seconds**. The initial observed codec preparation
was 5.06 seconds; the initial W8 language preparation was 5.97 seconds. These
controls do not prove pristine underlying ANE/compiler caches. Cached process
loading has been around 0.3 seconds.

The selected full run sampled **524 MiB** simultaneous client physical footprint
plus neural no-footprint accounting during synthesis, excluding WAV writing;
preparation is reported separately. The client stores the full output PCM,
approximately 61 MB. External compiler-process allocations are excluded.
Kyutai's control reported 1.29 GB peak RSS including initialization; RSS is a
different accounting scope, so it is not presented as an equivalent memory
ratio. No Watch or iPhone result is claimed.

## Numerical, coverage and placement qualification

- FP32 rewrites match source prefill/decode/codec fixtures below `3e-6` relative
  RMS. Unigram token IDs and source chunking pass 17 synthetic cases and the
  complete Moon transcript, without model inference in unit tests.
- Across 64 teacher-forced real latents, accumulating each runtime's own KV
  history, W8 language predictions have about **2.0% aggregate latent RMS** error
  relative to source FP32. This is not free-running waveform equivalence.
- Streamed codec predictions preserve all **61,440 samples** across batches
  1/2/4/8, including the 250-position attention-window boundary. Source waveform
  RMS differences are **0.32–0.34%**; the source's own batching difference is
  below `1e-6`.
- Cohere round-trip normalized error is **1.31%** for the selected output,
  **1.26%** for the earlier FP16 and W8 controls, and **1.13%** for Kyutai's
  original output. The GPU SDPA control scores **1.62%**. These check coherent full-text coverage, include ASR errors,
  and do not rank perceptual quality or establish MOS. Recognizer revision:
  `fe70d0d31095b1c02bd6c41a151be854948caa8d`.
- The complete selected pass has **9,325 graph scopes**, each containing exactly
  one ANE prediction and **zero target-process GPU intervals**. All six
  entrypoints, including batches 1/2/4 for codec tails, are covered. Hardware
  intervals establish placement, not ALU or bandwidth occupancy.
- With FP32 ELU retained, the 120 batch-eight codec calls in a short trace
  executed on GPU despite ANE preference. Removing those casts made the codec
  an ANE graph, with source waveform precision retained.
- The GPU language control is hardware-qualified separately: 245 decoder and
  five prefill scopes contain GPU intervals and no ANE predictions; codec
  scopes remain on ANE. The same checks pass for the GPU Linear/SDPA variant.

The headwise language attention alternative prepared successfully, then
aborted at the first ANE inference (`MPSGraph`, code -19). Original transposed
convolution lowering produced roughly 10% waveform error on ANE-preferred
execution, while GPU controls agreed closely. Exact phase-convolution rewrites
fixed the discrepancy. CPU-only Core AI fixture outputs for an early graph were
incorrect and were rejected; no CPU Core AI speed number is published.

## Reproduce

See [model export/provenance](../../Models/Pocket/README.md) for exact revisions.

```sh
swift build -c release --product pocket-coreai-bench
.build/release/pocket-coreai-bench --model /path/to/bundle \
  --text-file /path/to/reference.txt --output /path/to/result.json --runs 1
python Benchmarks/Pocket/probe.py --model /path/to/bundle \
  --output /path/to/probe.json
python Benchmarks/Pocket/trace.py --binary .build/release/pocket-coreai-bench \
  --model /path/to/bundle --text-file /path/to/reference.txt --runs 1 --seconds 45 \
  --output /path/to/new-trace-directory
python Benchmarks/Pocket/analyze_placement.py --directory /path/to/trace-directory \
  --output /path/to/placement.json
```

`reference_bench.py` uses unchanged Kyutai inference. `qualify_language.py` and
`qualify_stream.py` require explicitly supplied local source, weights, tokenizer
and voice paths. Tracing waits for Instruments' recording-start notification
before releasing timed work and records only a minimal runtime environment.
Retained inputs, weights, audio, source snapshots and raw captures are stored on
private scratch storage outside Git; [results](results-2026-10-08.json) record provenance.
