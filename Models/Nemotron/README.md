# Nemotron streaming authoring

Two checkpoints are implemented independently at the **1.12-second** tier:

| Model | Source revision | Past attention positions | Vocabulary |
| --- | --- | ---: | ---: |
| `nvidia/nemotron-speech-streaming-en-0.6b` | `ebe59e5a817142986528bbbee5dba8db7b38ed50` | 70 | 1,025 |
| `nvidia/nemotron-3.5-asr-streaming-0.6b` | `ea30d66debe3740a08b573244286791d423d6b3e` | 56 | 13,088 |

Both preserve projected K/V caches, causal convolution/subsampling history and
recurrent decoder state across updates. Only 14 new acoustic positions traverse
the encoder. No independent-utterance batching or periodic history resets are
used. Delivering PCM every 80 ms still invokes the selected 1.12-second tier.

## Experimental dual-context preview

`export_preview.py` adds English `[70,1]` / 160 ms functions to the same assets
as `[70,13]` / 1.12 s. Learned encoder, subsampling and decoder weights are shared;
the relative-position constants vary with shape. The dual-shape bundle carrying these entrypoints is published; see the
[publication log](../PENDING_UPLOADS.md). The single-shape masked variant
(see [TODO](../../TODO.md)) remains experimental. Both encoder shapes and a quality-to-preview cache
handoff are checked against the pinned Transformers source before conversion.

`NemotronDualPreviewTranscriber` keeps an independent authoritative stream. It
forks that stream's causal frontend, encoder and RNN-T state into a provisional
branch, runs six 160 ms updates, then replaces that branch with the next quality
result. The seventh preview call is unnecessary because its state is discarded.
The speculative tokens extend the exact quality prefix; they never feed back
into the quality stream. Finalization runs only the authoritative stream.

Pass `.catchUp` to `process(pcm:policy:onUpdate:)` while replaying audio. The
preview performs no work or checkpoint copies during catch-up. Returning to
`.live` resumes speculation at the next quality boundary without replaying the
backlog. Large live PCM deliveries are split into bounded slices with ordered
callbacks. `NemotronStreamingTranscriber(mode: .lowLatency)` supplies the
independent continuous-160-ms control, including every seventh update.

Geometry and function names come from the optional `preview` bundle metadata.
Existing bundles keep their quality-only behavior. The benchmark accepts
`--dual-preview`, `--low-latency`, and `--catch-up-range START:END`; preview modes
default to 160 ms delivery. Pass `--update-samples 2560` to the quality-only
control for identical delivery boundaries. `compare_preview.py` verifies
every authoritative token/timestamp update against quality-only execution,
not merely the final text. Full per-update histories use compact fingerprints
to avoid retaining quadratic transcript data in the benchmark.

The correctness oracles are the official Transformers 5.16.0
`NemotronAsrStreamingForRNNT` and `Nemotron3_5AsrForRNNT`, FP32 CPU/SDPA, from
NVIDIA's pinned weights. FluidAudio is a separately pinned black-box speed
baseline; its implementation and converted weights do not author these graphs.
The multilingual FluidAudio 1.12s metadata uses 42 history positions, so that
speed comparison does not isolate identical attention contexts.

## Components

- `checkpoint.py`: source identities, correct model classes and prompt metadata.
- `encoder.py`: W8A16, channels-first encoder with exact finite relative-position
  tables represented by Fourier projections. Small relative/language projections
  can stay FP16. The division identity for SiLU avoids the discrepancy isolated
  during Parakeet diagnostics.
- `export_encoder.py`: strict FP32 parity over 12 successive updates, including
  cache rollover, followed by public Core AI conversion.
- `subsampling.py` / `export_support.py`: causal first/steady subsampling,
  vocabulary, frontend coefficients, and the CPU decoder comparison.
- `export_decoder.py`: FP16 ANE predictor and vocabulary decision graph, sharing
  weights between `step` and `joint` functions. Checks 64 recurrent FP32 steps
  against PyTorch LSTM before export. Supplies compact FP16 embeddings instead
  of the CPU comparison's much larger precomputed embedding gates.
- `export_joint.py`: isolated vocabulary projection experiment; partition/local
  token indices preserve exact integer representation above FP16's 2,048 limit.
- `reference.py`: independent streaming transcript oracle, optionally several
  languages/prompts in one source-model load. CPU elapsed time is diagnostic,
  not an optimized runtime baseline.
- `quantization_reference.py`: FP32 arithmetic with identical dequantized W8
  weights, separating weight error from native arithmetic error.
- `export_fused.py`: subsampling/encoder fusion experiment; no measured
  end-to-end advantage on the English model.

Typical encoder/support export (use the separately pinned checkpoint directory):

```sh
python Models/Nemotron/export_encoder.py --checkpoint CHECKPOINT --audio JFK20 \
  --output BUNDLE --cache-history 70 --fp16-projector
python Models/Nemotron/export_support.py --checkpoint CHECKPOINT --audio JFK20 \
  --output BUNDLE --cache-history 70 --compact-caches
python Models/Nemotron/export_decoder.py --checkpoint CHECKPOINT/model.safetensors \
  --output DECODER
```

Combine `DECODER/decoder.aimodel` and `DECODER/embeddings.f16` with the encoder,
subsampling, vocabulary and frontend sidecars; set `decoder_backend` to `ane` and
`decoder_precision` to `fp16` in the combined metadata. The CPU comparison uses
`decoder_backend: cpu` and `decoder.f32` / `decoder.json`. The bundle reader
selects the corresponding files and runtime. Experimental export metadata must
not be promoted to a release merely because conversion succeeds.

## Runtime and qualification

`NemotronStreamingTranscriber` prefers the ANE for encoder and decoder in the
ANE bundle. CPU still extracts mel features and controls the greedy token loop.
The ANE carries the LSTM state and computes the predictor and vocabulary head.
Decisions for future acoustic positions are reused only while predictor state
is unchanged; every nonblank invalidates speculative decisions. CPU decoding
remains available for performance and accuracy controls.

Mutable output views use compiler-preferred strides and separate current/next
state banks. Compact subsampling caches put frequency in the last dimension,
avoiding physical padding of a singleton last axis. These changes preserve
values and context. Multilingual cache storage uses 70 slots for compiler
compatibility, but masks all history beyond the latest 56 positions.

Multilingual projected-output error reaches about 17% versus FP32 source on one
fixture; an independent quantized-weight reference reproduces that amplification.
Native versus the quantized reference is 0.18–1.99% relative RMS. Do not substitute
this diagnostic for transcript/WER validation or suppress the original failed
5% projected-output gate. Full source/native Whisper WER is 3.20% on JFK; the
small multilingual sample does not establish broad language accuracy.

All shipping-path operations use public Core AI and Accelerate APIs. Backend
preference does not establish placement or utilization. Native placement traces,
whole-recording accuracy and preparation are separate release checks. See
[measurements](../../Benchmarks/Nemotron/README.md).

English weights use the NVIDIA Open Model License; multilingual weights use
OpenMDW-1.1. Include the respective license and attribution when packaging with
`Models/Distribution/package.py`. `model_card.py` writes a public card from
packaged measurements and a SHA-256 inventory. Public model cards omit private
application/library names.

### Specialization shape-count experiment

`export_preview.py --positions 14` exports a matched single-shape control;
`--positions 14 2` exports dual mode; `--positions 14 2 7 1` exposes all four
NVIDIA English contexts. Learned tensors are shared between entrypoints;
relative-position constants retain their own geometry. All three graph assets
(subsampling, encoder and batched decoder) gain functions. The extra `q1` and
`q7` entrypoints are preparation experiments, not additional library modes.

The benchmark's `--specialization-only --clear-model-cache` path uses public
`AIModelCache.deleteEntry(for:options:)` for those three assets and confirms
that their entries are absent before timing. It specializes sequentially and
loads every function. `--smoke-functions` additionally executes each function
with finite zero inputs after preparation timing. This is not an OS-wide cold
boot or proof that lower-level compiler caches are empty.

`Benchmarks/Nemotron/measure_specialization.py` repeats fresh-process trials in
rotating bundle order, with separate fresh-process cached reload controls.
