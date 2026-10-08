# FluidAudio Kokoro control

This standalone Release executable benchmarks the unchanged FluidAudio SDK at
`0c0f113e8db4b862b19a99ce9fd7c9da73324f5f`. It uses the public
`KokoroAneModelStore` and `synthesizeFromPhonemesDetailed` APIs. No FluidAudio
implementation was modified.

The reference JSON comes from the original Kokoro/Misaki fixture and supplies
`phonemes`. Both runtimes receive identical IPA, `af_heart` and speed 1. Calling
the public model store directly prepares the neural stages and voice without
initializing a text frontend. G2P package traits are disabled because this control
does not use text-to-phoneme conversion.

Preparation/downloads run first, followed by one warmup and five measured calls.
The reported median covers phonemes-to-PCM, including the SDK's packing and native
signal processing. WAV writing happens after timing. Reports include each run,
public stage timings, predicted token durations, and public Mach client-memory
accounting sampled every 20 ms throughout preparation and synthesis. The combined
physical-footprint/neural ledger peak is computed from simultaneous samples;
individual counter peaks should not be added together.

```sh
swift build -c release --package-path Benchmarks/Kokoro/FluidAudioReference -j 2
Benchmarks/Kokoro/FluidAudioReference/.build/release/FluidKokoroReference \
  --models /path/to/retained/fluid-models \
  --reference /path/to/kokoro-bundle/reference.json \
  --output /path/to/fluid-v3.json --version v3 --runs 5
```

Use `--version legacy` to test the SDK's OS-dependent default route. Use the short
bundle's reference fixture for the “Hello.” comparison. Each output report also
has a companion `.wav` for inspection. Neither finite output nor matching duration
is a perceptual-quality qualification.

The first observed v3 preparation took 138 seconds, including downloads,
compilation and loading. A later cached v3 process took 13.8 seconds. These do not
isolate cold compilation, and should not be compared directly with the Core AI
preparation measurements whose assets were already local.

For the full-transcript control, also pass `--chunks /path/to/plan.json` and
optionally `--chunk-set native_chunks` for the original KPipeline's longer
chunks. Audio is written incrementally. The [long-form report](../LongForm.md)
describes the shared input and its coverage checks.

## Paradee control

Pass `--paradee --device cpu|ane` to call `ParadeeManager` with the same reference
phonemes, optionally with `--chunks PLAN.json`. Its initialization is outside the
clock and may retain English frontend assets, although phoneme synthesis bypasses
G2P. Warm timing includes host expansion, noise generation and both models.

`--paradee-stages` audits the CPU-only model predictions separately using the
public `ParadeeModelStore` and public Core ML API. It also measures unpacking,
expansion, packing and output copies. Optional `--variant fp32` and
`--strategy fastPrediction` isolate those choices. The scope audit generates its
own deterministic unit Gaussian for the input noise; waveform equality with the
SDK's random generator is not asserted. No upstream SDK code is edited.

See [Paradee's local measurements and M5 claim audit](../../Paradee/README.md).
