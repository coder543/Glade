# FluidAudio Phonon-2 reference benchmark

This explicit Mac benchmark uses unchanged FluidAudio source through public
`AsrModels.loadLocal` and `AsrManager` APIs. Its package pins the inspected
source revision for reproducibility; this is benchmark provenance, not an app
model-download pin. Release builds run one same-configuration warmup before
the requested measurements. Normal benchmarks leave prediction profiling off.

Download `FluidInference/phonon-2-coreml` at
`a812a0dfef205660787ef6234317ab79acf4d5d6`: `Encoder.mlmodelc`,
`Decoder.mlmodelc`, `JointDecisionv3.mlmodelc`, `Preprocessor.mlmodelc` and
`parakeet_vocab.json`. The alternative encoders are not required. Verify the
downloaded files against Hub metadata before running.

```sh
swift build -c release --package-path Benchmarks/Phonon/FluidAudioReference \
  --scratch-path /tmp/fluid-phonon-build -j 2
/tmp/fluid-phonon-build/release/FluidPhononReference MODEL_DIRECTORY AUDIO 3 result.json
```

`--no-seam-repair` disables only the public `seamGapRepair` setting.
`--chunks PLAN --concurrency 4` runs identical independent, contiguous PCM
cuts with separate decoder states. The plan contains `start_sample sample_count`
per line, covers the complete file, and has no cuts over 15 seconds. The file
API includes reading and its internal overlap/merge/repair work; the fixed-cut
timer starts after PCM loading. Model loading is reported separately.

`--profile-decoder` wraps the already loaded predictor and joint models to
count/time synchronous predictions, forwarding inputs, options and outputs
unchanged. Concurrent call durations must not be subtracted from wall time.
The October 7 profiling control has one measured pass and is separate from
the three-run headline results.

Memory uses public task ledgers every 20 ms, including the simultaneous neural
and graphics no-footprint charges. It is attributed memory, not a residency
or system-wide peak measurement. Neither Metal allocations nor per-field
peaks should be added to the physical footprint.

The comparison report is [fluid-comparison-2026-10-07.json](../fluid-comparison-2026-10-07.json).
`../analyze_fluid.py` consolidates retained raw reports and trace exports; its
arguments select the evidence directory, public reference-text directory and
output file. It runs no inference.
