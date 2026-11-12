# Inference runtime comparisons

Comparisons separate model execution improvements from changes in audio
coverage, chunk boundaries, context, numerical precision and postprocessing.
Results describe the named hardware, model revisions and runtime settings.

- [Glade and FluidAudio](../FluidAudio/README.md): Parakeet V2 boundary
  repair ablation, decoder scheduling, Nemotron streaming and diarization,
  and the Core ML decoder optimization opportunity. Measurements from
  September and October 2026 are identified separately.
- [Cohere and transcribe.cpp](../Cohere/README.md): matched complete audio
  and chunk plans, cached decoder experiments, source agreement and memory.
- [M5 Max qualification](../M5Max/README.md): catalog-wide ASR and TTS
  throughput, batching, supporting models, power-mode and placement controls,
  and scaling against earlier M3 measurements.

For a publishable comparison, retain exact checkpoint and converted-asset
identities, reproduction commands, individual runs and output checks. Report
specialization, cached loading and inference separately. Compare identical
work as well as each runtime's default policy; include quality and memory
when a speed or size choice changes them. Hardware traces establish placement,
not ALU utilization or energy use. Broader quality and energy claims require
their own measurements.
