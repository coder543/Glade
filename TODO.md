# Todo

- [ ] Rework Granite Speech 4.1 NAR's specialization cost. Its 59-asset bundle
  required 19 min 14 s from first asset specialization start through the last
  asset's completion on M5 Max (November 2026 qualification); the earlier M3
  observation was 24 min 2 s.
  Investigate compiler complexity and graph boundaries across the encoder,
  projector, forty editor stages and output heads. Preserve model semantics and
  use the retained preparation breakdown, throughput and accuracy controls to
  qualify a replacement; cached loading does not solve first-use latency.

- [ ] Qualify the single-shape Nemotron English encoder on longer recordings
  and measure cold preparation on iPhone Duo. Dual-shape 160 ms preview
  support is shipped (`NemotronDualPreviewTranscriber`) and its bundle is
  published; what remains is Glade support for masked 160 ms preview updates
  within the 1.12 s graph, including cache advancement and trimming the
  decoder input to the valid frames. Publish a versioned bundle and use a
  separate shared storage path for updated client builds so older installs
  can still download their compatible model. See the
  [encoder experiment](Benchmarks/Nemotron/ReusableBlock/README.md).

- [ ] Replace Reader A with a cleaner CC BY 4.0 or public-domain speech recording
  after checking the source audio for microphone coloration, noise and room echo.
  Regenerate its conditioning for every model that offers the sample: MOSS-TTS
  v1.5, Local Transformer, Nano and all seven Pocket language profiles. Update the
  source playback sample, attribution, audio fingerprints, app/CLI resources and
  affected Hugging Face bundles together, then check each model's output.
