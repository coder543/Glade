# Development

- Swift speech/audio library and CLI, targeting Apple silicon with public Core AI,
  Core ML, and optional MLX runtimes on macOS/iOS 27 and Core ML on watchOS 27.
- Shipping code must use public Apple APIs; no private ANE entry points or SPI.
- Keep runtime code permissively licensed. Do not depend on or inspect GPL
  implementations while developing the frontend. For dual-licensed components,
  explicitly select and retain the permissive license.
- Prefer ANE by default. GPU scheduling is explicit and experimental.
- Preserve model semantics and all input audio. Quantization and chunking quality
  must be measured; do not infer accuracy from finite output or coherent text.
- Decoder defaults must follow the model authors' recommended sampling settings.
  Publish those defaults and their upstream provenance in the bundle metadata.
- Keep model weights, user audio and compiled artifacts out of Git.
- Keep retained checkpoints, exports and measurement evidence outside the
  repository in the designated artifact storage.
- Always stage a complete model bundle on the internal SSD before inference.
  Never infer directly from a network filesystem. Free disposable build
  artifacts first if staging needs more space, and remove local staging when
  the active task ends.
- After publication and verification against Hugging Face's recorded hashes,
  delete redundant staging bundles. Retain unpublished candidates and useful
  measurement evidence outside the checkout; published bundles can be downloaded again.
- Routine tests are model-free. Real model benchmarks are explicitly invoked.
- Format Swift sources with `swift format`, including new files. Use
  `python3 Scripts/check-swift-format.py` to validate formatting before committing.
- Run builds, test sessions and model measurements sequentially. Do not create
  simulators or run iPhone tests without the user's request.
- After all requested physical-device checks and report retrieval are complete,
  uninstall the temporary Glade Benchmark app. Preserve client apps and shared
  model storage. Reports identify hardware models, never personal device names.
- Record first compilation separately from cached load and inference. ANE
  prediction intervals demonstrate execution, not arithmetic utilization.
- Use bounded input buffers. Keep transcript callbacks ordered.
