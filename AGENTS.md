# Development

- Swift library and CLI, targeting Apple silicon on macOS/iOS 27 with Core AI.
- Shipping code must use public Apple APIs; no private ANE entry points or SPI.
- Prefer ANE by default. GPU scheduling is explicit and experimental.
- Preserve model semantics and all input audio. Quantization and chunking quality
  must be measured; do not infer accuracy from finite output or coherent text.
- Keep model weights, user audio and compiled artifacts out of Git.
- Routine tests are model-free. Real model benchmarks are explicitly invoked.
- Run builds, test sessions and model measurements sequentially. Do not create
  simulators or run iPhone tests without the user's request.
- Record first compilation separately from cached load and inference. ANE
  prediction intervals demonstrate execution, not arithmetic utilization.
- Use bounded input buffers. Keep transcript callbacks ordered.
