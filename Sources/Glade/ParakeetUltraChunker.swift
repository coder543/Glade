#if canImport(CoreAI)
  import Accelerate
  import CoreAI
  import Foundation
  import STTAccelerate

  /// Ultra's own speech head chooses the last usable pause, preserving every
  /// input sample. Frontend normalization uses bounded 120-second source blocks.
  public actor ParakeetUltraChunker: STTModelChunking {
    private struct Tensor: Decodable {
      let offset, count: Int
      let shape: [Int]
    }
    private let bundle: ParakeetModelBundle
    private let features: ParakeetFeatures
    private let weights: [Float]
    private let layout: [String: Tensor]
    private var planner: ParakeetUltraAudioPlanner
    private var function: InferenceFunction?
    private var busy = false

    public init(bundle: ParakeetModelBundle, maximumSeconds: Double = 30) throws {
      guard bundle.nativeVAD != nil else {
        throw STTError.unsupportedConfiguration("Ultra chunking requires its speech head")
      }
      guard maximumSeconds.isFinite, maximumSeconds >= 1 else {
        throw STTError.invalidInput("Ultra chunking requires at least one second")
      }
      self.bundle = bundle
      planner = try ParakeetUltraAudioPlanner(
        maximumSeconds: min(maximumSeconds, 30, bundle.maximumAudioSeconds))
      features = try ParakeetFeatures(directory: bundle.directory)
      weights = try ParakeetFeatures.floats(bundle.directory.appendingPathComponent("vad.f32"))
      layout = try JSONDecoder().decode(
        [String: Tensor].self,
        from: Data(contentsOf: bundle.directory.appendingPathComponent("vad.json")))
      let shapes = [
        "proj.weight": [128, 1024, 1], "proj.bias": [128], "ctx.weight": [128, 128, 5],
        "ctx.bias": [128], "out.weight": [1, 128, 1], "out.bias": [1],
      ]
      for (name, shape) in shapes {
        guard let t = layout[name], t.shape == shape, t.count == shape.reduce(1, *),
          t.offset >= 0, t.offset <= weights.count - t.count
        else {
          throw STTError.invalidBundle("invalid Ultra VAD tensor \(name)")
        }
      }
    }

    public func append(_ samples16k: STTMono16kPCM, final: Bool = false) async throws -> [STTAudioChunk] {
      let samples = samples16k.samples
      guard !busy else { throw STTError.busy }
      guard samples.allSatisfy(\.isFinite) else {
        throw STTError.invalidInput("invalid Ultra audio")
      }
      busy = true
      defer { busy = false }
      planner.append(samples)
      if final, let short = planner.finishShortRecording() { return short }
      var chunks: [STTAudioChunk] = []
      while let block = planner.nextBlock(final: final) {
        let probabilities = block.count < 320 ? [] : try await head(block)
        chunks += planner.accept(block, probabilities: probabilities)
      }
      if final { chunks += planner.finish() }
      return chunks
    }

    /// Source block probabilities are exposed for explicit numerical checks.
    public func probabilities(_ pcm16k: STTMono16kPCM) async throws -> [Float] {
      let pcm = pcm16k.samples
      try requireIdle(&busy, STTError.busy)
      defer { busy = false }
      return try await head(pcm)
    }

    public func prepare() async throws {
      try requireIdle(&busy, STTError.busy)
      defer { busy = false }
      try await load()
    }

    public func unload() async throws {
      guard !busy else { throw STTError.busy }
      function = nil
    }

    private func load() async throws {
      if function != nil { return }
      let capacity = bundle.frameBuckets[0]
      let loaded = try await CoreAIModelAsset.loadFunctions(
        asset: CoreAIModelAsset.required(in: bundle.directory, named: "subsampling"),
        options: SpecializationOptions(preferredComputeUnitKind: .neuralEngine),
        names: ["frames_\(capacity)"], onRetry: { _ in })
      function = loaded["frames_\(capacity)"]
    }

    private func head(_ pcm: [Float]) async throws -> [Float] {
      guard pcm.count >= 320, pcm.count <= 120 * 16000, pcm.allSatisfy(\.isFinite) else {
        throw STTError.invalidInput("Ultra VAD requires 20 ms to 120 s")
      }
      try await load()
      let mel = try features.extract(STTMono16kPCM(trustedSamples: pcm))
      let physical = mel.count / 128
      let valid = pcm.count / 160
      let frames = (valid + 7) / 8
      let capacity = bundle.frameBuckets[0]
      let core = capacity - 8
      guard core > 0 else {
        throw STTError.invalidInput("Ultra subsampling tile is too small")
      }
      var hidden = [Float](repeating: 0, count: frames * 1024)
      for first in stride(from: 0, to: frames, by: core) {
        try Task.checkCancellation()
        let startFrame = max(0, first - 4)
        let startMel = startFrame * 8
        let count = min(core, frames - first)
        var input = STTTileTensor(128, capacity * 8)
        for t in 0..<min(capacity * 8, physical - startMel) {
          for channel in 0..<128 {
            input.values[channel * capacity * 8 + t] = Float16(mel[(startMel + t) * 128 + channel])
          }
        }
        var arguments = ["mel": input.array(shape: [1, 1, 128, capacity * 8])]
        for (i, divisor) in [2, 4, 8].enumerated() {
          var mask = STTTileTensor(1, capacity * 8 / divisor)
          for t in 0..<min(mask.count, (valid - startMel + divisor - 1) / divisor) {
            mask.values[t] = 1
          }
          arguments["mask\(i+1)"] = mask.array(shape: [1, 1, mask.count, 1])
        }
        var result = try await function!.run(inputs: arguments)
        guard let array = result.remove("hidden")?.ndArray else {
          throw STTError.missingOutput("Ultra VAD subsampling")
        }
        let tile = STTTileTensor(array)
        let offset = first - startFrame
        for t in 0..<count {
          for channel in 0..<1024 {
            hidden[(first + t) * 1024 + channel] =
              Float(tile.values[channel * capacity + offset + t])
              * Float(bundle.subsamplingOutputScale)
          }
        }
      }
      var projected = [Float](repeating: 0, count: frames * 128)
      var output = projected
      var contextual = [Float](repeating: 0, count: frames * 640)
      var logits = [Float](repeating: 0, count: frames)
      func activate(_ values: inout [Float], bias: UnsafePointer<Float>) {
        for i in values.indices { values[i] += bias[i % 128] }
        var exponent = values.map { -$0 }
        var count = Int32(values.count)
        exponent.withUnsafeMutableBufferPointer { buffer in
          vvexpf(buffer.baseAddress!, buffer.baseAddress!, &count)
        }
        for i in values.indices { values[i] /= 1 + exponent[i] }
      }
      weights.withUnsafeBufferPointer { source in
        let base = source.baseAddress!
        func tensor(_ name: String) -> UnsafePointer<Float> { base + layout[name]!.offset }
        stt_sgemm(
          false, true, Int32(frames), 128, 1024, 1, hidden, 1024, tensor("proj.weight"), 1024, 0,
          &projected, 128)
        activate(&projected, bias: tensor("proj.bias"))
        for t in 0..<frames {
          for channel in 0..<128 {
            for offset in 0..<5 {
              let frame = t + offset - 2
              if (0..<frames).contains(frame) {
                contextual[(t * 128 + channel) * 5 + offset] = projected[frame * 128 + channel]
              }
            }
          }
        }
        stt_sgemm(
          false, true, Int32(frames), 128, 640, 1, contextual, 640, tensor("ctx.weight"), 640, 0,
          &output, 128)
        activate(&output, bias: tensor("ctx.bias"))
        stt_sgemm(
          false, true, Int32(frames), 1, 128, 1, output, 128, tensor("out.weight"), 128, 0, &logits,
          1)
        for i in logits.indices { logits[i] = 1 / (1 + expf(-(logits[i] + tensor("out.bias")[0]))) }
      }
      guard logits.allSatisfy(\.isFinite) else { throw STTError.nonfiniteOutput }
      return logits
    }
  }
#endif
