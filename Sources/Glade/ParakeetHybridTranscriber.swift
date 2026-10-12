#if canImport(CoreAI)
  import CoreAI
  import Foundation
  import os

  /// Shared acoustic pass with selectable TDT or CTC decoding; both return native timings.
  public actor ParakeetHybridTranscriber: STTBatchTranscribing {
    public let bundle: ParakeetHybridModelBundle
    public let mode: ParakeetDecodingMode
    private let features: ParakeetFeatures
    private let vocabulary: [String]
    private let decoder: ParakeetCPUDecoder?
    private let placement: ParakeetDecoderPlacement
    private let automaticPlacement: Bool
    private var graphDecoder: ParakeetGraphDecoder?
    private var functions: [String: InferenceFunction] = [:]
    private var busy = false
    private let concurrency: Int
    private let encoderSpecialization: SpecializationOptions
    private let progress: (@Sendable (GranitePreparationProgress) async -> Void)?
    private let timing: (@Sendable (String, Double) -> Void)?
    private let diagnostic: (@Sendable (String, [Float]) throws -> Void)?
    private let signposter = OSSignposter(subsystem: "Glade", category: "Parakeet110M")
    public var maximumAudioSeconds: Double { bundle.maximumAudioSeconds }
    public var maximumChunkSeconds: Double { bundle.chunkSeconds }
    public var recordingFixedChunks: Bool { true }
    public var recordingBatchSize: Int {
      min(bundle.decoderBatchSize, placement == .cpu ? 32 : 128)
    }
    private struct Encoded {
      let values: [Float]
      let ids: [Int]
      let frames, samples: Int
    }

    public init(
      bundle: ParakeetHybridModelBundle, mode: ParakeetDecodingMode = .tdt,
      decoderPlacement: ParakeetDecoderPlacement? = nil, encoderConcurrency: Int? = nil,
      encoderSpecialization: SpecializationOptions = .init(preferredComputeUnitKind: .neuralEngine),
      preparationProgress: (@Sendable (GranitePreparationProgress) async -> Void)? = nil,
      stageTiming: (@Sendable (String, Double) -> Void)? = nil,
      diagnosticOutput: (@Sendable (String, [Float]) throws -> Void)? = nil
    ) throws {
      self.bundle = bundle
      self.mode = mode
      placement = decoderPlacement ?? .ane
      automaticPlacement = decoderPlacement == nil
      concurrency = encoderConcurrency ?? bundle.encoderConcurrency
      self.encoderSpecialization = encoderSpecialization
      guard (1...4).contains(concurrency) else {
        throw GraniteError.invalidBundle("invalid encoder concurrency")
      }
      features = try ParakeetFeatures(directory: bundle.directory, melBins: 80)
      vocabulary = try JSONDecoder().decode(
        [String].self,
        from: Data(contentsOf: bundle.directory.appendingPathComponent("vocabulary.json")))
      guard vocabulary.count == 1024 else {
        throw GraniteError.invalidBundle("invalid 110M vocabulary")
      }
      decoder =
        mode == .tdt ? try ParakeetCPUDecoder(directory: bundle.directory, layerCount: 1) : nil
      progress = preparationProgress
      timing = stageTiming
      diagnostic = diagnosticOutput
    }

    public func unload() {
      functions.removeAll()
      graphDecoder = nil
    }

    public func prepare() async throws {
      let stages =
        ["subsampling", "encoder"] + (mode == .tdt && placement != .cpu ? ["decoder_batch"] : [])
      for (index, name) in stages.enumerated() {
        if name == "decoder_batch" ? graphDecoder != nil : functions[name] != nil { continue }
        try Task.checkCancellation()
        let start = ProcessInfo.processInfo.systemUptime
        await progress?(
          .init(
            asset: name, completedAssets: index, totalAssets: stages.count,
            functionCount: name == "decoder_batch" ? 4 : 1, phase: .starting, seconds: 0))
        if name == "decoder_batch", let decoder {
          graphDecoder = try await ParakeetGraphDecoder(
            directory: bundle.directory, placement: placement,
            weights: decoder, options: [.reuseOutputs, .cachedFeatures], stageTiming: timing,
            batchedOnly: true)
        } else {
          let loaded = try await CoreAIModelAsset.loadFunctions(
            asset: CoreAIModelAsset.required(in: bundle.directory, named: name),
            options: encoderSpecialization, names: ["frames_\(bundle.frames)"], onRetry: { _ in })
          guard let function = loaded["frames_\(bundle.frames)"] else {
            throw GraniteError.missingOutput(name)
          }
          functions[name] = function
        }
        let seconds = ProcessInfo.processInfo.systemUptime - start
        timing?("prepare_\(name)", seconds)
        await progress?(
          .init(
            asset: name, completedAssets: index + 1, totalAssets: stages.count,
            functionCount: name == "decoder_batch" ? 4 : 1, phase: .ready, seconds: seconds))
      }
    }

    public func transcribe(pcm: [Float]) async throws -> GraniteTranscript {
      try await transcribeBatch(pcm: [pcm])[0]
    }

    public func transcribeBatch(pcm: [[Float]]) async throws -> [GraniteTranscript] {
      guard !busy, !pcm.isEmpty, pcm.count <= (placement == .cpu ? 32 : 128) else {
        throw GraniteError.invalidBundle("invalid or concurrent 110M batch")
      }
      busy = true
      defer { busy = false }
      try await prepare()
      let start = ProcessInfo.processInfo.systemUptime
      let inputs = try await withThrowingTaskGroup(of: (Int, Encoded).self) { group in
        let initial = min(concurrency, pcm.count)
        for index in 0..<initial { group.addTask { (index, try await self.encode(pcm[index])) } }
        var next = initial
        var results: [(Int, Encoded)] = []
        while let result = try await group.next() {
          results.append(result)
          if next < pcm.count {
            let index = next
            group.addTask { (index, try await self.encode(pcm[index])) }
            next += 1
          }
        }
        return results.sorted { $0.0 < $1.0 }.map(\.1)
      }
      timing?("encoder_pipeline", ProcessInfo.processInfo.systemUptime - start)
      let decodeStart = ProcessInfo.processInfo.systemUptime
      let interval = signposter.beginInterval(
        "Parakeet 110M decoder", id: signposter.makeSignpostID())
      defer { signposter.endInterval("Parakeet 110M decoder", interval) }
      defer { timing?("decoder", ProcessInfo.processInfo.systemUptime - decodeStart) }
      if let decoder {
        let values = inputs.map { ($0.values, $0.frames, $0.frames == 0 ? 0 : bundle.frames) }
        let useCPU =
          placement == .cpu || (automaticPlacement && pcm.count <= bundle.cpuDecoderMaxBatchSize)
        let results =
          if !useCPU, let graphDecoder {
            try await graphDecoder.decodeBatch(values, weights: decoder)
          } else { try decoder.decodeBatch(values) }
        return try results.enumerated().map {
          try decoder.transcript($0.element, sampleCount: inputs[$0.offset].samples)
        }
      }
      return try inputs.map { input in
        let aligned = GraniteCTC.alignedCollapse(input.ids, blank: 1024)
        let audioSeconds = Double(input.samples) / 16000
        let times = try STTWordAlignment.tokens(
          ids: aligned.tokens, starts: aligned.starts, ends: aligned.ends, frameSeconds: 0.08,
          audioSeconds: audioSeconds)
        let pieces = aligned.tokens.map { vocabulary[$0].replacingOccurrences(of: "▁", with: " ") }
        return GraniteTranscript(
          text: pieces.joined().trimmingCharacters(in: .whitespaces), tokenIDs: aligned.tokens,
          audioSeconds: audioSeconds,
          wordTimings: try STTWordAlignment.words(
            pieces: pieces.map { Array($0.utf8) }, timings: times), tokenTimings: times)
      }
    }

    private func encode(_ pcm: [Float]) async throws -> Encoded {
      guard pcm.count <= Int(maximumAudioSeconds * 16000) else { throw GraniteError.inputTooLong }
      let start = ProcessInfo.processInfo.systemUptime
      let mel = try features.extract(pcm)
      timing?("frontend", ProcessInfo.processInfo.systemUptime - start)
      try diagnostic?("features", mel)
      guard !mel.isEmpty else { return Encoded(values: [], ids: [], frames: 0, samples: pcm.count) }
      let capacity = bundle.frames
      let physical = mel.count / 80
      let valid = (pcm.count / 160 + 7) / 8
      var array = NDArray(shape: [1, 1, 80, capacity * 8], scalarType: .float16)
      array.mutableView(as: Float16.self).withUnsafeMutablePointer { p, _, strides in
        for c in 0..<80 {
          for t in 0..<capacity * 8 {
            p[c * strides[2] + t * strides[3]] = t < physical ? Float16(mel[t * 80 + c]) : 0
          }
        }
      }
      var inputs = ["mel": array]
      for (index, divisor) in [2, 4, 8].enumerated() {
        let length = capacity * 8 / divisor
        let count = (physical + divisor - 1) / divisor
        inputs["mask\(index+1)"] = Self.array(
          (0..<length).map { $0 < count ? 1 : 0 }, shape: [1, 1, length, 1])
      }
      var subsampling = try await run("subsampling", inputs)
      guard let hidden = subsampling.remove("hidden")?.ndArray, hidden.scalarType == .float16,
        hidden.shape == [1, 512, 1, capacity]
      else { throw GraniteError.missingOutput("subsampling") }
      if let diagnostic { try diagnostic("subsampling", Self.read(hidden)) }
      // Own both result buffers for each concurrent request. CTC needs only
      // one head; relying on implicitly allocated multi-output storage caused
      // intermittent zero token outputs when the other head went unread.
      var encoded = NDArray(shape: [1, 640, 1, capacity], scalarType: .float16)
      var ctc = NDArray(shape: [1, 1, 1, capacity], scalarType: .float16)
      var outputs = InferenceFunction.MutableViews()
      outputs.insert(&encoded, for: "hidden")
      outputs.insert(&ctc, for: "ctc_tokens")
      guard let encoder = functions["encoder"] else { throw GraniteError.missingOutput("encoder") }
      try Task.checkCancellation()
      let encoderStart = ProcessInfo.processInfo.systemUptime
      let interval = signposter.beginInterval(
        "Parakeet 110M encoder", id: signposter.makeSignpostID(), "encoder")
      do {
        defer { signposter.endInterval("Parakeet 110M encoder", interval) }
        _ = try await encoder.run(
          inputs: [
            "hidden": hidden,
            "valid": Self.array(
              (0..<capacity).map { $0 < valid ? 1 : 0 }, shape: [1, 1, 1, capacity]),
          ],
          outputViews: consume outputs)
      }
      timing?("encoder", ProcessInfo.processInfo.systemUptime - encoderStart)
      let values = mode == .tdt || diagnostic != nil ? Self.read(encoded) : []
      try diagnostic?("encoder", values)
      let ids: [Int] = try Self.read(ctc).prefix(valid).map {
        guard $0.isFinite, $0 >= 0, $0 <= 1024, $0.rounded() == $0 else {
          throw GraniteError.nonfiniteOutput
        }
        return Int($0)
      }
      return Encoded(values: values, ids: ids, frames: valid, samples: pcm.count)
    }

    private func run(_ name: String, _ inputs: [String: NDArray]) async throws
      -> InferenceFunction.Outputs
    {
      try Task.checkCancellation()
      guard let function = functions[name] else { throw GraniteError.missingOutput(name) }
      let start = ProcessInfo.processInfo.systemUptime
      let interval = signposter.beginInterval(
        "Parakeet 110M encoder", id: signposter.makeSignpostID(), "\(name, privacy: .public)")
      defer { signposter.endInterval("Parakeet 110M encoder", interval) }
      let outputs = try await function.run(inputs: inputs)
      timing?(name, ProcessInfo.processInfo.systemUptime - start)
      return outputs
    }

    private static func array(_ values: [Float16], shape: [Int]) -> NDArray {
      var result = NDArray(shape: shape, scalarType: .float16)
      var view = result.mutableView(as: Float16.self)
      values.withUnsafeBufferPointer { view.copyElements(fromContentsOf: $0) }
      return result
    }
    private static func read(_ array: NDArray) -> [Float] {
      array.view(as: Float16.self).withUnsafePointer { p, shape, strides in
        var result: [Float] = []
        result.reserveCapacity(shape[0] * shape[1] * shape[2] * shape[3])
        for n in 0..<shape[0] {
          for c in 0..<shape[1] {
            for h in 0..<shape[2] {
              for t in 0..<shape[3] {
                result.append(
                  Float(p[n * strides[0] + c * strides[1] + h * strides[2] + t * strides[3]]))
              }
            }
          }
        }
        return result
      }
    }
  }
#endif
