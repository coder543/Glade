#if canImport(CoreAI)
  import CoreAI
  import Foundation
  import os

  public actor CohereTranscriber: GraniteTranscribing, STTBatchTranscribing {
    public let bundle: CohereModelBundle
    public var maximumAudioSeconds: Double { bundle.maximumAudioSeconds }
    public var maximumChunkSeconds: Double { bundle.maximumAudioSeconds }
    public var recordingBatchSize: Int { batchSize }
    public var recordingPauseDetectorDirectory: URL? { bundle.directory }
    private let features: CohereFeatures
    private let language: String
    private let batchSize: Int
    private let concurrency: Int
    private var decoder: CohereCPUDecoder?
    private var graphDecoder: CohereGraphDecoder?
    private let decoderPlacement: CohereDecoderPlacement
    private let reuseDecoderOutputs: Bool
    private var functions: [String: InferenceFunction] = [:]
    private var busy = false
    private let progress: (@Sendable (GranitePreparationProgress) async -> Void)?
    private let timing: (@Sendable (String, Double) -> Void)?
    private let signposter = OSSignposter(subsystem: "Glade", category: "Cohere")

    public init(
      bundle: CohereModelBundle, language: String = "en", batchSize: Int = 8,
      encoderConcurrency: Int = 2, decoderPlacement: CohereDecoderPlacement = .ane,
      reuseDecoderOutputs: Bool = true,
      preparationProgress: (@Sendable (GranitePreparationProgress) async -> Void)? = nil,
      stageTiming: (@Sendable (String, Double) -> Void)? = nil
    ) throws {
      guard (1...32).contains(batchSize), (1...4).contains(encoderConcurrency),
        ["en", "fr", "de", "es", "it", "pt", "nl", "pl", "el", "ar", "ja", "zh", "vi", "ko"]
          .contains(language)
      else {
        throw GraniteError.invalidBundle("invalid Cohere scheduling or language")
      }
      self.bundle = bundle
      self.language = language
      self.batchSize = batchSize
      self.decoderPlacement = decoderPlacement
      self.reuseDecoderOutputs = reuseDecoderOutputs
      concurrency = encoderConcurrency
      progress = preparationProgress
      timing = stageTiming
      features = try CohereFeatures(directory: bundle.directory)
    }

    public func unload() {
      functions.removeAll()
      decoder = nil
      graphDecoder = nil
    }

    public func prepare() async throws {
      let names = ["subsampling"] + (0..<(bundle.stageBoundaries.count - 1)).map { "encoder_\($0)" }
      for (i, name) in names.enumerated() {
        if bundle.frameBuckets.allSatisfy({ functions["\(name)/\($0)"] != nil }) { continue }
        try Task.checkCancellation()
        let begin = ProcessInfo.processInfo.systemUptime
        await progress?(
          .init(
            asset: name, completedAssets: i,
            totalAssets: names.count + (decoderPlacement == .cpu ? 0 : 2),
            functionCount: bundle.frameBuckets.count, phase: .starting, seconds: 0))
        let progress = progress
        let total = names.count + (decoderPlacement == .cpu ? 0 : 2)
        let count = bundle.frameBuckets.count
        let loaded = try await CoreAIModelAsset.loadFunctions(
          asset: CoreAIModelAsset.required(in: bundle.directory, named: name),
          options: SpecializationOptions(preferredComputeUnitKind: .neuralEngine),
          names: bundle.frameBuckets.map { "frames_\($0)" },
          onRetry: { detail in
            await progress?(
              .init(
                asset: name, completedAssets: i, totalAssets: total, functionCount: count,
                phase: .retrying, seconds: ProcessInfo.processInfo.systemUptime - begin,
                detail: detail))
          })
        for s in bundle.frameBuckets {
          functions["\(name)/\(s)"] = loaded["frames_\(s)"]
        }
        await progress?(
          .init(
            asset: name, completedAssets: i + 1,
            totalAssets: names.count + (decoderPlacement == .cpu ? 0 : 2),
            functionCount: bundle.frameBuckets.count,
            phase: .ready, seconds: ProcessInfo.processInfo.systemUptime - begin))
      }
      if decoder == nil {
        decoder = try CohereCPUDecoder(
          directory: bundle.directory, embeddingsOnly: decoderPlacement != .cpu)
      }
      if decoderPlacement != .cpu && graphDecoder == nil {
        graphDecoder = try await CohereGraphDecoder(
          directory: bundle.directory, placement: decoderPlacement,
          reuseOutputs: reuseDecoderOutputs, completedAssets: bundle.stageBoundaries.count,
          progress: progress)
      }
    }

    public func encode(pcm: [Float]) async throws -> CohereEncodedChunk {
      guard !busy else { throw GraniteError.invalidBundle("Cohere runtime is busy") }
      busy = true
      defer { busy = false }
      try await prepare()
      return try await encodeChunk(pcm)
    }

    public func decode(chunks: [CohereEncodedChunk]) async throws -> [GraniteTranscript] {
      guard !busy else { throw GraniteError.invalidBundle("Cohere runtime is busy") }
      busy = true
      defer { busy = false }
      return try await decodeChunks(chunks)
    }

    public func transcribe(pcm: [Float]) async throws -> GraniteTranscript {
      try await transcribeBatch(pcm: [pcm])[0]
    }

    public func transcribeBatch(pcm: [[Float]]) async throws -> [GraniteTranscript] {
      guard !busy, (1...32).contains(pcm.count) else {
        throw GraniteError.invalidBundle("invalid Cohere batch")
      }
      busy = true
      defer { busy = false }
      try await prepare()
      let chunks = try await withThrowingTaskGroup(of: (Int, CohereEncodedChunk).self) { group in
        let initial = min(concurrency, pcm.count)
        for i in 0..<initial { group.addTask { (i, try await self.encodeChunk(pcm[i])) } }
        var next = initial
        var results: [(Int, CohereEncodedChunk)] = []
        while let result = try await group.next() {
          results.append(result)
          if next < pcm.count {
            let i = next
            next += 1
            group.addTask { (i, try await self.encodeChunk(pcm[i])) }
          }
        }
        return results.sorted { $0.0 < $1.0 }.map(\.1)
      }
      return try await decodeChunks(chunks)
    }

    private func decodeChunks(_ chunks: [CohereEncodedChunk]) async throws -> [GraniteTranscript] {
      if decoder == nil {
        decoder = try CohereCPUDecoder(
          directory: bundle.directory, embeddingsOnly: decoderPlacement != .cpu)
      }
      let begin = ProcessInfo.processInfo.systemUptime
      let interval = signposter.beginInterval("Cohere decoder", id: signposter.makeSignpostID())
      defer { signposter.endInterval("Cohere decoder", interval) }
      let ids: [[Int]]
      if decoderPlacement == .cpu {
        ids = try decoder!.decode(
          chunks.map { .init(values: $0.values, frames: $0.frames, capacity: $0.capacity) },
          language: language)
      } else {
        if graphDecoder == nil {
          graphDecoder = try await CohereGraphDecoder(
            directory: bundle.directory, placement: decoderPlacement,
            reuseOutputs: reuseDecoderOutputs, completedAssets: bundle.stageBoundaries.count,
            progress: progress)
        }
        ids = try await graphDecoder!.decode(chunks, weights: decoder!, language: language)
      }
      timing?("decoder", ProcessInfo.processInfo.systemUptime - begin)
      return zip(chunks, ids).map { chunk, tokens in
        GraniteTranscript(
          text: decoder!.text(tokens), tokenIDs: tokens,
          audioSeconds: Double(chunk.sampleCount) / 16000)
      }
    }

    private func encodeChunk(_ pcm: [Float]) async throws -> CohereEncodedChunk {
      let start = ProcessInfo.processInfo.systemUptime
      guard !pcm.isEmpty, Double(pcm.count) / 16000 <= maximumAudioSeconds else {
        throw GraniteError.invalidBundle(
          "Cohere chunk must be nonempty and at most \(maximumAudioSeconds) seconds")
      }
      let inputSamples = pcm.count < 320 ? pcm + [Float](repeating: 0, count: 320 - pcm.count) : pcm
      let mel = try features.extract(inputSamples)
      let validMel = inputSamples.count / 160
      let frames = (validMel + 7) / 8
      guard let capacity = bundle.frameBuckets.first(where: { $0 * 8 >= mel.count / 128 }) else {
        throw GraniteError.invalidBundle("Cohere input exceeds the available shape")
      }
      var packed = [Float16](repeating: 0, count: 128 * capacity * 8)
      for t in 0..<(mel.count / 128) {
        for c in 0..<128 { packed[c * capacity * 8 + t] = Float16(mel[t * 128 + c]) }
      }
      var input = ["mel": Self.array(packed, shape: [1, 1, 128, capacity * 8])]
      for (i, d) in [2, 4, 8].enumerated() {
        let mask = (0..<(capacity * 8 / d)).map { Float16($0 < (validMel + d - 1) / d ? 1 : 0) }
        input["mask\(i+1)"] = Self.array(mask, shape: [1, 1, capacity * 8 / d, 1])
      }
      timing?("frontend", ProcessInfo.processInfo.systemUptime - start)
      var hidden = try await run("subsampling", capacity, input)
      let mask = Self.array(
        (0..<capacity).map { Float16($0 < frames ? 1 : 0) }, shape: [1, 1, 1, capacity])
      for i in 0..<(bundle.stageBoundaries.count - 1) {
        hidden = try await run("encoder_\(i)", capacity, ["hidden": hidden, "valid": mask])
      }
      let values = Self.read(hidden)
      guard values.allSatisfy(\.isFinite) else { throw GraniteError.nonfiniteOutput }
      return .init(values: values, frames: frames, capacity: capacity, sampleCount: pcm.count)
    }

    private func run(_ name: String, _ capacity: Int, _ inputs: [String: NDArray]) async throws
      -> NDArray
    {
      try Task.checkCancellation()
      guard let function = functions["\(name)/\(capacity)"] else {
        throw GraniteError.missingOutput(name)
      }
      let start = ProcessInfo.processInfo.systemUptime
      let interval = signposter.beginInterval(
        "Cohere encoder", id: signposter.makeSignpostID(), "\(name,privacy:.public)")
      defer { signposter.endInterval("Cohere encoder", interval) }
      var result = try await function.run(inputs: inputs)
      timing?(name, ProcessInfo.processInfo.systemUptime - start)
      guard let output = result.remove("hidden")?.ndArray, output.scalarType == .float16 else {
        throw GraniteError.missingOutput(name)
      }
      return output
    }
    private static func array(_ values: [Float16], shape: [Int]) -> NDArray {
      var a = NDArray(shape: shape, scalarType: .float16)
      var view = a.mutableView(as: Float16.self)
      values.withUnsafeBufferPointer { view.copyElements(fromContentsOf: $0) }
      return a
    }
    private static func read(_ a: NDArray) -> [Float] {
      a.view(as: Float16.self).withUnsafePointer { p, shape, strides in
        var out: [Float] = []
        out.reserveCapacity(shape[0] * shape[1] * shape[2] * shape[3])
        for b in 0..<shape[0] {
          for c in 0..<shape[1] {
            for h in 0..<shape[2] {
              for t in 0..<shape[3] {
                out.append(
                  Float(p[b * strides[0] + c * strides[1] + h * strides[2] + t * strides[3]]))
              }
            }
          }
        }
        return out
      }
    }
  }
#endif
