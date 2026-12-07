#if canImport(CoreAI)
  import CoreAI
  import Foundation
  import os

  public actor CohereTranscriber: GraniteTranscribing, STTBatchTranscribing {
    public let bundle: CohereModelBundle
    public var maximumAudioSeconds: Double { bundle.maximumAudioSeconds }
    public var maximumChunkSeconds: Double { bundle.maximumAudioSeconds }
    public var recordingBatchSize: Int { batchSize }
    public var supportsRecordingVAD: Bool { !bundle.isV2 }
    public var recordingPauseDetectorDirectory: URL? {
      supportsRecordingVAD ? bundle.directory : nil
    }
    private let features: CohereFeatures
    private let language: String
    private let promptKey: String
    private let aligner: CohereWordAligner?
    private let includeWordTimings: Bool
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
      bundle: CohereModelBundle, language: String = "en",
      style: SpeechTranscriptionStyle = .verbatim,
      batchSize: Int? = nil, includeWordTimings: Bool = true,
      encoderConcurrency: Int = 2, decoderPlacement: CohereDecoderPlacement = .ane,
      reuseDecoderOutputs: Bool = true,
      preparationProgress: (@Sendable (GranitePreparationProgress) async -> Void)? = nil,
      stageTiming: (@Sendable (String, Double) -> Void)? = nil
    ) throws {
      let languageCode = bundle.isV2 ? CohereModelBundle.languageCode(language) : language
      let requestedBatch = batchSize ?? bundle.recordingBatchSize
      guard (1...32).contains(requestedBatch), (1...4).contains(encoderConcurrency),
        CohereModelBundle.languages.contains(languageCode)
          || (bundle.isV2 && languageCode == "auto"),
        bundle.isV2 ? decoderPlacement != .cpu : style == .verbatim
      else {
        throw GraniteError.invalidBundle("invalid Cohere scheduling or language")
      }
      self.bundle = bundle
      self.language = languageCode
      promptKey = bundle.isV2 ? "\(style.rawValue)/\(languageCode)" : languageCode
      self.includeWordTimings = bundle.isV2 && includeWordTimings
      aligner = try bundle.timing.flatMap { config in
        includeWordTimings
          ? try CohereWordAligner(directory: bundle.directory, config: config) : nil
      }
      self.batchSize = min(requestedBatch, bundle.decoderGraph?.batches.last ?? requestedBatch)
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

    private var encoderAssetCount: Int {
      bundle.stageBoundaries.count + (includeWordTimings ? 2 : 0)
    }

    public func prepare() async throws {
      let names =
        includeWordTimings
        ? bundle.encoderNames
        : bundle.encoderNames.filter { !$0.hasPrefix("word_") }
      try await prepareEncoder(names, total: names.count + (decoderPlacement == .cpu ? 0 : 2))
      if decoder == nil {
        decoder = try CohereCPUDecoder(
          directory: bundle.directory, embeddingsOnly: decoderPlacement != .cpu,
          usesRotary: bundle.isV2)
      }
      if decoderPlacement != .cpu && graphDecoder == nil {
        graphDecoder = try await CohereGraphDecoder(
          bundle: bundle, placement: decoderPlacement,
          reuseOutputs: reuseDecoderOutputs, maximumBatch: batchSize,
          completedAssets: encoderAssetCount,
          progress: progress)
      }
    }

    private func prepareEncoder(_ names: [String], total: Int) async throws {
      for (i, name) in names.enumerated() {
        if bundle.frameBuckets.allSatisfy({ functions["\(name)/\($0)"] != nil }) { continue }
        try Task.checkCancellation()
        let begin = ProcessInfo.processInfo.systemUptime
        await progress?(
          .init(
            asset: name, completedAssets: i,
            totalAssets: total,
            functionCount: bundle.frameBuckets.count, phase: .starting, seconds: 0))
        let progress = progress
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
            totalAssets: total,
            functionCount: bundle.frameBuckets.count,
            phase: .ready, seconds: ProcessInfo.processInfo.systemUptime - begin))
      }
    }

    fileprivate func prepareAlignment() async throws {
      guard !busy else { throw GraniteError.invalidBundle("Cohere runtime is busy") }
      busy = true
      defer { busy = false }
      try await prepareAlignmentEncoder()
    }

    fileprivate func unloadAlignment() throws {
      guard !busy else { throw GraniteError.invalidBundle("Cohere runtime is busy") }
      unload()
    }

    private func prepareAlignmentEncoder() async throws {
      guard aligner != nil else {
        throw GraniteError.invalidBundle("Cohere bundle does not provide forced alignment")
      }
      let names = bundle.alignmentModelNames
      try await prepareEncoder(names, total: names.count)
    }

    fileprivate func align(pcm: [Float], transcript: String, language: String) async throws
      -> [STTWordTiming]
    {
      guard !busy else { throw GraniteError.invalidBundle("Cohere runtime is busy") }
      busy = true
      defer { busy = false }
      try await prepareAlignmentEncoder()
      let chunk = try await encodeChunk(pcm, alignmentOnly: true)
      guard let scores = chunk.timingScores else {
        throw GraniteError.missingOutput("Cohere timing scores")
      }
      guard
        let words = aligner?.align(
          text: transcript, language: language, scores: scores, duration: Double(pcm.count) / 16000)
      else {
        throw GraniteError.invalidBundle("Cohere could not align the supplied text to the audio")
      }
      return words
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
      let limit = bundle.isV2 ? batchSize : pcm.count
      var transcripts: [GraniteTranscript] = []
      for first in stride(from: 0, to: pcm.count, by: limit) {
        let inputs = Array(pcm[first..<min(first + limit, pcm.count)])
        let encoded = try await encodeBatch(inputs)
        transcripts += try await decodeChunks(encoded)
      }
      return transcripts
    }

    private func encodeBatch(_ pcm: [[Float]]) async throws -> [CohereEncodedChunk] {
      try await withThrowingTaskGroup(of: (Int, CohereEncodedChunk).self) { group in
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
    }

    private func decodeChunks(_ chunks: [CohereEncodedChunk]) async throws -> [GraniteTranscript] {
      if decoder == nil {
        decoder = try CohereCPUDecoder(
          directory: bundle.directory, embeddingsOnly: decoderPlacement != .cpu,
          usesRotary: bundle.isV2)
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
            bundle: bundle, placement: decoderPlacement,
            reuseOutputs: reuseDecoderOutputs, maximumBatch: batchSize,
            completedAssets: encoderAssetCount,
            progress: progress)
        }
        let graph = graphDecoder!
        let weights = decoder!
        let limit = graph.batches.last!
        var decoded: [[Int]] = []
        for start in stride(from: 0, to: chunks.count, by: limit) {
          decoded += try await graph.decode(
            Array(chunks[start..<min(chunks.count, start + limit)]),
            weights: weights, language: promptKey, stageTiming: timing)
        }
        ids = decoded
      }
      timing?("decoder", ProcessInfo.processInfo.systemUptime - begin)
      return zip(chunks, ids).map { chunk, tokens in
        let text = decoder!.text(tokens)
        let duration = Double(chunk.sampleCount) / 16000
        let words = chunk.timingScores.flatMap {
          aligner?.align(text: text, language: language, scores: $0, duration: duration)
        }
        return GraniteTranscript(
          text: text, tokenIDs: tokens, audioSeconds: duration, wordTimings: words)
      }
    }

    private func encodeChunk(_ pcm: [Float], alignmentOnly: Bool = false) async throws
      -> CohereEncodedChunk
    {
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
      var timestamps: NDArray?
      var boundaries: NDArray?
      for i in 0..<(bundle.stageBoundaries.count - 1) {
        hidden = try await run("encoder_\(i)", capacity, ["hidden": hidden, "valid": mask])
        if includeWordTimings, let timing = bundle.timing {
          if i == timing.timestamp_stage {
            timestamps = try await run(
              "word_timestamp", capacity, ["input": hidden], outputName: "logits")
          }
          if i == timing.boundary_stage {
            let melMask = Self.array(
              (0..<(capacity * 8)).map { Float16($0 < validMel ? 1 : 0) },
              shape: [1, 1, 1, capacity * 8])
            boundaries = try await run(
              "word_boundary", capacity,
              ["hidden": hidden, "mel": input["mel"]!, "mask": melMask], outputName: "logits")
            if alignmentOnly { break }
          }
        }
      }
      let values = alignmentOnly ? [] : Self.read(hidden)
      guard values.allSatisfy(\.isFinite) else { throw GraniteError.nonfiniteOutput }
      let scores: CohereTimingScores?
      if let timestamps, let boundaries, let config = bundle.timing {
        scores = try CohereTimingScores(
          ctc: Self.read(timestamps, channels: config.classes, validFrames: frames),
          boundaries: Self.read(boundaries, channels: 2, validFrames: validMel),
          frames: frames, melFrames: validMel)
      } else {
        scores = nil
      }
      return .init(
        values: values, frames: frames, capacity: capacity, sampleCount: pcm.count,
        timingScores: scores)
    }

    private func run(
      _ name: String, _ capacity: Int, _ inputs: [String: NDArray], outputName: String = "hidden"
    ) async throws -> NDArray {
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
      guard let output = result.remove(outputName)?.ndArray, output.scalarType == .float16 else {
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
    private static func read(_ a: NDArray, channels: Int, validFrames: Int) throws -> [Float16] {
      try a.view(as: Float16.self).withUnsafePointer { p, shape, strides in
        guard shape.count == 4, shape[0] == 1, shape[1] == channels, shape[2] == 1,
          validFrames > 0, validFrames <= shape[3]
        else { throw GraniteError.missingOutput("Cohere timing scores") }
        let frames = validFrames
        var result = [Float16](repeating: 0, count: channels * frames)
        result.withUnsafeMutableBufferPointer { buffer in
          for channel in 0..<channels {
            let source = p + channel * strides[1]
            let target = buffer.baseAddress! + channel * frames
            if strides[3] == 1 {
              target.update(from: source, count: frames)
            } else {
              for frame in 0..<frames { target[frame] = source[frame * strides[3]] }
            }
          }
        }
        return result
      }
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

  struct CohereForcedAligner: STTForcedAligning {
    let runtime: CohereTranscriber
    var maximumAudioSeconds: Double { get async { await runtime.maximumAudioSeconds } }

    func isLanguageQualified(_ language: String) async -> Bool {
      ["en", "fr", "nl"].contains(CohereModelBundle.languageCode(language))
    }

    func prepare() async throws {
      try await runtime.prepareAlignment()
    }

    func unload() async throws {
      try await runtime.unloadAlignment()
    }

    func wordTimings(pcm: [Float], transcript: String, language: String) async throws
      -> [STTWordTiming]
    {
      let code = CohereModelBundle.languageCode(language)
      guard CohereModelBundle.languages.contains(code) || code == "auto" else {
        throw GraniteError.invalidBundle("unsupported Cohere alignment language")
      }
      return try await runtime.align(pcm: pcm, transcript: transcript, language: code)
    }
  }
#endif
