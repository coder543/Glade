#if canImport(CoreAI)
  import CoreAI
  import Foundation
  import os

  /// Specialized CTC pipeline. Fused stage outputs remain NDArrays; only input
  /// features and the eight partition winners cross the CPU boundary.
  public actor TurboCTCTranscriber: STTBatchTranscribing {
    public nonisolated let bundle: TurboCTCModelBundle
    private let features = TurboCTCFeatures()
    private let decoder: TurboCTCTokenDecoder
    private var functions: [String: InferenceFunction] = [:]
    private var busy = false
    private nonisolated let encoderConcurrency: Int
    private let preparationProgress: (@Sendable (STTPreparationProgress) async -> Void)?
    private let diagnosticOutput: (@Sendable (String, String, [Float16]) throws -> Void)?
    private let stageTiming: (@Sendable (String, Double) -> Void)?
    private let signposter = OSSignposter(subsystem: "Glade", category: "TurboCTC")
    public nonisolated var maximumAudioSeconds: Double { bundle.maximumAudioSeconds }
    public nonisolated var maximumChunkSeconds: Double { min(60, maximumAudioSeconds) }
    // Keep the bounded queue supplied across chunk boundaries without retaining
    // the entire recording. At the default this is at most eight 60-second chunks.
    public nonisolated var recordingBatchSize: Int { encoderConcurrency * 4 }

    public init(
      bundle: TurboCTCModelBundle,
      encoderConcurrency: Int = 2,
      preparationProgress: (@Sendable (STTPreparationProgress) async -> Void)? = nil,
      diagnosticOutput: (@Sendable (String, String, [Float16]) throws -> Void)? = nil,
      stageTiming: (@Sendable (String, Double) -> Void)? = nil
    ) throws {
      self.bundle = bundle
      guard (1...4).contains(encoderConcurrency) else {
        throw STTError.invalidInput("TurboCTC encoder concurrency must be 1...4")
      }
      self.encoderConcurrency = encoderConcurrency
      self.preparationProgress = preparationProgress
      self.diagnosticOutput = diagnosticOutput
      self.stageTiming = stageTiming
      decoder = try TurboCTCTokenDecoder(
        data: Data(contentsOf: bundle.directory.appendingPathComponent("tokenizer.json")))
    }

    public func unload() async { functions.removeAll() }

    public func prepare() async throws {
      for (index, name) in bundle.modelNames.enumerated() {
        try Task.checkCancellation()
        if bundle.frameBuckets.allSatisfy({ functions["\(name)/frames_\($0)"] != nil }) { continue }
        await preparationProgress?(
          .init(
            asset: name, completedAssets: index, totalAssets: bundle.modelNames.count,
            functionCount: bundle.frameBuckets.count, phase: .starting, seconds: 0))
        let begin = ProcessInfo.processInfo.systemUptime
        let asset = try CoreAIModelAsset.required(in: bundle.directory, named: name)
        let options = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
        let loaded = try await CoreAIModelAsset.loadFunctions(
          asset: asset, options: options,
          names: bundle.frameBuckets.map { "frames_\($0)" }
        ) { message in
          await preparationProgress?(
            .init(
              asset: name, completedAssets: index, totalAssets: bundle.modelNames.count,
              functionCount: bundle.frameBuckets.count, phase: .retrying,
              seconds: ProcessInfo.processInfo.systemUptime - begin, detail: message))
        }
        for (entry, function) in loaded { functions[name + "/" + entry] = function }
        await preparationProgress?(
          .init(
            asset: name, completedAssets: index + 1, totalAssets: bundle.modelNames.count,
            functionCount: bundle.frameBuckets.count, phase: .ready,
            seconds: ProcessInfo.processInfo.systemUptime - begin))
      }
    }

    public func transcribe(pcm pcm16k: STTMono16kPCM) async throws -> STTTranscript {
      let pcm = pcm16k.samples
      guard !busy else {
        throw STTError.busy
      }
      busy = true
      defer { busy = false }
      return try await transcribeChunk(pcm: pcm)
    }

    /// Schedule independent, unchanged chunks while preserving result order.
    /// Each call owns its input/output tensors; only prepared functions are shared.
    public func transcribeBatch(pcm pcm16k: [STTMono16kPCM]) async throws -> [STTTranscript] {
      let pcm = pcm16k.map(\.samples)
      guard !busy else { throw STTError.busy }
      guard (1...32).contains(pcm.count) else {
        throw STTError.invalidInput("TurboCTC batch requires 1...32 chunks")
      }
      busy = true
      defer { busy = false }
      guard pcm.allSatisfy({ $0.count <= Int(maximumAudioSeconds * 16000) }) else {
        throw STTError.inputTooLong
      }
      try await prepare()
      return try await withThrowingTaskGroup(of: (Int, STTTranscript).self) { group in
        let initial = min(encoderConcurrency, pcm.count)
        for index in 0..<initial {
          group.addTask { (index, try await self.transcribeChunk(pcm: pcm[index], prepared: true)) }
        }
        var next = initial
        var results: [(Int, STTTranscript)] = []
        while let result = try await group.next() {
          results.append(result)
          if next < pcm.count {
            let index = next
            group.addTask {
              (index, try await self.transcribeChunk(pcm: pcm[index], prepared: true))
            }
            next += 1
          }
        }
        return results.sorted { $0.0 < $1.0 }.map(\.1)
      }
    }

    private func transcribeChunk(pcm: [Float], prepared: Bool = false) async throws
      -> STTTranscript
    {
      guard pcm.count <= Int(maximumAudioSeconds * 16000) else { throw STTError.inputTooLong }
      try Task.checkCancellation()
      let featureInterval = signposter.beginInterval(
        "TurboCTC frontend", id: signposter.makeSignpostID())
      let featureStart = stageTiming == nil ? 0 : ProcessInfo.processInfo.systemUptime
      let mel: [Float]
      do { mel = try features.extract(STTMono16kPCM(trustedSamples: pcm)) } catch {
        signposter.endInterval("TurboCTC frontend", featureInterval)
        throw error
      }
      signposter.endInterval("TurboCTC frontend", featureInterval)
      stageTiming?("frontend", ProcessInfo.processInfo.systemUptime - featureStart)
      let frames = mel.count / 320
      guard frames >= 4 else {
        return STTTranscript(text: "", audioSeconds: Double(pcm.count) / 16000)
      }
      guard let capacity = bundle.frameBuckets.first(where: { $0 >= frames }) else {
        throw STTError.inputTooLong
      }
      if !prepared { try await prepare() }
      var packed = [Float16](repeating: 0, count: 320 * capacity)
      for t in 0..<frames {
        for c in 0..<320 { packed[c * capacity + t] = Float16(mel[t * 320 + c]) }
      }
      var hidden = Self.array(packed, channels: 320, positions: capacity)
      for (stage, name) in bundle.modelNames.enumerated() {
        try Task.checkCancellation()
        let divisor = 1 << min(bundle.stageBoundaries[stage], 2)
        let width = capacity / divisor
        let count = frames / divisor
        var mask = [Float16](repeating: 0, count: width)
        for i in 0..<count { mask[i] = 1 }
        let valid = Self.array(mask, channels: 1, positions: width)
        guard let function = functions["\(name)/frames_\(capacity)"] else {
          throw STTError.missingOutput(name)
        }
        let interval = signposter.beginInterval(
          "TurboCTC stage", id: signposter.makeSignpostID(), "\(name, privacy: .public)")
        let stageStart = stageTiming == nil ? 0 : ProcessInfo.processInfo.systemUptime
        var result: InferenceFunction.Outputs
        do { result = try await function.run(inputs: ["hidden": hidden, "valid": valid]) } catch {
          signposter.endInterval("TurboCTC stage", interval)
          throw STTError.stageFailed(name, error.localizedDescription)
        }
        signposter.endInterval("TurboCTC stage", interval)
        stageTiming?(name, ProcessInfo.processInfo.systemUptime - stageStart)
        if stage == bundle.modelNames.count - 1 {
          guard let scores = result.remove("scores")?.ndArray,
            let indices = result.remove("indices")?.ndArray
          else { throw STTError.missingOutput(name) }
          guard scores.scalarType == .float16, indices.scalarType == .float16 else {
            throw STTError.stageFailed(
              "TurboCTC head", "must return FP16 scores and local indices")
          }
          let s = Self.read(scores)
          let ids = Self.read(indices)
          try diagnosticOutput?(name, "scores", s)
          try diagnosticOutput?(name, "indices", ids)
          let winners = try STTCTC.winners(
            scores: s, indices: ids, positions: capacity / 4,
            partitionSize: 2048, vocabularySize: 16384)
          let aligned = STTCTC.alignedCollapse(Array(winners.prefix(frames / 4)), blank: 0)
          let duration = Double(pcm.count) / 16000
          let tokenTimings = try STTWordAlignment.tokens(
            ids: aligned.tokens, starts: aligned.starts, ends: aligned.ends,
            frameSeconds: 0.08, audioSeconds: duration)
          return STTTranscript(
            text: try decoder.decode(aligned.tokens), tokenIDs: aligned.tokens,
            audioSeconds: duration,
            wordTimings: try decoder.wordTimings(tokenTimings), tokenTimings: tokenTimings)
        }
        guard let output = result.remove("hidden")?.ndArray else {
          throw STTError.missingOutput(name)
        }
        guard output.scalarType == .float16 else {
          throw STTError.stageFailed("TurboCTC", "hidden states must be FP16")
        }
        hidden = output
        if let diagnosticOutput { try diagnosticOutput(name, "hidden", Self.read(output)) }
      }
      throw STTError.missingOutput("TurboCTC CTC head")
    }

    private static func array(_ values: [Float16], channels: Int, positions: Int) -> NDArray {
      var array = NDArray(shape: [1, channels, 1, positions], scalarType: .float16)
      var view = array.mutableView(as: Float16.self)
      values.withUnsafeBufferPointer { view.copyElements(fromContentsOf: $0) }
      return array
    }

    private static func read(_ array: NDArray) -> [Float16] {
      array.view(as: Float16.self).withUnsafePointer { p, shape, strides in
        var result = [Float16]()
        result.reserveCapacity(shape[0] * shape[1] * shape[2] * shape[3])
        for b in 0..<shape[0] {
          for c in 0..<shape[1] {
            for h in 0..<shape[2] {
              let base = b * strides[0] + c * strides[1] + h * strides[2]
              if strides[3] == 1 {
                result.append(contentsOf: UnsafeBufferPointer(start: p + base, count: shape[3]))
              } else {
                for w in 0..<shape[3] { result.append(p[base + w * strides[3]]) }
              }
            }
          }
        }
        return result
      }
    }
  }
#endif
