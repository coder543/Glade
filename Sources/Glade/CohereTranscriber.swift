#if canImport(CoreAI)
  import CoreAI
  import Foundation
  import os

  public actor CohereTranscriber: STTTranscribing, STTBatchTranscribing {
    public nonisolated let bundle: CohereModelBundle
    public nonisolated var maximumAudioSeconds: Double { bundle.maximumAudioSeconds }
    public nonisolated var maximumChunkSeconds: Double { bundle.maximumAudioSeconds }
    public nonisolated var recordingBatchSize: Int {
      if bundle.isV2 && bundle.usesHostTimestampProjection
        && bundle.decoderGraph?.usesPerLaneControls == true && batchSize > 1
      {
        return 64
      }
      return batchSize
    }
    public nonisolated var supportsRecordingVAD: Bool { !bundle.isV2 }
    public nonisolated var recordingPauseDetectorDirectory: URL? {
      supportsRecordingVAD ? bundle.directory : nil
    }
    private let features: CohereFeatures
    private let language: String
    private let promptKey: String
    private let aligner: CohereWordAligner?
    private let includeWordTimings: Bool
    private nonisolated let batchSize: Int
    private let concurrency: Int
    private var decoder: CohereCPUDecoder?
    private var graphDecoder: CohereGraphDecoder?
    private let decoderPlacement: CohereDecoderPlacement
    private let reuseDecoderOutputs: Bool
    private var functions: [String: InferenceFunction] = [:]
    private var busy = false
    private let progress: (@Sendable (STTPreparationProgress) async -> Void)?
    private let timing: (@Sendable (String, Double) -> Void)?
    private let signposter = OSSignposter(subsystem: "Glade", category: "Cohere")

    public init(
      bundle: CohereModelBundle, language: GladeLanguage = .english,
      style: SpeechTranscriptionStyle = .verbatim,
      batchSize: Int? = nil, includeWordTimings: Bool = true,
      encoderConcurrency: Int? = nil, decoderPlacement: CohereDecoderPlacement = .ane,
      reuseDecoderOutputs: Bool = true,
      preparationProgress: (@Sendable (STTPreparationProgress) async -> Void)? = nil,
      stageTiming: (@Sendable (String, Double) -> Void)? = nil
    ) throws {
      let languageCode = language.isAutomatic ? "auto" : language.code
      guard CohereModelBundle.languages.contains(languageCode)
        || (bundle.isV2 && languageCode == "auto")
      else {
        throw STTError.unsupportedLanguage(
          "unsupported Cohere language \(language.identifier)")
      }
      let requestedBatch = batchSize ?? bundle.recordingBatchSize
      let requestedConcurrency = encoderConcurrency ?? (bundle.isV2 ? 4 : 2)
      guard (1...32).contains(requestedBatch), (1...4).contains(requestedConcurrency) else {
        throw STTError.invalidInput("invalid Cohere batch or encoder concurrency")
      }
      guard bundle.isV2 ? decoderPlacement != .cpu : style == .verbatim else {
        throw STTError.unsupportedConfiguration(
          "invalid Cohere decoder placement or style for this bundle")
      }
      self.bundle = bundle
      self.language = languageCode
      promptKey = bundle.isV2 ? "\(style.rawValue)/\(languageCode)" : languageCode
      self.includeWordTimings = bundle.isV2 && includeWordTimings
      aligner = try bundle.timing.flatMap { config in
        includeWordTimings
          ? try CohereWordAligner(
            directory: bundle.directory, config: config, encoderWidth: bundle.encoderWidth) : nil
      }
      self.batchSize = min(requestedBatch, bundle.decoderGraph?.batches.last ?? requestedBatch)
      self.decoderPlacement = decoderPlacement
      self.reuseDecoderOutputs = reuseDecoderOutputs
      concurrency = requestedConcurrency
      progress = preparationProgress
      timing = stageTiming
      features = try CohereFeatures(directory: bundle.directory)
    }

    public func unload() async {
      functions.removeAll()
      decoder = nil
      graphDecoder = nil
    }

    private var encoderAssetCount: Int {
      bundle.stageBoundaries.count
        + (includeWordTimings ? (bundle.usesHostTimestampProjection ? 1 : 2) : 0)
    }

    private struct PreparationJob: Sendable {
      let name: String
      let asset: URL
      let options: SpecializationOptions
      let entryNames: [String]
      let isDecoder: Bool
    }

    private static func preparationPriority(_ name: String) -> Int {
      if name == "encoder_0" { return 0 }
      if name == "decoder_step" { return 1 }
      if name.hasPrefix("encoder_") { return 2 }
      if name == "subsampling" { return 3 }
      if name == "decoder_cross" { return 4 }
      return 5
    }

    public func prepare() async throws {
      let encoderNames =
        includeWordTimings
        ? bundle.encoderNames
        : bundle.encoderNames.filter { !$0.hasPrefix("word_") }
      let needsDecoder = decoderPlacement != .cpu && graphDecoder == nil
      let total = encoderNames.count + (decoderPlacement == .cpu ? 0 : 2)
      let aneOptions = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
      var jobs: [PreparationJob] = []
      var alreadyReady = 0
      for name in encoderNames {
        if bundle.frameBuckets.allSatisfy({ functions["\(name)/\($0)"] != nil }) {
          alreadyReady += 1
          continue
        }
        jobs.append(
          PreparationJob(
            name: name, asset: try CoreAIModelAsset.required(in: bundle.directory, named: name),
            options: aneOptions, entryNames: bundle.frameBuckets.map { "frames_\($0)" },
            isDecoder: false))
      }
      var decoderSpec: CohereGraphDecoder.PreparationSpec?
      if needsDecoder {
        let spec = try CohereGraphDecoder.preparationSpec(
          bundle: bundle, placement: decoderPlacement, maximumBatch: batchSize)
        decoderSpec = spec
        jobs.append(
          PreparationJob(
            name: "decoder_cross",
            asset: try CoreAIModelAsset.required(in: bundle.directory, named: "decoder_cross"),
            options: spec.options, entryNames: spec.crossEntries, isDecoder: true))
        jobs.append(
          PreparationJob(
            name: "decoder_step",
            asset: try CoreAIModelAsset.required(in: bundle.directory, named: "decoder_step"),
            options: spec.options, entryNames: spec.stepEntries, isDecoder: true))
      } else if decoderPlacement != .cpu {
        alreadyReady += 2
      }
      if !jobs.isEmpty {
        // Schedule the two largest assets first so CPU frontend compilation overlaps with ANE backend compilation.
        let ordered = jobs.sorted {
          Self.preparationPriority($0.name) < Self.preparationPriority($1.name)
        }
        let progress = self.progress
        let loaded = try await runPreparationJobs(
          ordered, total: total, initialCompleted: alreadyReady, maxConcurrency: 2,
          progress: progress)
        for job in ordered where !job.isDecoder {
          guard let fns = loaded[job.name] else { continue }
          for s in bundle.frameBuckets {
            functions["\(job.name)/\(s)"] = fns["frames_\(s)"]
          }
        }
        if let spec = decoderSpec,
          let cross = loaded["decoder_cross"], let step = loaded["decoder_step"]
        {
          graphDecoder = CohereGraphDecoder(
            spec: spec, reuseOutputs: reuseDecoderOutputs, loadedCross: cross, loadedStep: step)
        }
      }
      if decoder == nil {
        decoder = try CohereCPUDecoder(
          directory: bundle.directory, embeddingsOnly: decoderPlacement != .cpu,
          usesRotary: bundle.isV2)
      }
    }

    private func runPreparationJobs(
      _ jobs: [PreparationJob], total: Int, initialCompleted: Int, maxConcurrency: Int,
      progress: (@Sendable (STTPreparationProgress) async -> Void)?
    ) async throws -> [String: [String: InferenceFunction]] {
      var results: [String: [String: InferenceFunction]] = [:]
      var completed = initialCompleted
      try await withThrowingTaskGroup(
        of: (String, [String: InferenceFunction], Int, Double).self
      ) { group in
        var next = 0
        func submit(_ job: PreparationJob) async {
          let completedSnapshot = completed
          await progress?(
            .init(
              asset: job.name, completedAssets: completedSnapshot, totalAssets: total,
              functionCount: job.entryNames.count, phase: .starting, seconds: 0))
          group.addTask {
            try Task.checkCancellation()
            let begin = ProcessInfo.processInfo.systemUptime
            let fns = try await CoreAIModelAsset.loadFunctions(
              asset: job.asset, options: job.options, names: job.entryNames,
              onRetry: { detail in
                await progress?(
                  .init(
                    asset: job.name, completedAssets: completedSnapshot, totalAssets: total,
                    functionCount: job.entryNames.count, phase: .retrying,
                    seconds: ProcessInfo.processInfo.systemUptime - begin, detail: detail))
              })
            return (
              job.name, fns, job.entryNames.count, ProcessInfo.processInfo.systemUptime - begin
            )
          }
        }
        let initial = min(maxConcurrency, jobs.count)
        while next < initial {
          await submit(jobs[next])
          next += 1
        }
        while let (name, fns, count, seconds) = try await group.next() {
          results[name] = fns
          completed += 1
          await progress?(
            .init(
              asset: name, completedAssets: completed, totalAssets: total,
              functionCount: count, phase: .ready, seconds: seconds))
          if next < jobs.count {
            await submit(jobs[next])
            next += 1
          }
        }
      }
      return results
    }

    private func prepareEncoder(_ names: [String], total: Int) async throws {
      let aneOptions = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
      var jobs: [PreparationJob] = []
      var alreadyReady = 0
      for name in names {
        if bundle.frameBuckets.allSatisfy({ functions["\(name)/\($0)"] != nil }) {
          alreadyReady += 1
          continue
        }
        jobs.append(
          PreparationJob(
            name: name, asset: try CoreAIModelAsset.required(in: bundle.directory, named: name),
            options: aneOptions, entryNames: bundle.frameBuckets.map { "frames_\($0)" },
            isDecoder: false))
      }
      guard !jobs.isEmpty else { return }
      let loaded = try await runPreparationJobs(
        jobs, total: total, initialCompleted: alreadyReady, maxConcurrency: 2, progress: progress)
      for job in jobs {
        guard let fns = loaded[job.name] else { continue }
        for s in bundle.frameBuckets {
          functions["\(job.name)/\(s)"] = fns["frames_\(s)"]
        }
      }
    }

    fileprivate func prepareAlignment() async throws {
      try requireIdle(&busy, STTError.busy)
      defer { busy = false }
      try await prepareAlignmentEncoder()
    }

    fileprivate func unloadAlignment() async throws {
      guard !busy else { throw STTError.busy }
      try await unload()
    }

    private func prepareAlignmentEncoder() async throws {
      guard aligner != nil else {
        throw STTError.unsupportedConfiguration("Cohere bundle does not provide forced alignment")
      }
      let names = bundle.alignmentModelNames
      try await prepareEncoder(names, total: names.count)
    }

    fileprivate func align(pcm: [Float], transcript: String, language: String) async throws
      -> [STTWordTiming]
    {
      try requireIdle(&busy, STTError.busy)
      defer { busy = false }
      try await prepareAlignmentEncoder()
      let chunk = try await Self.encodeChunkOffActor(
        pcm, alignmentOnly: true, bundle: bundle, features: features,
        includeWordTimings: includeWordTimings, functions: functions,
        timing: timing, signposter: signposter)
      guard let scores = chunk.timingScores else {
        throw STTError.missingOutput("Cohere timing scores")
      }
      guard
        let words = aligner?.align(
          text: transcript, language: language, scores: scores, duration: Double(pcm.count) / 16000)
      else {
        throw STTError.stageFailed("Cohere forced alignment", "aligner returned no timings")
      }
      return words
    }

    package func encode(pcm: [Float]) async throws -> CohereEncodedChunk {
      try requireIdle(&busy, STTError.busy)
      defer { busy = false }
      try await prepare()
      return try await Self.encodeChunkOffActor(
        pcm, alignmentOnly: false, bundle: bundle, features: features,
        includeWordTimings: includeWordTimings, functions: functions,
        timing: timing, signposter: signposter)
    }

    package func decode(chunks: [CohereEncodedChunk]) async throws -> [STTTranscript] {
      try requireIdle(&busy, STTError.busy)
      defer { busy = false }
      return try await decodeChunks(chunks)
    }

    public func transcribe(pcm pcm16k: STTMono16kPCM) async throws -> STTTranscript {
      try await transcribeBatch(pcm: [pcm16k])[0]
    }

    public func transcribeBatch(pcm pcm16k: [STTMono16kPCM]) async throws -> [STTTranscript] {
      try await transcribeBatch(pcm: pcm16k, onChunkEncoded: { _ in }, onChunkCompleted: { _ in })
    }

    public func transcribeBatch(
      pcm pcm16k: [STTMono16kPCM],
      onChunkEncoded: @escaping @Sendable (Int) async -> Void,
      onChunkCompleted: @escaping @Sendable (Int) async -> Void
    ) async throws -> [STTTranscript] {
      let pcm = pcm16k.map(\.samples)
      let maximumCount = bundle.isV2 && bundle.usesHostTimestampProjection ? 128 : 32
      guard !busy else { throw STTError.busy }
      guard (1...maximumCount).contains(pcm.count) else {
        throw STTError.invalidInput("invalid Cohere batch")
      }
      busy = true
      defer { busy = false }
      try await prepare()
      let limit: Int
      if bundle.isV2 && !bundle.usesHostTimestampProjection {
        limit = batchSize
      } else {
        limit = pcm.count
      }
      var transcripts: [STTTranscript] = []
      for first in stride(from: 0, to: pcm.count, by: limit) {
        let inputs = Array(pcm[first..<min(first + limit, pcm.count)])
        let encoded = try await encodeBatch(inputs, onChunkEncoded: { index in
          await onChunkEncoded(first + index)
        })
        transcripts += try await decodeChunks(encoded, onChunkCompleted: { index in
          await onChunkCompleted(first + index)
        })
      }
      return transcripts
    }

    private func encodeBatch(
      _ pcm: [[Float]], onChunkEncoded: (@Sendable (Int) async -> Void)? = nil
    ) async throws -> [CohereEncodedChunk] {
      let bundle = self.bundle
      let features = self.features
      let includeWordTimings = self.includeWordTimings
      let functions = self.functions
      let timing = self.timing
      let signposter = self.signposter
      let concurrency = self.concurrency
      let pipelineStart = ProcessInfo.processInfo.systemUptime
      let encoded = try await withThrowingTaskGroup(of: (Int, CohereEncodedChunk).self) { group in
        let initial = min(concurrency, pcm.count)
        for i in 0..<initial {
          let samples = pcm[i]
          group.addTask {
            (
              i,
              try await Self.encodeChunkOffActor(
                samples, alignmentOnly: false, bundle: bundle, features: features,
                includeWordTimings: includeWordTimings, functions: functions,
                timing: timing, signposter: signposter)
            )
          }
        }
        var next = initial
        var results: [(Int, CohereEncodedChunk)] = []
        results.reserveCapacity(pcm.count)
        // Progress callbacks are chained fire-and-forget: awaiting
        // consumer latency here would stall encoder refills.
        var encodedReportChain: Task<Void, Never>?
        while let result = try await group.next() {
          results.append(result)
          if let onChunkEncoded {
            let previous = encodedReportChain
            let index = result.0
            encodedReportChain = Task {
              await previous?.value
              await onChunkEncoded(index)
            }
          }
          if next < pcm.count {
            let i = next
            let samples = pcm[i]
            next += 1
            group.addTask {
              (
                i,
                try await Self.encodeChunkOffActor(
                  samples, alignmentOnly: false, bundle: bundle, features: features,
                  includeWordTimings: includeWordTimings, functions: functions,
                  timing: timing, signposter: signposter)
              )
            }
          }
        }
        // Drain chained callbacks before returning: encoding is
        // already complete, so joining delivery cannot pace it,
        // and no callback lands after the caller has moved on.
        await encodedReportChain?.value
        return results.sorted { $0.0 < $1.0 }.map(\.1)
      }
      timing?("encoder_pipeline", ProcessInfo.processInfo.systemUptime - pipelineStart)
      return encoded
    }

    private func decodeChunks(
      _ chunks: [CohereEncodedChunk],
      onChunkCompleted: (@Sendable (Int) async -> Void)? = nil
    ) async throws -> [STTTranscript] {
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
        if let onChunkCompleted {
          for index in chunks.indices { await onChunkCompleted(index) }
        }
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
        ids = try await graph.decode(
          chunks, weights: weights, language: promptKey, stageTiming: timing,
          onChunkCompleted: onChunkCompleted)
      }
      timing?("decoder", ProcessInfo.processInfo.systemUptime - begin)
      let alignStart = ProcessInfo.processInfo.systemUptime
      let decoderRef = decoder!
      let alignerRef = aligner
      let lang = language
      if chunks.count <= 1 || alignerRef == nil {
        let out = zip(chunks, ids).map { chunk, tokens in
          let text = decoderRef.text(tokens)
          let duration = Double(chunk.sampleCount) / 16000
          let words = chunk.timingScores.flatMap {
            alignerRef?.align(text: text, language: lang, scores: $0, duration: duration)
          }
          return STTTranscript(
            text: text, tokenIDs: tokens, audioSeconds: duration, wordTimings: words)
        }
        if alignerRef != nil { timing?("align", ProcessInfo.processInfo.systemUptime - alignStart) }
        return out
      }
      // Run CPU word alignment (selected-row SGEMM + Viterbi + boundary DP) in parallel off-actor.
      let transcripts = await withTaskGroup(of: (Int, STTTranscript).self) { group in
        for (index, (chunk, tokens)) in zip(chunks, ids).enumerated() {
          group.addTask {
            let text = decoderRef.text(tokens)
            let duration = Double(chunk.sampleCount) / 16000
            let words = chunk.timingScores.flatMap {
              alignerRef?.align(text: text, language: lang, scores: $0, duration: duration)
            }
            return (
              index,
              STTTranscript(
                text: text, tokenIDs: tokens, audioSeconds: duration, wordTimings: words)
            )
          }
        }
        var collected: [(Int, STTTranscript)] = []
        collected.reserveCapacity(chunks.count)
        for await item in group { collected.append(item) }
        return collected.sorted { $0.0 < $1.0 }.map(\.1)
      }
      timing?("align", ProcessInfo.processInfo.systemUptime - alignStart)
      return transcripts
    }

    private nonisolated static func encodeChunkOffActor(
      _ pcm: [Float], alignmentOnly: Bool,
      bundle: CohereModelBundle, features: CohereFeatures,
      includeWordTimings: Bool, functions: [String: InferenceFunction],
      timing: (@Sendable (String, Double) -> Void)?,
      signposter: OSSignposter
    ) async throws -> CohereEncodedChunk {
      let start = ProcessInfo.processInfo.systemUptime
      guard !pcm.isEmpty else {
        throw STTError.invalidInput("Cohere chunk must be nonempty")
      }
      guard Double(pcm.count) / 16000 <= bundle.maximumAudioSeconds else {
        throw STTError.inputTooLong
      }
      let inputSamples = pcm.count < 320 ? pcm + [Float](repeating: 0, count: 320 - pcm.count) : pcm
      let mel = try features.extract(STTMono16kPCM(trustedSamples: inputSamples))
      let validMel = inputSamples.count / 160
      let frames = (validMel + 7) / 8
      guard let capacity = bundle.frameBuckets.first(where: { $0 * 8 >= mel.count / 128 }) else {
        throw STTError.inputTooLong
      }
      let melFrames = mel.count / 128
      var melArray = NDArray(shape: [1, 1, 128, capacity * 8], scalarType: .float16)
      melArray.mutableView(as: Float16.self).withUnsafeMutablePointer { dst, _, ds in
        mel.withUnsafeBufferPointer { src in
          let inBase = src.baseAddress!
          for c in 0..<128 {
            let row = dst + c * ds[2]
            if ds[3] == 1 {
              for t in 0..<melFrames { row[t] = Float16(inBase[t * 128 + c]) }
              if melFrames < capacity * 8 {
                (row + melFrames).update(repeating: 0, count: capacity * 8 - melFrames)
              }
            } else {
              for t in 0..<melFrames { row[t * ds[3]] = Float16(inBase[t * 128 + c]) }
              for t in melFrames..<(capacity * 8) { row[t * ds[3]] = 0 }
            }
          }
        }
      }
      var subInputs: [String: InferenceFunction.AsyncValue] = [
        "mel": InferenceFunction.AsyncValue(melArray)
      ]
      for (i, d) in [2, 4, 8].enumerated() {
        let len = capacity * 8 / d
        let validCount = (validMel + d - 1) / d
        subInputs["mask\(i + 1)"] = InferenceFunction.AsyncValue(
          Self.binaryMask(length: len, validCount: validCount, shape: [1, 1, len, 1]))
      }
      let validMask = InferenceFunction.AsyncValue(
        Self.binaryMask(length: capacity, validCount: frames, shape: [1, 1, 1, capacity]))
      let melMask: InferenceFunction.AsyncValue? =
        (includeWordTimings && bundle.timing != nil)
        ? InferenceFunction.AsyncValue(
          Self.binaryMask(
            length: capacity * 8, validCount: validMel, shape: [1, 1, 1, capacity * 8])
        ) : nil
      timing?("frontend", ProcessInfo.processInfo.systemUptime - start)

      // Chain subsampling -> encoder stages -> timing heads on a single ComputeStream!
      let streamStart = ProcessInfo.processInfo.systemUptime
      let streamInterval = signposter.beginInterval(
        "Cohere encoder", id: signposter.makeSignpostID(), "stream/\(capacity)")
      defer { signposter.endInterval("Cohere encoder", streamInterval) }

      let stream = ComputeStream()
      var lastPending: [InferenceFunction.AsyncValue] = []
      func enqueue(
        _ name: String, _ inputs: [String: InferenceFunction.AsyncValue]
      ) throws -> [String: InferenceFunction.AsyncValue] {
        try Task.checkCancellation()
        guard let fn = functions["\(name)/\(capacity)"] else {
          throw STTError.missingOutput(name)
        }
        let outputs = try fn.encode(inputs: inputs, to: stream)
        lastPending = Array(outputs.values)
        return outputs
      }

      let hiddenFuture: InferenceFunction.AsyncValue
      var timestampFuture: InferenceFunction.AsyncValue?
      var boundaryFuture: InferenceFunction.AsyncValue?

      do {
        guard var hidden = try enqueue("subsampling", subInputs)["hidden"] else {
          throw STTError.missingOutput("subsampling")
        }
        let stageCount = bundle.stageBoundaries.count - 1
        for i in 0..<stageCount {
          let outputs = try enqueue("encoder_\(i)", ["hidden": hidden, "valid": validMask])
          guard let nextHidden = outputs["hidden"] else {
            throw STTError.missingOutput("encoder_\(i)")
          }
          hidden = nextHidden
          if includeWordTimings, let timingConfig = bundle.timing {
            if i == timingConfig.timestamp_stage {
              guard let tsTap = outputs[timingConfig.timestampOutputName] else {
                throw STTError.missingOutput("encoder_\(i)/\(timingConfig.timestampOutputName)")
              }
              if timingConfig.usesHostTimestampProjection {
                timestampFuture = tsTap
              } else {
                guard
                  let tsLogits = try enqueue("word_timestamp", ["input": tsTap])["logits"]
                else { throw STTError.missingOutput("word_timestamp") }
                timestampFuture = tsLogits
              }
            }
            if i == timingConfig.boundary_stage {
              guard let bdTap = outputs[timingConfig.boundaryOutputName], let melMask,
                let melInput = subInputs["mel"]
              else {
                throw STTError.missingOutput("encoder_\(i)/\(timingConfig.boundaryOutputName)")
              }
              guard
                let bdLogits = try enqueue(
                  "word_boundary",
                  ["hidden": bdTap, "mel": melInput, "mask": melMask])["logits"]
              else { throw STTError.missingOutput("word_boundary") }
              boundaryFuture = bdLogits
              if alignmentOnly { break }
            }
          }
        }
        hiddenFuture = hidden

        let hiddenArray: NDArray? = alignmentOnly ? nil : try await hiddenFuture.ndArray
        let tsArray: NDArray? =
          if let timestampFuture { try await timestampFuture.ndArray } else { nil }
        let bdArray: NDArray? =
          if let boundaryFuture { try await boundaryFuture.ndArray } else { nil }
        timing?("encoder_stream", ProcessInfo.processInfo.systemUptime - streamStart)

        let readStart = ProcessInfo.processInfo.systemUptime
        let halfValues: [Float16]
        if let hiddenArray {
          halfValues = Self.readHalf(hiddenArray)
          guard halfValues.allSatisfy(\.isFinite) else { throw STTError.nonfiniteOutput }
        } else {
          halfValues = []
        }
        let scores: CohereTimingScores?
        if let tsArray, let bdArray, let config = bundle.timing {
          let ctcSource: CohereTimingScores.CTCSource
          if config.usesHostTimestampProjection {
            ctcSource = .hidden(
              try Self.read(tsArray, channels: bundle.encoderWidth, validFrames: frames),
              width: bundle.encoderWidth)
          } else {
            ctcSource = .logits(
              try Self.read(tsArray, channels: config.classes, validFrames: frames))
          }
          scores = CohereTimingScores(
            ctc: ctcSource,
            boundaries: try Self.read(bdArray, channels: 2, validFrames: validMel),
            frames: frames, melFrames: validMel)
        } else {
          scores = nil
        }
        timing?("encoder_readback", ProcessInfo.processInfo.systemUptime - readStart)
        return .init(
          halfValues: halfValues, frames: frames, capacity: capacity, sampleCount: pcm.count,
          timingScores: scores)
      } catch {
        for pending in lastPending { _ = try? await pending.ndArray }
        throw error
      }
    }

    private nonisolated static func binaryMask(length: Int, validCount: Int, shape: [Int])
      -> NDArray
    {
      var a = NDArray(shape: shape, scalarType: .float16)
      let clamped = min(max(0, validCount), length)
      let axis = shape.firstIndex(of: length) ?? (shape.count - 1)
      a.mutableView(as: Float16.self).withUnsafeMutablePointer { dst, _, strides in
        let stride = strides[axis]
        if stride == 1 {
          if clamped > 0 { dst.update(repeating: 1, count: clamped) }
          if clamped < length { (dst + clamped).update(repeating: 0, count: length - clamped) }
        } else {
          for i in 0..<clamped { dst[i * stride] = 1 }
          for i in clamped..<length { dst[i * stride] = 0 }
        }
      }
      return a
    }

    private nonisolated static func read(_ a: NDArray, channels: Int, validFrames: Int) throws
      -> [Float16]
    {
      try a.view(as: Float16.self).withUnsafePointer { p, shape, strides in
        guard shape.count == 4, shape[0] == 1, shape[1] == channels, shape[2] == 1,
          validFrames > 0, validFrames <= shape[3]
        else { throw STTError.missingOutput("Cohere timing scores") }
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

    private nonisolated static func readHalf(_ a: NDArray) -> [Float16] {
      a.view(as: Float16.self).withUnsafePointer { p, shape, strides in
        let count = shape[0] * shape[1] * shape[2] * shape[3]
        var out = [Float16](repeating: 0, count: count)
        out.withUnsafeMutableBufferPointer { buffer in
          let dst = buffer.baseAddress!
          let d1 = shape[1]
          let d2 = shape[2]
          let d3 = shape[3]
          var offset = 0
          for b in 0..<shape[0] {
            for c in 0..<d1 {
              for h in 0..<d2 {
                let src = p + b * strides[0] + c * strides[1] + h * strides[2]
                if strides[3] == 1 {
                  (dst + offset).update(from: src, count: d3)
                } else {
                  for t in 0..<d3 { dst[offset + t] = src[t * strides[3]] }
                }
                offset += d3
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
    var maximumAudioSeconds: Double { runtime.maximumAudioSeconds }

    func isLanguageQualified(_ language: GladeLanguage) -> Bool {
      ["en", "fr", "nl"].contains(language.code)
    }

    func prepare() async throws {
      try await runtime.prepareAlignment()
    }

    func unload() async throws {
      try await runtime.unloadAlignment()
    }

    func wordTimings(pcm pcm16k: STTMono16kPCM, transcript: String, language: GladeLanguage) async throws
      -> [STTWordTiming]
    {
      let pcm = pcm16k.samples
      let code = language.isAutomatic ? "auto" : language.code
      guard CohereModelBundle.languages.contains(code) || code == "auto" else {
        throw STTError.unsupportedLanguage("unsupported Cohere alignment language")
      }
      return try await runtime.align(pcm: pcm, transcript: transcript, language: code)
    }
  }
#endif
