#if canImport(CoreAI)
  import CoreAI
  import Foundation
  import os

  /// Collects descriptor facts discovered inside the @Sendable load
  /// closure; the actor adopts them only after a successful load, so a
  /// failed attempt that recorded partial facts cannot leak them.
  private final class DescriptorFacts: @unchecked Sendable {
    private let lock = NSLock()
    private var _lengthsAreFloat32: Bool?
    private var _usesMasks = false
    var lengthsAreFloat32: Bool? {
      lock.lock(); defer { lock.unlock() }; return _lengthsAreFloat32
    }
    var usesMasks: Bool {
      lock.lock(); defer { lock.unlock() }; return _usesMasks
    }
    func recordLengthsAreFloat32(_ value: Bool) {
      lock.lock(); _lengthsAreFloat32 = value; lock.unlock()
    }
    func recordUsesMasks() {
      lock.lock(); _usesMasks = true; lock.unlock()
    }
  }

  /// FastConformer on Core AI, with Accelerate CPU or Core AI TDT decoding.
  public actor ParakeetTranscriber: STTBatchTranscribing {
    public nonisolated let bundle: ParakeetModelBundle
    private let features: ParakeetFeatures
    private let decoder: ParakeetCPUDecoder
    private nonisolated let decoderPlacement: ParakeetDecoderPlacement
    private let decoderOptions: ParakeetDecoderOptions
    private let encoderConcurrency: Int
    private var graphDecoder: ParakeetGraphDecoder?
    private var functions: [String: InferenceFunction] = [:]
    private var executionLanes: [String: ParakeetExecutionLane] = [:]
    private var encoderWeights: [String: [String: NDArray]] = [:]
    private var busy = false
    private var lengthsAreFloat32 = false
    private var subsamplingUsesMasks = false
    private struct Encoded {
      let values: [Float]
      let frames: Int
      let capacity: Int
      let samples: Int
    }
    private struct EncoderInput {
      let hidden: NDArray
      let frames: Int
      let capacity: Int
      let samples: Int
    }
    private let progress: (@Sendable (STTPreparationProgress) async -> Void)?
    private let timing: (@Sendable (String, Double) -> Void)?
    private let diagnostic: (@Sendable (String, [Float]) throws -> Void)?
    private let signposter = OSSignposter(subsystem: "Glade", category: "Parakeet")
    public nonisolated var maximumAudioSeconds: Double { bundle.maximumAudioSeconds }
    public nonisolated var maximumChunkSeconds: Double {
      min(bundle.runtimePolicy?.chunkSeconds ?? 60, maximumAudioSeconds)
    }
    public nonisolated var recordingFixedChunks: Bool { bundle.runtimePolicy?.chunkPolicy == "fixed" }
    public nonisolated var recordingBatchSize: Int {
      bundle.runtimePolicy?.decoderBatchSize ?? (decoderPlacement == .cpu ? 16 : 1)
    }

    public init(
      bundle: ParakeetModelBundle,
      decoderPlacement: ParakeetDecoderPlacement? = nil,
      decoderOptions: ParakeetDecoderOptions? = nil,
      encoderConcurrency: Int? = nil,
      preparationProgress: (@Sendable (STTPreparationProgress) async -> Void)? = nil,
      stageTiming: (@Sendable (String, Double) -> Void)? = nil,
      diagnosticOutput: (@Sendable (String, [Float]) throws -> Void)? = nil
    ) throws {
      self.bundle = bundle
      let resolvedConcurrency = encoderConcurrency ?? bundle.runtimePolicy?.encoderConcurrency ?? 1
      guard (1...4).contains(resolvedConcurrency) else {
        throw STTError.invalidInput("encoder concurrency must be 1...4")
      }
      self.encoderConcurrency = resolvedConcurrency
      features = try ParakeetFeatures(directory: bundle.directory)
      decoder = try ParakeetCPUDecoder(directory: bundle.directory, storage: bundle.decoderStorage)
      guard decoder.vocabularySize == bundle.vocabularySize else {
        throw STTError.unsupportedConfiguration("Parakeet metadata and decoder vocabulary disagree")
      }
      self.decoderPlacement =
        decoderPlacement ?? (bundle.runtimePolicy?.decoder == "ane" ? .ane : .cpu)
      self.decoderOptions =
        decoderOptions
        ?? {
          var options: ParakeetDecoderOptions = []
          if bundle.runtimePolicy?.decoderReuseOutputs == true { options.insert(.reuseOutputs) }
          if bundle.runtimePolicy?.decoderCacheFeatures == true { options.insert(.cachedFeatures) }
          return options
        }()
      progress = preparationProgress
      timing = stageTiming
      diagnostic = diagnosticOutput
    }

    public func unload() async {
      functions.removeAll()
      executionLanes.removeAll()
      encoderWeights.removeAll()
      graphDecoder = nil
    }

    public func prepare() async throws {
      if bundle.externalEncoderWeights && encoderWeights.isEmpty {
        let start = ProcessInfo.processInfo.systemUptime
        encoderWeights = try PhononEncoderWeights.load(
          directory: bundle.directory, stages: bundle.encoderAssetNames)
        timing?("prepare_encoder_weights", ProcessInfo.processInfo.systemUptime - start)
      }
      if decoderPlacement != .cpu && graphDecoder == nil {
        graphDecoder = try await ParakeetGraphDecoder(
          directory: bundle.directory, placement: decoderPlacement,
          weights: decoder, options: decoderOptions, stageTiming: timing,
          batchedOnly: bundle.batchedDecoderOnly)
      }
      let stages = (bundle.fusedSubsampling ? [] : ["subsampling"]) + bundle.encoderAssetNames
      for (index, name) in stages.enumerated() {
        if bundle.frameBuckets.allSatisfy({ functions["\(name)/\($0)"] != nil }) { continue }
        try Task.checkCancellation()
        let start = ProcessInfo.processInfo.systemUptime
        await progress?(
          .init(
            asset: name, completedAssets: index, totalAssets: stages.count,
            functionCount: bundle.frameBuckets.count, phase: .starting, seconds: 0))
        let asset = try CoreAIModelAsset.required(in: bundle.directory, named: name)
        let facts = DescriptorFacts()
        let bundle = self.bundle
        let timing = self.timing
        let frameBuckets = bundle.frameBuckets
        let loaded = try await CoreAIModelAsset.loadFunctions(
          asset: asset,
          options: SpecializationOptions(preferredComputeUnitKind: .neuralEngine),
          onLoad: { _ in
            timing?("prepare_\(name)_model", ProcessInfo.processInfo.systemUptime - start)
          },
          onRetry: { detail in
            await progress?(
              .init(
                asset: name, completedAssets: index, totalAssets: stages.count,
                functionCount: frameBuckets.count, phase: .retrying,
                seconds: ProcessInfo.processInfo.systemUptime - start,
                detail: detail))
          }
        ) { model in
          var result: [String: InferenceFunction] = [:]
          for frames in frameBuckets {
            let functionStart = ProcessInfo.processInfo.systemUptime
            guard let function = try model.loadFunction(named: "frames_\(frames)") else {
              throw STTError.missingOutput(name)
            }
            if name == "subsampling" || bundle.fusedSubsampling,
              case .ndArray(let descriptor) = model.functionDescriptor(for: "frames_\(frames)")?
                .inputDescriptor(of: "lengths")
            {
              facts.recordLengthsAreFloat32(descriptor.scalarType == .float32)
            }
            if name == "subsampling" || bundle.fusedSubsampling,
              case .ndArray = model.functionDescriptor(for: "frames_\(frames)")?.inputDescriptor(
                of: "mask1")
            {
              facts.recordUsesMasks()
            }
            if name == "subsampling" {
              let cleaner = model.functionDescriptor(for: "frames_\(frames)")?.inputDescriptor(
                of: "cleaner_mask")
              if bundle.hasFrameCleaner {
                guard case .ndArray(let descriptor) = cleaner,
                  descriptor.scalarType == .float16, descriptor.shape == [1, 1, 1, frames]
                else {
                  throw STTError.unsupportedConfiguration(
                    "FrameCleaner graph is missing its physical mask")
                }
                for (maskIndex, divisor) in [2, 4, 8].enumerated() {
                  guard
                    case .ndArray(let mask) = model.functionDescriptor(for: "frames_\(frames)")?
                      .inputDescriptor(of: "mask\(maskIndex + 1)"), mask.scalarType == .float16,
                    mask.shape == [1, 1, frames * 8 / divisor, 1]
                  else {
                    throw STTError.unsupportedConfiguration(
                      "FrameCleaner graph has an invalid subsampling mask")
                  }
                }
              } else if case .ndArray = cleaner {
                throw STTError.unsupportedConfiguration("unexpected FrameCleaner graph input")
              }
            }
            result["\(name)/\(frames)"] = function
            timing?(
              "prepare_\(name)_frames_\(frames)",
              ProcessInfo.processInfo.systemUptime - functionStart)
          }
          return result
        }
        functions.merge(loaded) { _, new in new }
        if let lengthsAreFloat32 = facts.lengthsAreFloat32 {
          self.lengthsAreFloat32 = lengthsAreFloat32
        }
        if facts.usesMasks { subsamplingUsesMasks = true }
        executionLanes[name] = ParakeetExecutionLane()
        await progress?(
          .init(
            asset: name, completedAssets: index + 1, totalAssets: stages.count,
            functionCount: bundle.frameBuckets.count, phase: .ready,
            seconds: ProcessInfo.processInfo.systemUptime - start))
      }
    }

    public func transcribe(pcm pcm16k: STTMono16kPCM) async throws -> STTTranscript {
      let pcm = pcm16k.samples
      guard !busy else {
        throw STTError.busy
      }
      busy = true
      defer { busy = false }
      let input = try await encode(pcm: pcm)
      let interval = signposter.beginInterval("Parakeet decoder", id: signposter.makeSignpostID())
      defer { signposter.endInterval("Parakeet decoder", interval) }
      let start = ProcessInfo.processInfo.systemUptime
      let result: (text: String, tokens: [Int], times: [Int], durations: [Int])
      if let graphDecoder {
        result = try await graphDecoder.decode(
          encoded: input.values, frames: input.frames, capacity: input.capacity, weights: decoder)
      } else {
        result = try decoder.decode(
          encoded: input.values, frames: input.frames, capacity: input.capacity)
      }
      timing?("decoder", ProcessInfo.processInfo.systemUptime - start)
      return try decoder.transcript(
        result, sampleCount: pcm.count, leadingSilenceSamples: bundle.leadingSilenceSamples)
    }

    /// Independent chunk computations with decoder weights reused across a bounded
    /// batch. Chunk context, ordering and state resets are unchanged.
    public func makeRecordingChunker(maximumSeconds: Double) async throws -> (any STTModelChunking)?
    {
      if bundle.runtimePolicy?.chunkPolicy == "phonon" {
        return try PhononChunker(bundle: bundle, maximumSeconds: maximumSeconds)
      }
      guard bundle.nativeVAD != nil, bundle.runtimePolicy?.chunkPolicy != "fixed" else {
        return nil
      }
      return try ParakeetUltraChunker(bundle: bundle, maximumSeconds: maximumSeconds)
    }

    public func transcribeBatch(pcm pcm16k: [STTMono16kPCM]) async throws -> [STTTranscript] {
      let pcm = pcm16k.map(\.samples)
      let maximumBatch = decoderPlacement == .cpu ? 32 : 128
      guard !busy else { throw STTError.busy }
      guard (1...maximumBatch).contains(pcm.count) else {
        throw STTError.invalidInput("batch requires 1...\(maximumBatch) chunks")
      }
      busy = true
      defer { busy = false }
      try await prepare()
      let encodeStart = ProcessInfo.processInfo.systemUptime
      let inputs: [Encoded]
      if bundle.encoderBatchSize > 1 {
        let batches = stride(from: 0, to: pcm.count, by: bundle.encoderBatchSize).map {
          Array(pcm[$0..<min(pcm.count, $0 + bundle.encoderBatchSize)])
        }
        inputs = try await withThrowingTaskGroup(of: (Int, [Encoded]).self) { group in
          let initial = min(encoderConcurrency, batches.count)
          for index in 0..<initial {
            group.addTask { (index, try await self.encodeGroup(pcm: batches[index])) }
          }
          var next = initial
          var encoded: [(Int, [Encoded])] = []
          while let result = try await group.next() {
            encoded.append(result)
            if next < batches.count {
              let index = next
              group.addTask { (index, try await self.encodeGroup(pcm: batches[index])) }
              next += 1
            }
          }
          return encoded.sorted { $0.0 < $1.0 }.flatMap(\.1)
        }
      } else if encoderConcurrency == 1 {
        var encoded: [Encoded] = []
        for samples in pcm { encoded.append(try await encode(pcm: samples)) }
        inputs = encoded
      } else {
        inputs = try await withThrowingTaskGroup(of: (Int, Encoded).self) { group in
          let initial = min(encoderConcurrency, pcm.count)
          for index in 0..<initial {
            group.addTask { (index, try await self.encode(pcm: pcm[index])) }
          }
          var next = initial
          var encoded: [(Int, Encoded)] = []
          while let result = try await group.next() {
            encoded.append(result)
            if next < pcm.count {
              let index = next
              group.addTask { (index, try await self.encode(pcm: pcm[index])) }
              next += 1
            }
          }
          return encoded.sorted { $0.0 < $1.0 }.map(\.1)
        }
      }
      timing?("encoder_pipeline", ProcessInfo.processInfo.systemUptime - encodeStart)
      let interval = signposter.beginInterval("Parakeet decoder", id: signposter.makeSignpostID())
      defer { signposter.endInterval("Parakeet decoder", interval) }
      let start = ProcessInfo.processInfo.systemUptime
      let results: [(text: String, tokens: [Int], times: [Int], durations: [Int])]
      if let graphDecoder {
        results = try await graphDecoder.decodeBatch(
          inputs.map { ($0.values, $0.frames, $0.capacity) }, weights: decoder)
      } else {
        results = try decoder.decodeBatch(inputs.map { ($0.values, $0.frames, $0.capacity) })
      }
      timing?("decoder", ProcessInfo.processInfo.systemUptime - start)
      return try results.enumerated().map { i, result in
        try decoder.transcript(
          result, sampleCount: inputs[i].samples,
          leadingSilenceSamples: bundle.leadingSilenceSamples)
      }
    }

    private func encode(pcm: [Float]) async throws -> Encoded {
      if let threshold = bundle.phononChunking?.silencePeakThreshold,
        !pcm.contains(where: { !$0.isFinite || abs($0) >= threshold })
      {
        return Encoded(values: [], frames: 0, capacity: 0, samples: pcm.count)
      }
      if bundle.encoderBatchSize > 1 { return try await encodeGroup(pcm: [pcm])[0] }
      let input = try await encoderInput(pcm: pcm)
      if input.frames == 0 {
        return Encoded(values: [], frames: 0, capacity: 0, samples: pcm.count)
      }
      let hidden: NDArray
      if bundle.fusedSubsampling {
        hidden = input.hidden
      } else {
        var mask = [Float16](repeating: 0, count: input.capacity)
        for t in 0..<input.frames { mask[t] = 1 }
        hidden = try await runEncoder(
          input.hidden, capacity: input.capacity,
          valid: Self.array(mask, shape: [1, 1, 1, input.capacity]))
      }
      let encoded = try Self.read(hidden)
      try diagnostic?("encoder", encoded)
      return Encoded(
        values: encoded, frames: input.frames, capacity: input.capacity, samples: pcm.count)
    }

    /// Independent rows share pointwise weights; attention and temporal convolution
    /// retain a separate sequence axis for every chunk. The final batch is padded.
    private func encodeGroup(pcm: [[Float]]) async throws -> [Encoded] {
      var inputs: [EncoderInput] = []
      for samples in pcm { inputs.append(try await encoderInput(pcm: samples)) }
      let capacity = inputs.map(\.capacity).max() ?? 0
      guard capacity > 0 else {
        return pcm.map { Encoded(values: [], frames: 0, capacity: 0, samples: $0.count) }
      }
      let batch = bundle.encoderBatchSize
      let batchAxis = bundle.encoderBatchLayout == "batch" ? 0 : 2
      var shape = [1, 1024, 1, capacity]
      shape[batchAxis] = batch
      var packed = NDArray(shape: shape, scalarType: .float16)
      let packedView = packed.mutableView(as: Float16.self)
      packedView.withUnsafeMutablePointer { destination, _, strides in
        for c in 0..<1024 {
          for lane in 0..<batch {
            for t in 0..<capacity {
              destination[c * strides[1] + lane * strides[batchAxis] + t * strides[3]] = 0
            }
          }
        }
        for (lane, input) in inputs.enumerated() where input.frames > 0 {
          input.hidden.view(as: Float16.self).withUnsafePointer { source, _, sourceStrides in
            for c in 0..<1024 {
              for t in 0..<input.capacity {
                destination[c * strides[1] + lane * strides[batchAxis] + t * strides[3]] =
                  source[c * sourceStrides[1] + t * sourceStrides[3]]
              }
            }
          }
        }
      }
      var mask = [Float16](repeating: 0, count: batch * capacity)
      for (lane, input) in inputs.enumerated() {
        for t in 0..<input.frames { mask[lane * capacity + t] = 1 }
      }
      var maskShape = shape
      maskShape[1] = 1
      let hidden = try await runEncoder(
        packed, capacity: capacity, valid: Self.array(mask, shape: maskShape))
      return try hidden.view(as: Float16.self).withUnsafePointer { source, _, strides in
        try inputs.enumerated().map { lane, input in
          var values = [Float](repeating: 0, count: 640 * capacity)
          for c in 0..<640 {
            for t in 0..<capacity {
              values[c * capacity + t] = Float(
                source[c * strides[1] + lane * strides[batchAxis] + t * strides[3]])
            }
          }
          try diagnostic?("encoder", values)
          return Encoded(
            values: values, frames: input.frames, capacity: capacity, samples: input.samples)
        }
      }
    }

    private func runEncoder(_ input: NDArray, capacity: Int, valid: NDArray) async throws -> NDArray
    {
      var hidden = input
      for name in bundle.encoderAssetNames {
        var inputs = encoderWeights[name] ?? [:]
        inputs["hidden"] = hidden
        inputs["valid"] = valid
        hidden = try await run(name, capacity, inputs)
      }
      return hidden
    }

    private func encoderInput(pcm: [Float]) async throws -> EncoderInput {
      guard pcm.count <= Int(maximumAudioSeconds * 16000) else { throw STTError.inputTooLong }
      // Each chunk is an independent utterance, exactly as when the publisher's
      // transcribe API is called on manually split long recordings. Never pad an
      // empty input into a synthetic utterance. Counts/timings remain unpadded.
      let audio = ParakeetAudioPadding.prepend(to: pcm, samples: bundle.leadingSilenceSamples)
      let begin = ProcessInfo.processInfo.systemUptime
      let mel = try features.extract(STTMono16kPCM(trustedSamples: audio))
      timing?("frontend", ProcessInfo.processInfo.systemUptime - begin)
      try diagnostic?("features", mel)
      guard !mel.isEmpty else {
        return EncoderInput(
          hidden: NDArray(shape: [1, 1024, 1, 1], scalarType: .float16), frames: 0, capacity: 0,
          samples: pcm.count)
      }
      let physicalFrames = mel.count / 128
      let validFrames = (audio.count / 160 + 7) / 8
      guard let capacity = bundle.frameBuckets.first(where: { $0 * 8 >= physicalFrames }) else {
        throw STTError.inputTooLong
      }
      try await prepare()
      var melArray = NDArray(shape: [1, 1, 128, capacity * 8], scalarType: .float16)
      let melView = melArray.mutableView(as: Float16.self)
      melView.withUnsafeMutablePointer { destination, _, strides in
        mel.withUnsafeBufferPointer { source in
          for t in 0..<physicalFrames {
            for c in 0..<128 {
              destination[c * strides[2] + t * strides[3]] = Float16(source[t * 128 + c])
            }
          }
          for c in 0..<128 {
            for t in physicalFrames..<(capacity * 8) {
              destination[c * strides[2] + t * strides[3]] = 0
            }
          }
        }
      }
      var mask = [Float16](repeating: 0, count: capacity)
      for t in 0..<validFrames { mask[t] = 1 }
      let lengths: NDArray
      if lengthsAreFloat32 {
        var array = NDArray(shape: [1, 1], scalarType: .float32)
        var view = array.mutableView(as: Float.self)
        [Float(physicalFrames)].withUnsafeBufferPointer { view.copyElements(fromContentsOf: $0) }
        lengths = array
      } else {
        lengths = Self.array([Float16(physicalFrames)], shape: [1, 1])
      }
      var subsamplingInputs = ["mel": melArray]
      if subsamplingUsesMasks {
        let maskFrames = bundle.subsamplingValidMask ? audio.count / 160 : physicalFrames
        for (i, divisor) in [2, 4, 8].enumerated() {
          var mask = [Float16](repeating: 0, count: capacity * 8 / divisor)
          for t in 0..<((maskFrames + divisor - 1) / divisor) { mask[t] = 1 }
          subsamplingInputs["mask\(i+1)"] = Self.array(mask, shape: [1, 1, mask.count, 1])
        }
      } else {
        subsamplingInputs["lengths"] = lengths
      }
      if bundle.hasFrameCleaner {
        var physicalMask = [Float16](repeating: 0, count: capacity)
        for t in 0..<((physicalFrames + 7) / 8) { physicalMask[t] = 1 }
        subsamplingInputs["cleaner_mask"] = Self.array(physicalMask, shape: [1, 1, 1, capacity])
      }
      let hidden: NDArray
      if bundle.fusedSubsampling {
        subsamplingInputs["valid"] = Self.array(mask, shape: [1, 1, 1, capacity])
        hidden = try await run("encoder", capacity, subsamplingInputs)
      } else {
        var subsampled = try await run("subsampling", capacity, subsamplingInputs)
        if bundle.subsamplingOutputScale != 1 {
          let begin = ProcessInfo.processInfo.systemUptime
          // Restore across a graph boundary so the compiler cannot fold
          // the gain back into the projection that required headroom.
          let scale = bundle.subsamplingOutputScale
          let view = subsampled.mutableView(as: Float16.self)
          try view.withUnsafeMutablePointer { values, shape, strides in
            for c in 0..<shape[1] {
              for t in 0..<shape[3] {
                let index = c * strides[1] + t * strides[3]
                let restored = values[index] * scale
                guard restored.isFinite else { throw STTError.nonfiniteOutput }
                values[index] = restored
              }
            }
          }
          timing?("subsampling_rescale", ProcessInfo.processInfo.systemUptime - begin)
        }
        hidden = subsampled
        if let diagnostic { try diagnostic("subsampling", try Self.read(hidden)) }
      }
      return EncoderInput(
        hidden: hidden, frames: validFrames, capacity: capacity, samples: pcm.count)
    }

    private func run(_ name: String, _ capacity: Int, _ inputs: [String: NDArray]) async throws
      -> NDArray
    {
      try Task.checkCancellation()
      guard let function = functions["\(name)/\(capacity)"], let lane = executionLanes[name] else {
        throw STTError.missingOutput(name)
      }
      let signposter = self.signposter
      let timing = self.timing
      let output = try await lane.perform {
        let start = ProcessInfo.processInfo.systemUptime
        let interval = signposter.beginInterval(
          "Parakeet encoder", id: signposter.makeSignpostID(), "\(name, privacy: .public)")
        defer { signposter.endInterval("Parakeet encoder", interval) }
        var result = try await function.run(inputs: inputs)
        timing?(name, ProcessInfo.processInfo.systemUptime - start)
        guard let output = result.remove("hidden")?.ndArray, output.scalarType == .float16 else {
          throw STTError.missingOutput(name)
        }
        return output
      }
      return output
    }

    private static func array(_ values: [Float16], shape: [Int]) -> NDArray {

      NDArray.float16Array(values, shape: shape)
    }

    private static func read(_ array: NDArray) throws -> [Float] {
      try array.float16Values()
    }
  }
#endif
