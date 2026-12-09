import Foundation

public struct NemotronStreamingUpdate: Sendable, Encodable {
  public let text: String
  public let tokenIDs: [Int]
  /// RNN-T emission positions; these are not forced-aligned word boundaries.
  public let tokenFrames: [Int]
  public let samplesReceived: Int
  public let encoderUpdates: Int
  /// Native RNN-T emission-frame timing; no acoustic-boundary correction is applied.
  /// These are not Qwen forced-aligned boundaries.
  public let wordTimings: [STTWordTiming]?

  public init(
    text: String, tokenIDs: [Int], tokenFrames: [Int], samplesReceived: Int,
    encoderUpdates: Int, wordTimings: [STTWordTiming]? = nil
  ) {
    self.text = text
    self.tokenIDs = tokenIDs
    self.tokenFrames = tokenFrames
    self.samplesReceived = samplesReceived
    self.encoderUpdates = encoderUpdates
    self.wordTimings = wordTimings
  }
}

#if canImport(CoreAI)
  import CoreAI
  import os

  /// Streaming implementation with bundle-defined quality and optional preview entrypoints. Encoder and subsampling
  /// prefer ANE; decoder placement comes from the separately qualified bundle.
  /// ANE predictor/joint graphs and an Accelerate CPU comparison are supported. Call reset
  /// between recordings, never between updates of one recording.
  public actor NemotronStreamingTranscriber: STTLiveTranscribing {
    public let bundle: NemotronModelBundle
    private let geometry: NemotronStreamingGeometry
    private var features: NemotronFeatures
    private var decoder: NemotronCPUDecoder?
    private let aneDecoder: NemotronANEDecoder?
    private var encoder: InferenceFunction?
    // These entrypoints contain the frontend, optionally fused with encoder.
    private var firstFunction: InferenceFunction?
    private var nextFunction: InferenceFunction?
    private var keys: NDArray?
    private var values: NDArray?
    private var convolutions: NDArray?
    private var spareKeys: NDArray?
    private var spareValues: NDArray?
    private var spareConvolutions: NDArray?
    private var encodedBuffer: NDArray?
    private let reuseOutputs: Bool
    private let prompt: NDArray?
    private let vocabulary: [[UInt8]]
    private let wordTimingPolicy: STTWordTimingPolicy
    private var subsamplingCaches: [NDArray] = []
    private var pendingMel: [Float] = []
    private var updates = 0
    private var positionsProcessed = 0
    private var ended = false
    private var failed = false
    private var busy = false
    private let timing: (@Sendable (String, Double) -> Void)?
    private let diagnostic: (@Sendable (String, [Float]) throws -> Void)?
    private let signposter = OSSignposter(subsystem: "Glade", category: "Nemotron")

    public init(
      bundle: NemotronModelBundle,
      language: GladeLanguage = .automatic,
      mode: NemotronStreamingMode = .quality,
      wordTimings: STTWordTimingPolicy = .notRequested,
      decoderJointBatchSize: Int? = nil,
      reuseOutputs: Bool = true,
      stageTiming: (@Sendable (String, Double) -> Void)? = nil,
      diagnosticOutput: (@Sendable (String, [Float]) throws -> Void)? = nil
    ) throws {
      guard wordTimings != .highQuality else {
        throw STTError.unsupportedConfiguration(
          "high-quality forced alignment requires non-streaming audio")
      }
      self.bundle = bundle
      geometry = try bundle.geometry(for: mode)
      wordTimingPolicy = wordTimings
      self.reuseOutputs = reuseOutputs
      let pieces = try JSONDecoder().decode(
        [String].self,
        from: Data(contentsOf: bundle.directory.appendingPathComponent("vocabulary.json")))
      guard pieces.count == bundle.vocabularySize else {
        throw STTError.invalidBundle("invalid Nemotron vocabulary")
      }
      vocabulary = pieces.map { Array($0.replacingOccurrences(of: "▁", with: " ").utf8) }
      if bundle.numberOfPrompts > 0 {
        let tag: String
        if language.isAutomatic {
          tag = "auto"
        } else if let hint = liveLanguageHint(
          for: language, supported: Array(bundle.promptDictionary.keys))
        {
          tag = hint
        } else {
          tag = language.identifier
        }
        guard let id = bundle.promptDictionary[tag] else {
          throw STTError.unsupportedLanguage(
            "unsupported Nemotron language prompt: \(language.identifier)")
        }
        var values = [Float16](repeating: 0, count: bundle.numberOfPrompts * 14)
        for frame in 0..<14 { values[id * 14 + frame] = 1 }
        prompt = Self.tensor([1, bundle.numberOfPrompts, 1, 14], values: values)
      } else {
        guard language.isAutomatic || language.code == "en" else {
          throw STTError.unsupportedConfiguration("this Nemotron checkpoint supports English only")
        }
        prompt = nil
      }
      features = try NemotronFeatures(directory: bundle.directory)
      if bundle.usesANEDecoder {
        guard decoderJointBatchSize == nil else {
          throw STTError.unsupportedConfiguration("CPU batch override requires a CPU decoder bundle")
        }
        aneDecoder = try NemotronANEDecoder(
          bundle: bundle, geometry: geometry, reuseOutputs: reuseOutputs)
        decoder = nil
      } else {
        aneDecoder = nil
        decoder = try NemotronCPUDecoder(
          directory: bundle.directory, blank: bundle.blankID,
          vocabularySize: bundle.vocabularySize, maximumSymbols: bundle.maximumSymbols,
          jointBatchSize: decoderJointBatchSize ?? bundle.decoderJointBatchSize)
      }
      timing = stageTiming
      diagnostic = diagnosticOutput
    }

    public func prepare() async throws {
      guard !busy else {
        throw STTError.busy
      }
      busy = true
      defer { busy = false }
      try await prepareFunctions()
    }

    private func prepareFunctions() async throws {
      for name in bundle.fusedSubsampling ? ["encoder"] : ["subsampling", "encoder"] {
        if name == "encoder" && encoder != nil { continue }
        if name == "subsampling" && firstFunction != nil && nextFunction != nil { continue }
        let start = ProcessInfo.processInfo.systemUptime
        let asset = try CoreAIModelAsset.required(in: bundle.directory, named: name)
        let functions = try await CoreAIModelAsset.loadFunctions(
          asset: asset,
          options: SpecializationOptions(preferredComputeUnitKind: .neuralEngine),
          names: name == "encoder" && !bundle.fusedSubsampling
            ? [geometry.encoder_function]
            : [geometry.first_function, geometry.subsequent_function], onRetry: { _ in })
        if name == "encoder" && !bundle.fusedSubsampling {
          encoder = functions[geometry.encoder_function]
        } else {
          firstFunction = functions[geometry.first_function]
          nextFunction = functions[geometry.subsequent_function]
          if bundle.fusedSubsampling { encoder = firstFunction }
        }
        timing?("prepare_\(name)", ProcessInfo.processInfo.systemUptime - start)
      }
      guard encoder != nil, firstFunction != nil, nextFunction != nil else {
        throw STTError.missingOutput("Nemotron function")
      }
      if let seconds = try await aneDecoder?.prepare() { timing?("prepare_decoder", seconds) }
      if reuseOutputs && spareKeys == nil {
        spareKeys = try Self.outputBuffer(encoder!, "next_keys")
        spareValues = try Self.outputBuffer(encoder!, "next_values")
        spareConvolutions = try Self.outputBuffer(encoder!, "next_convolutions")
        encodedBuffer = try Self.outputBuffer(encoder!, "encoded")
      }
      if keys == nil || subsamplingCaches.count != 3 { try await resetState() }
    }

    public func reset() async throws {
      guard !busy else {
        throw STTError.busy
      }
      busy = true
      defer { busy = false }
      try await resetState()
    }

    private func resetState() async throws {
      features.reset()
      decoder?.reset()
      try await aneDecoder?.reset()
      updates = 0
      positionsProcessed = 0
      ended = false
      failed = false
      pendingMel.removeAll(keepingCapacity: true)
      if reuseOutputs, let encoder {
        keys = try Self.outputBuffer(encoder, "next_keys", zeroed: true)
        values = try Self.outputBuffer(encoder, "next_values", zeroed: true)
        convolutions = try Self.outputBuffer(encoder, "next_convolutions", zeroed: true)
      } else {
        keys = Self.tensor([24, 1024, 1, bundle.cacheHistoryPositions])
        values = Self.tensor([24, 1024, 1, bundle.cacheHistoryPositions])
        convolutions = Self.tensor([24, 1024, 1, 8])
      }
      if let firstFunction {
        subsamplingCaches = try (0..<3).map { index in
          guard
            case .ndArray(let descriptor) = firstFunction.descriptor.inputDescriptor(
              of: "cache\(index)")
          else {
            throw STTError.missingOutput("cache\(index)")
          }
          return Self.tensor(descriptor.shape)
        }
      } else {
        subsamplingCaches.removeAll()
      }
    }

    /// Releases loaded graphs while preserving stream state; prepare()
    /// reloads them and streaming resumes where it left off.
    public func suspend() async throws {
      try requireIdle(&busy, STTError.busy)
      defer { busy = false }
      releaseGraphs()
      await aneDecoder?.suspend()
    }

    private func releaseGraphs() {
      encoder = nil
      firstFunction = nil
      nextFunction = nil
      spareKeys = nil
      spareValues = nil
      spareConvolutions = nil
      encodedBuffer = nil
    }

    public func unload() async throws {
      guard !busy else {
        throw STTError.busy
      }
      busy = true
      defer { busy = false }
      releaseGraphs()
      try await aneDecoder?.unload()
      keys = nil
      values = nil
      convolutions = nil
      subsamplingCaches.removeAll()
      pendingMel.removeAll()
      features.reset()
      decoder?.reset()
      updates = 0
      positionsProcessed = 0
      ended = false
      failed = false
    }

    public func process(
      pcm pcm16k: STTMono16kPCM, policy: NemotronPreviewPolicy,
      onUpdate: (@Sendable (NemotronStreamingUpdate) async -> Void)?
    ) async throws -> NemotronStreamingUpdate {
      // Single-mode stream: preview policy does not apply.
      let update = try await process(pcm: pcm16k)
      await onUpdate?(update)
      return update
    }

    public func process(pcm pcm16k: STTMono16kPCM) async throws -> NemotronStreamingUpdate {
      let pcm = pcm16k.samples
      guard !busy else { throw STTError.busy }
      guard !ended, !failed else {
        throw STTError.invalidState("Nemotron stream is finished or failed; reset before reuse")
      }
      guard pcm.allSatisfy(\.isFinite) else { throw STTError.nonfiniteOutput }
      busy = true
      defer { busy = false }
      do {
        try await prepareFunctions()
        // Bound PCM/mel working storage even when the caller supplies a file.
        for first in stride(from: 0, to: pcm.count, by: 17920) {
          try Task.checkCancellation()
          let start = ProcessInfo.processInfo.systemUptime
          let mel = try features.append(pcm[first..<min(first + 17920, pcm.count)])
          timing?("features", ProcessInfo.processInfo.systemUptime - start)
          try diagnostic?("mel", mel)
          pendingMel.append(contentsOf: mel)
          try await drain(final: false)
        }
      } catch {
        // An interrupted graph may have advanced some recurrent state.
        // Require an explicit reset instead of silently continuing it.
        failed = true
        throw error
      }
      return await snapshot()
    }

    public func finish() async throws -> NemotronStreamingUpdate {
      guard !busy else {
        throw STTError.busy
      }
      guard !failed else {
        throw STTError.invalidState("Nemotron stream failed; reset before reuse")
      }
      busy = true
      defer { busy = false }
      if ended { return await snapshot() }
      do {
        try await prepareFunctions()
        let mel = try features.append([], final: true)
        try diagnostic?("mel", mel)
        pendingMel.append(contentsOf: mel)
        try await drain(final: true)
        ended = true
      } catch {
        failed = true
        throw error
      }
      return await snapshot()
    }

    struct State: Sendable {
      let features: NemotronFeatures
      let decoder: NemotronCPUDecoder?
      let aneDecoder: NemotronANEDecoder.State?
      let keys: [Float16], values: [Float16], convolutions: [Float16]
      let subsampling: [[Float16]]
      let pendingMel: [Float]
      let positionsProcessed: Int
    }

    func checkpoint() async throws -> State {
      guard !busy else { throw STTError.busy }
      guard !ended, !failed, let keys, let values, let convolutions else {
        throw STTError.invalidState("cannot fork an inactive Nemotron stream")
      }
      busy = true
      defer { busy = false }
      return State(
        features: features, decoder: decoder, aneDecoder: await aneDecoder?.checkpoint(),
        keys: NemotronStateCopy.elements(keys), values: NemotronStateCopy.elements(values),
        convolutions: NemotronStateCopy.elements(convolutions),
        subsampling: subsamplingCaches.map(NemotronStateCopy.elements), pendingMel: pendingMel,
        positionsProcessed: positionsProcessed)
    }

    func restore(_ state: State) async throws {
      try requireIdle(&busy, STTError.busy)
      defer { busy = false }
      try await prepareFunctions()
      features = state.features
      decoder = state.decoder
      if let saved = state.aneDecoder { await aneDecoder?.restore(saved) }
      NemotronStateCopy.overwrite(state.keys, in: &keys)
      NemotronStateCopy.overwrite(state.values, in: &values)
      NemotronStateCopy.overwrite(state.convolutions, in: &convolutions)
      guard let firstFunction else {
        throw STTError.missingOutput("Nemotron subsampling function")
      }
      subsamplingCaches = try state.subsampling.enumerated().map { index, values in
        guard case .ndArray(let d) = firstFunction.descriptor.inputDescriptor(of: "cache\(index)")
        else {
          throw STTError.missingOutput("cache\(index)")
        }
        return Self.tensor(d.shape, values: values)
      }
      pendingMel = state.pendingMel
      positionsProcessed = state.positionsProcessed
      updates = 0
      ended = false
      failed = false
    }

    private func snapshot() async -> NemotronStreamingUpdate {
      if let aneDecoder {
        let output = await aneDecoder.snapshot()
        return NemotronStreamingUpdate(
          text: output.text, tokenIDs: output.ids,
          tokenFrames: output.frames, samplesReceived: features.sampleCount,
          encoderUpdates: updates,
          wordTimings: wordTimings(ids: output.ids, frames: output.frames))
      }
      return NemotronStreamingUpdate(
        text: decoder!.text, tokenIDs: decoder!.tokenIDs,
        tokenFrames: decoder!.tokenFrames, samplesReceived: features.sampleCount,
        encoderUpdates: updates,
        wordTimings: wordTimings(ids: decoder!.tokenIDs, frames: decoder!.tokenFrames))
    }

    private func wordTimings(ids: [Int], frames: [Int]) -> [STTWordTiming]? {
      STTWordAlignment.streamingWordTimings(
        ids: ids, frames: frames, vocabulary: vocabulary, policy: wordTimingPolicy,
        audioSeconds: Double(features.sampleCount) / 16000)
    }

    private func drain(final: Bool) async throws {
      while pendingMel.count
        >= (positionsProcessed == 0 ? geometry.first_mel_frames : geometry.subsequent_mel_frames)
        * 128 || (final && !pendingMel.isEmpty)
      {
        let frames =
          positionsProcessed == 0 ? geometry.first_mel_frames : geometry.subsequent_mel_frames
        let count = min(frames * 128, pendingMel.count)
        var mel = [Float16](repeating: 0, count: frames * 128)
        for t in 0..<(count / 128) {
          for c in 0..<128 { mel[c * frames + t] = Float16(pendingMel[t * 128 + c]) }
        }
        pendingMel.removeFirst(count)
        var start = ProcessInfo.processInfo.systemUptime
        let prefix = positionsProcessed == 0 ? firstFunction! : nextFunction!
        var graphInputs = [
          "mel": Self.tensor([1, 1, 128, frames], values: mel),
          "cache0": subsamplingCaches[0], "cache1": subsamplingCaches[1],
          "cache2": subsamplingCaches[2],
        ]
        if !bundle.fusedSubsampling {
          let interval = signposter.beginInterval(
            "Nemotron subsampling", id: signposter.makeSignpostID())
          defer { signposter.endInterval("Nemotron subsampling", interval) }
          var result = try await prefix.run(inputs: graphInputs)
          guard let hidden = result.remove("hidden")?.ndArray else {
            throw STTError.missingOutput("Nemotron subsampling")
          }
          subsamplingCaches = try Self.takeSubsamplingCaches(&result)
          timing?("subsampling", ProcessInfo.processInfo.systemUptime - start)
          if let diagnostic { try diagnostic("hidden", Self.floats(hidden)) }
          graphInputs = ["hidden": hidden]
        }
        let history = bundle.cacheHistoryPositions
        var mask = [Float16](repeating: 0, count: history + geometry.query_positions)
        for i in 0..<(history - min(bundle.historyPositions, positionsProcessed)) {
          mask[i] = -40000
        }
        graphInputs["keys"] = keys!
        graphInputs["values"] = values!
        graphInputs["convolutions"] = convolutions!
        graphInputs["mask"] = Self.tensor(
          [1, history + geometry.query_positions, 1, 1], values: mask)
        if let prompt { graphInputs["prompt"] = prompt }
        let function = bundle.fusedSubsampling ? prefix : encoder!
        let encoderName: StaticString =
          geometry.query_positions == 2 ? "Nemotron preview encoder" : "Nemotron encoder"
        let output: NDArray
        let activations: [Float]
        do {
          let encoderInterval = signposter.beginInterval(
            encoderName, id: signposter.makeSignpostID())
          defer { signposter.endInterval(encoderName, encoderInterval) }
          start = ProcessInfo.processInfo.systemUptime
        if reuseOutputs {
          // Take ownership before making mutable views to avoid COW.
          // Each spare allocation is distinct from the current inputs.
          var nextKeys = spareKeys!
          var nextValues = spareValues!
          var nextConvolutions = spareConvolutions!
          var nextEncoded = encodedBuffer!
          spareKeys = nil
          spareValues = nil
          spareConvolutions = nil
          encodedBuffer = nil
          var outputViews = InferenceFunction.MutableViews()
          outputViews.insert(&nextKeys, for: "next_keys")
          outputViews.insert(&nextValues, for: "next_values")
          outputViews.insert(&nextConvolutions, for: "next_convolutions")
          outputViews.insert(&nextEncoded, for: "encoded")
          var result = try await function.run(inputs: graphInputs, outputViews: consume outputViews)
          if bundle.fusedSubsampling { subsamplingCaches = try Self.takeSubsamplingCaches(&result) }
          spareKeys = keys
          spareValues = values
          spareConvolutions = convolutions
          keys = nextKeys
          values = nextValues
          convolutions = nextConvolutions
          encodedBuffer = nextEncoded
          output = nextEncoded
        } else {
          var encoded = try await function.run(inputs: graphInputs)
          if bundle.fusedSubsampling {
            subsamplingCaches = try Self.takeSubsamplingCaches(&encoded)
          }
          guard let array = encoded.remove("encoded")?.ndArray,
            let nextKeys = encoded.remove("next_keys")?.ndArray,
            let nextValues = encoded.remove("next_values")?.ndArray,
            let nextConvolutions = encoded.remove("next_convolutions")?.ndArray
          else {
            throw STTError.missingOutput("Nemotron encoder")
          }
          keys = nextKeys
          values = nextValues
          convolutions = nextConvolutions
          output = array
        }
          activations = Self.floats(output)
        }
        timing?("encoder", ProcessInfo.processInfo.systemUptime - start)
        try diagnostic?("encoded", activations)
        start = ProcessInfo.processInfo.systemUptime
        if let aneDecoder {
          try await aneDecoder.decode(activations)
        } else {
          try decoder!.decode(activations, frames: geometry.query_positions)
        }
        timing?("decoder", ProcessInfo.processInfo.systemUptime - start)
        updates += 1
        positionsProcessed += geometry.query_positions
      }
    }

    private static func takeSubsamplingCaches(_ result: inout InferenceFunction.Outputs) throws
      -> [NDArray]
    {
      guard let c0 = result.remove("next0")?.ndArray, let c1 = result.remove("next1")?.ndArray,
        let c2 = result.remove("next2")?.ndArray
      else { throw STTError.missingOutput("Nemotron subsampling state") }
      return [c0, c1, c2]
    }

    private static func outputBuffer(
      _ function: InferenceFunction, _ name: String, zeroed: Bool = false
    ) throws -> NDArray {
      guard case .ndArray(let descriptor) = function.descriptor.outputDescriptor(of: name) else {
        throw STTError.missingOutput(name)
      }
      var buffer: NDArray
      if let layout = descriptor.interleaveLayout {
        buffer = NDArray(
          shape: descriptor.shape, scalarType: descriptor.scalarType,
          strides: descriptor.preferredStrides, interleaveLayout: layout)
      } else {
        buffer = NDArray(
          shape: descriptor.shape, scalarType: descriptor.scalarType,
          strides: descriptor.preferredStrides)
      }
      if zeroed {
        let zeros = [Float16](repeating: 0, count: descriptor.shape.reduce(1, *))
        var view = buffer.mutableView(as: Float16.self)
        zeros.withUnsafeBufferPointer { view.copyElements(fromContentsOf: $0) }
      }
      return buffer
    }

    private static func tensor(_ shape: [Int], values: [Float16]? = nil) -> NDArray {
      var result = NDArray(shape: shape, scalarType: .float16)
      let values = values ?? Array(repeating: 0, count: shape.reduce(1, *))
      var view = result.mutableView(as: Float16.self)
      values.withUnsafeBufferPointer { view.copyElements(fromContentsOf: $0) }
      return result
    }

    private static func floats(_ array: NDArray) -> [Float] {
      array.view(as: Float16.self).withUnsafePointer { p, shape, s in
        var result: [Float] = []
        result.reserveCapacity(shape[0] * shape[1] * shape[2] * shape[3])
        for b in 0..<shape[0] {
          for c in 0..<shape[1] {
            for h in 0..<shape[2] {
              for w in 0..<shape[3] {
                result.append(Float(p[b * s[0] + c * s[1] + h * s[2] + w * s[3]]))
              }
            }
          }
        }
        return result
      }
    }
  }
#endif
