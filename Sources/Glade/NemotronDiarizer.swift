import Foundation

extension NemotronDiarizationModelBundle {
  #if canImport(CoreAI)
    public func makeDiarizer() throws -> NemotronDiarizer {
      try NemotronDiarizer(bundle: self)
    }
  #endif
}

/// Pass these updates to `STTSpeakerActivityTimeline`, then use
/// `STTSpeakerAttribution` to map aligned word spans to speaker slots.
public struct NemotronDiarizationUpdate: Sendable, Encodable {
  /// Absolute 10 ms frame index, carried across all updates of a recording.
  public let startFrame: Int
  /// Time-major independent speaker probabilities; eight entries per frame.
  /// Multiple speakers may be active at once.
  public let probabilities: [Float]
  public var frameCount: Int { probabilities.count / 8 }

  public init(startFrame: Int, probabilities: [Float]) {
    self.startFrame = startFrame
    self.probabilities = probabilities
  }
}

#if canImport(CoreAI)
  import CoreAI
  import os

  /// Stateful arrival-order diarization. `process` accepts arbitrary consecutive
  /// PCM blocks. `finish` scores the final look-ahead and partial feature stack.
  public actor NemotronDiarizer: STTDiarizing {
    public let bundle: NemotronDiarizationModelBundle
    private var frontend: NemotronFeatures
    private var cache: NemotronDiarizationCache
    private var pending: [Float] = []
    private var embedding: InferenceFunction?
    private var encoder: InferenceFunction?
    private var emittedFrames = 0
    private var finished = false
    private var failed = false
    private var busy = false
    private let timing: (@Sendable (String, Double) -> Void)?
    private let diagnostic: (@Sendable (String, [Float]) throws -> Void)?
    private let signposter = OSSignposter(subsystem: "Glade", category: "NemotronDiarization")

    public init(
      bundle: NemotronDiarizationModelBundle,
      stageTiming: (@Sendable (String, Double) -> Void)? = nil,
      diagnosticOutput: (@Sendable (String, [Float]) throws -> Void)? = nil
    ) throws {
      self.bundle = bundle
      timing = stageTiming
      diagnostic = diagnosticOutput
      frontend = try NemotronFeatures(directory: bundle.directory)
      let silence = try ParakeetFeatures.floats(
        bundle.directory.appendingPathComponent("silence.f32"))
      guard silence.count == 512, silence.allSatisfy(\.isFinite) else {
        throw STTError.invalidBundle("invalid diarization silence embedding")
      }
      cache = NemotronDiarizationCache(
        capacity: bundle.cacheFrames, fifoCapacity: bundle.fifoFrames,
        updatePeriod: bundle.updateFrames, silence: silence)
    }

    public func prepare() async throws {
      try requireIdle(&busy, STTError.busy)
      defer { busy = false }
      try await loadFunctions()
    }

    private func loadFunctions() async throws {
      for name in bundle.modelNames {
        if name == "embedding" && embedding != nil || name == "encoder" && encoder != nil {
          continue
        }
        let start = ProcessInfo.processInfo.systemUptime
        let functions = try await CoreAIModelAsset.loadFunctions(
          asset: CoreAIModelAsset.required(in: bundle.directory, named: name),
          options: SpecializationOptions(preferredComputeUnitKind: .neuralEngine), names: ["main"],
          onRetry: { _ in })
        if name == "embedding" {
          embedding = functions["main"]
        } else {
          encoder = functions["main"]
        }
        timing?("prepare_\(name)", ProcessInfo.processInfo.systemUptime - start)
      }
    }

    public func reset() async throws {
      guard !busy else { throw STTError.busy }
      frontend.reset()
      cache.reset()
      pending.removeAll(keepingCapacity: true)
      emittedFrames = 0
      finished = false
      failed = false
    }

    /// Releases graph functions. Frontend, cache, and pending state survive
    /// until `reset()` (matching the CoreML diarizer); use `reset()` between
    /// independent runs.
    public func unload() async throws {
      guard !busy else { throw STTError.busy }
      embedding = nil
      encoder = nil
    }

    public func suspend() async throws { try await unload() }

    public func process(pcm pcm16k: STTMono16kPCM) async throws -> [NemotronDiarizationUpdate] {
      let pcm = pcm16k.samples
      guard !busy else { throw STTError.busy }
      guard !finished, !failed else {
        throw STTError.invalidState("diarizer requires reset")
      }
      busy = true
      defer { busy = false }
      do {
        try await loadFunctions()
        var result: [NemotronDiarizationUpdate] = []
        // Bound frontend workspace even when an offline caller supplies a
        // whole recording. The model cadence is independent of PCM blocks.
        for first in stride(from: 0, to: pcm.count, by: 40960) {
          try Task.checkCancellation()
          let start = ProcessInfo.processInfo.systemUptime
          let mel = try frontend.append(pcm[first..<min(pcm.count, first + 40960)])
          try diagnostic?("mel", mel)
          pending.append(contentsOf: mel)
          timing?("frontend", ProcessInfo.processInfo.systemUptime - start)
          result.append(contentsOf: try await drain(final: false))
        }
        return result
      } catch {
        failed = true
        throw error
      }
    }

    public func finish() async throws -> [NemotronDiarizationUpdate] {
      guard !busy else { throw STTError.busy }
      guard !failed else { throw STTError.invalidState("diarizer requires reset") }
      if finished { return [] }
      busy = true
      defer { busy = false }
      do {
        try await loadFunctions()
        let start = ProcessInfo.processInfo.systemUptime
        let mel = try frontend.append([], final: true)
        // The ASR frontend includes a masked last STFT frame. Diarization's
        // source processor removes it before feature stacking.
        // Later source windows are uncentered and omit incomplete trailing
        // FFT frames; a first-and-last window uses the centered contract.
        let totalFrames =
          emittedFrames == 0
          ? frontend.sampleCount / 160
          : max(0, (frontend.sampleCount - 256) / 160 + 1)
        let remaining = max(0, totalFrames - emittedFrames) * 128
        if pending.count > remaining { pending.removeLast(pending.count - remaining) }
        let valid = max(0, remaining - pending.count)
        guard valid <= mel.count else {
          throw STTError.stageFailed("diarization", "frontend length")
        }
        let tail = Array(mel.prefix(valid))
        try diagnostic?("mel", tail)
        pending.append(contentsOf: tail)
        timing?("frontend", ProcessInfo.processInfo.systemUptime - start)
        let updates = try await drain(final: true)
        finished = true
        return updates
      } catch {
        failed = true
        throw error
      }
    }

    private func drain(final: Bool) async throws -> [NemotronDiarizationUpdate] {
      var result: [NemotronDiarizationUpdate] = []
      let target = bundle.embeddingCapacity * 8
      while pending.count / 128 >= target || (final && !pending.isEmpty) {
        try Task.checkCancellation()
        let melFrames = min(target, pending.count / 128)
        let isLast = final && pending.count / 128 <= target
        let newFrames = (melFrames + 7) / 8
        let chunkFrames = isLast ? newFrames : bundle.chunkFrames
        let cached = cache.cachedFrames
        var packed = [Float16](repeating: 0, count: 1024 * bundle.embeddingCapacity)
        for t in 0..<melFrames {
          for m in 0..<128 {
            packed[(t % 8 * 128 + m) * bundle.embeddingCapacity + t / 8] = Float16(
              pending[t * 128 + m])
          }
        }
        let interval = signposter.beginInterval(
          "Diarization update", id: signposter.makeSignpostID())
        var start = ProcessInfo.processInfo.systemUptime
        var projected = try await embedding!.run(inputs: [
          "stacked": Self.tensor(
            [1, 1024, 1, bundle.embeddingCapacity], packed)
        ])
        guard let hidden = projected.remove("hidden")?.ndArray else {
          throw STTError.missingOutput("diarization embedding")
        }
        let values = Self.timeMajor(hidden, positions: newFrames)
        timing?("embedding", ProcessInfo.processInfo.systemUptime - start)
        let input = cache.inputs + values
        try diagnostic?("hidden", input)
        start = ProcessInfo.processInfo.systemUptime
        let logits = try await runEncoder(input)
        timing?("encoder", ProcessInfo.processInfo.systemUptime - start)
        try diagnostic?("logits", logits)
        signposter.endInterval("Diarization update", interval)
        start = ProcessInfo.processInfo.systemUptime
        try cache.update(input: input, logits: logits, chunkFrames: chunkFrames)
        timing?("cache", ProcessInfo.processInfo.systemUptime - start)
        try diagnostic?("cache", cache.inputs)
        let frames = isLast ? melFrames : chunkFrames * 8
        let first = cached * 8 * 8
        result.append(
          NemotronDiarizationUpdate(
            startFrame: emittedFrames,
            probabilities: logits[first..<first + frames * 8].map { 1 / (1 + exp(-$0)) }))
        emittedFrames += frames
        pending.removeFirst(frames * 128)
      }
      return result
    }

    /// Explicit numerical replay for conversion qualification, without changing
    /// streaming cache state. Inputs are time-major pre-normalization embeddings.
    package func evaluateEmbeddings(_ input: [Float]) async throws -> [Float] {
      try requireIdle(&busy, STTError.busy)
      defer { busy = false }
      try await loadFunctions()
      return try await runEncoder(input)
    }

    private func runEncoder(_ input: [Float]) async throws -> [Float] {
      let count = input.count / 512
      let capacity = bundle.encoderCapacity
      guard input.count.isMultiple(of: 512), (1...capacity).contains(count),
        input.allSatisfy(\.isFinite)
      else {
        throw STTError.stageFailed("diarization", "invalid embeddings")
      }
      var packed = [Float16](repeating: 0, count: 512 * capacity)
      for t in 0..<count {
        for c in 0..<512 { packed[c * capacity + t] = Float16(input[t * 512 + c]) }
      }
      var mask = [Float16](repeating: 0, count: capacity)
      for t in 0..<count { mask[t] = 1 }
      var output = try await encoder!.run(inputs: [
        "hidden": Self.tensor([1, 512, 1, capacity], packed),
        "valid": Self.tensor([1, 1, 1, capacity], mask),
      ])
      guard let logits = output.remove("logits")?.ndArray else {
        throw STTError.missingOutput("diarization logits")
      }
      let result = Self.timeMajor(logits, positions: count)
      guard result.allSatisfy(\.isFinite) else { throw STTError.nonfiniteOutput }
      return result
    }

    private static func tensor(_ shape: [Int], _ values: [Float16]) -> NDArray {
      var array = NDArray(shape: shape, scalarType: .float16)
      var view = array.mutableView(as: Float16.self)
      values.withUnsafeBufferPointer { view.copyElements(fromContentsOf: $0) }
      return array
    }

    private static func timeMajor(_ array: NDArray, positions: Int) -> [Float] {
      array.view(as: Float16.self).withUnsafePointer { p, shape, s in
        var result: [Float] = []
        result.reserveCapacity(positions * shape[2] * shape[1])
        for t in 0..<positions {
          for subframe in 0..<shape[2] {
            for channel in 0..<shape[1] {
              result.append(Float(p[channel * s[1] + subframe * s[2] + t * s[3]]))
            }
          }
        }
        return result
      }
    }
  }
#endif
