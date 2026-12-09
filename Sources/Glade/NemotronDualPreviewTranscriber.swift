#if canImport(CoreAI)
  import Foundation

  public struct NemotronDualPreviewUpdate: Sendable, Encodable {
    /// Quality prefix plus speculative words. Speculative sentence punctuation
    /// waits for quality confirmation. Final results are quality-only.
    public let display: NemotronStreamingUpdate
    public let quality: NemotronStreamingUpdate
    public let isProvisional: Bool
    public let previewEncoderUpdates: Int
  }

  /// Experimental dual-context streaming. The authoritative stream is independent
  /// of speculation; its state is copied only in the quality-to-preview direction.
  /// Calls and callbacks are ordered. Callers select catchUp while replaying audio.
  public actor NemotronDualPreviewTranscriber: STTLiveTranscribing {
    private let quality: NemotronStreamingTranscriber
    private let preview: NemotronStreamingTranscriber
    private let punctuation: NemotronPreviewPunctuation
    private let sliceSamples: Int
    private let qualitySliceSamples: Int
    private var cadence = NemotronPreviewCadence()
    private var previewUpdates = 0
    private var previewBranchUpdates = 0
    private var busy = false
    private var failed = false
    private var ended = false
    private var finalResult: NemotronDualPreviewUpdate?
    private let timing: (@Sendable (String, Double) -> Void)?

    public init(
      bundle: NemotronModelBundle, language: String = "auto",
      wordTimings: STTWordTimingPolicy = .notRequested,
      reuseOutputs: Bool = true,
      stageTiming: (@Sendable (String, Double) -> Void)? = nil
    ) throws {
      let geometry = try bundle.geometry(for: .lowLatency)
      punctuation = NemotronPreviewPunctuation(
        pieces: try JSONDecoder().decode(
          [String].self,
          from: Data(contentsOf: bundle.directory.appendingPathComponent("vocabulary.json"))))
      sliceSamples = geometry.chunk_milliseconds * 16
      qualitySliceSamples = bundle.chunkMilliseconds * 16
      timing = stageTiming
      quality = try NemotronStreamingTranscriber(
        bundle: bundle, language: language, wordTimings: wordTimings,
        reuseOutputs: reuseOutputs,
        stageTiming: { name, seconds in stageTiming?("quality_" + name, seconds) })
      preview = try NemotronStreamingTranscriber(
        bundle: bundle, language: language, mode: .lowLatency, wordTimings: wordTimings,
        reuseOutputs: reuseOutputs,
        stageTiming: { name, seconds in stageTiming?("preview_" + name, seconds) })
    }

    public func prepare() async throws {
      guard !busy else { throw STTError.busy }
      busy = true
      defer { busy = false }
      try await quality.prepare()
      try await preview.prepare()
    }

    public func reset() async throws {
      guard !busy else { throw STTError.busy }
      busy = true
      defer { busy = false }
      try await quality.reset()
      try await preview.reset()
      cadence = NemotronPreviewCadence()
      previewUpdates = 0
      previewBranchUpdates = 0
      failed = false
      ended = false
      finalResult = nil
    }

    /// Releases both streams' graphs while preserving cadence and
    /// branch state; prepare() reloads and streaming resumes.
    public func suspend() async throws {
      guard !busy else { throw STTError.busy }
      busy = true
      defer { busy = false }
      try await quality.suspend()
      try await preview.suspend()
    }

    public func unload() async throws {
      guard !busy else { throw STTError.busy }
      busy = true
      defer { busy = false }
      try await quality.unload()
      try await preview.unload()
      cadence = NemotronPreviewCadence()
      previewUpdates = 0
      previewBranchUpdates = 0
      failed = false
      ended = false
      finalResult = nil
    }

    public func process(
      pcm: [Float], policy: NemotronPreviewPolicy = .live,
      onUpdate: (@Sendable (NemotronDualPreviewUpdate) async -> Void)? = nil
    ) async throws -> NemotronDualPreviewUpdate {
      guard !busy else { throw STTError.busy }
      guard !failed, !ended else {
        throw STTError.invalidState("dual preview requires reset")
      }
      guard pcm.allSatisfy(\.isFinite) else { throw STTError.nonfiniteOutput }
      busy = true
      defer { busy = false }
      do {
        // A single file-sized call still delivers every preview in order.
        // Catch-up uses larger quality-sized slices and never invokes preview.
        let width = policy == .catchUp ? qualitySliceSamples : sliceSamples
        var result: NemotronDualPreviewUpdate?
        let slices = pcm.isEmpty ? [0] : Array(stride(from: 0, to: pcm.count, by: width))
        for start in slices {
          try Task.checkCancellation()
          let part = Array(pcm[start..<min(start + width, pcm.count)])
          let authoritative = try await quality.process(pcm: part)
          let action = cadence.advance(qualityUpdates: authoritative.encoderUpdates, policy: policy)
          let display: NemotronStreamingUpdate
          var provisional = false
          switch action {
          case .qualityOnly:
            display = authoritative
          case .rebase:
            let start = ProcessInfo.processInfo.systemUptime
            let state = try await quality.checkpoint()
            try await preview.restore(state)
            timing?("preview_rebase", ProcessInfo.processInfo.systemUptime - start)
            previewBranchUpdates = 0
            display = authoritative
          case .preview:
            let speculative = try await preview.process(pcm: part)
            previewUpdates += speculative.encoderUpdates - previewBranchUpdates
            previewBranchUpdates = speculative.encoderUpdates
            // The seeded predictor preserves the authoritative token prefix.
            guard speculative.tokenIDs.starts(with: authoritative.tokenIDs) else {
              throw STTError.invalidBundle("speculative preview changed the quality prefix")
            }
            display = try punctuation.display(preview: speculative, quality: authoritative)
            provisional = display.tokenIDs.count > authoritative.tokenIDs.count
          }
          let update = NemotronDualPreviewUpdate(
            display: display, quality: authoritative,
            isProvisional: provisional, previewEncoderUpdates: previewUpdates)
          result = update
          await onUpdate?(update)
        }
        return result!
      } catch {
        failed = true
        throw error
      }
    }

    public func finish() async throws -> NemotronDualPreviewUpdate {
      guard !busy else { throw STTError.busy }
      guard !failed else { throw STTError.invalidState("dual preview requires reset") }
      if let finalResult { return finalResult }
      busy = true
      defer { busy = false }
      do {
        let output = try await quality.finish()
        let result = NemotronDualPreviewUpdate(
          display: output, quality: output,
          isProvisional: false, previewEncoderUpdates: previewUpdates)
        ended = true
        finalResult = result
        return result
      } catch {
        failed = true
        throw error
      }
    }
  }
#endif
