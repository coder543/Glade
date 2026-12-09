#if canImport(CoreAI)
  import Foundation

  /// Selects the requested live preview supported by the installed bundle. Existing
  /// single-mode weights remain usable. Final output always comes from quality.
  public actor NemotronLiveTranscriber: STTLiveTranscribing {
    private let single: NemotronStreamingTranscriber?
    private let dual: NemotronDualPreviewTranscriber?
    public nonisolated let usesLowLatencyPreview: Bool

    /// Set `lowLatencyPreview` to false to use only the quality stream, without
    /// loading or evaluating the speculative runtime. When true, bundles without
    /// preview entrypoints still use quality-only transcription.
    public init(
      bundle: NemotronModelBundle, language: GladeLanguage = .automatic,
      wordTimings: STTWordTimingPolicy = .notRequested,
      lowLatencyPreview: Bool = true
    ) throws {
      usesLowLatencyPreview = lowLatencyPreview && bundle.supportsLowLatencyPreview
      if usesLowLatencyPreview {
        dual = try NemotronDualPreviewTranscriber(
          bundle: bundle, language: language, wordTimings: wordTimings)
        single = nil
      } else {
        single = try NemotronStreamingTranscriber(
          bundle: bundle, language: language, wordTimings: wordTimings)
        dual = nil
      }
    }
    public func prepare() async throws {
      if let dual { try await dual.prepare() } else { try await single!.prepare() }
    }
    public func reset() async throws {
      if let dual { try await dual.reset() } else { try await single!.reset() }
    }
    public func unload() async throws {
      if let dual { try await dual.unload() } else { try await single!.unload() }
    }
    public func suspend() async throws {
      if let dual { try await dual.suspend() } else { try await single!.suspend() }
    }
    @discardableResult
    public func process(
      pcm pcm16k: STTMono16kPCM, policy: NemotronPreviewPolicy = .live,
      onUpdate: (@Sendable (NemotronStreamingUpdate) async -> Void)? = nil
    ) async throws -> NemotronStreamingUpdate {
      if let dual {
        return try await dual.process(
          pcm: pcm16k, policy: policy,
          onUpdate: { update in
            await onUpdate?(update.display)
          }
        ).display
      }
      let update = try await single!.process(pcm: pcm16k)
      await onUpdate?(update)
      return update
    }
    public func finish() async throws -> NemotronStreamingUpdate {
      if let dual { return try await dual.finish().quality }
      return try await single!.finish()
    }
  }
#endif
