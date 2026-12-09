import Foundation
import Glade

public struct ASROptions: Sendable {
  public var language: GladeLanguage = .english
  public var transcriptionStyle: SpeechTranscriptionStyle?
  public var wordTimings: STTWordTimingPolicy = .notRequested
  /// Include optional native times without requiring a second aligner if they are unavailable.
  public var includeNativeWordTimings = false
  public var alignerDirectory: URL?
  public var vadDirectory: URL?
  public var decoding: ParakeetDecodingMode = .tdt
  public var maximumChunkSeconds: Double = 300
  public var lowLatencyPreview = true
  public var cpuOnly = false
  public var coreMLConcurrency: Int?
  public var fastPrediction = true
  public var compute: GraniteNARComputePolicy = .ane
  public var qwenDecoder: QwenASRDecoderPlacement = .ane
  public var encoderConcurrency: Int?
  public var scheduling: STTRecordingScheduling = .automatic
  public var handoffStorage: STTHandoffStorage = .memory
  public init() {}

  func validateStreamingFileOptions() throws {
    guard wordTimings != .highQuality, alignerDirectory == nil else {
      throw GladeCatalogError.invalid(
        "Nemotron file replay provides native word timings; use standalone alignment for a separate forced-alignment pass"
      )
    }
    guard vadDirectory == nil else {
      throw GladeCatalogError.invalid(
        "Nemotron replay uses its streaming chunk policy, without VAD boundary planning")
    }
    guard !cpuOnly, compute == .ane, qwenDecoder == .ane, decoding == .tdt,
      encoderConcurrency == nil,
      coreMLConcurrency == nil, scheduling == .automatic, handoffStorage == .memory
    else {
      throw GladeCatalogError.invalid("These scheduling controls do not apply to Nemotron file replay")
    }
  }
}
public struct ASRResult: Codable, Sendable {
  public let segments: [STTTranscriptSegment]
  public let audioSeconds, preparationSeconds, inferenceSeconds: Double
  public var text: String { segments.map(\.text).joined(separator: " ") }
  public var rtfx: Double { inferenceSeconds > 0 ? audioSeconds / inferenceSeconds : 0 }
  public init(
    segments: [STTTranscriptSegment], audioSeconds: Double, preparationSeconds: Double,
    inferenceSeconds: Double
  ) {
    self.segments = segments
    self.audioSeconds = audioSeconds
    self.preparationSeconds = preparationSeconds
    self.inferenceSeconds = inferenceSeconds
  }
}
private actor ASRCollector {
  var segments: [STTTranscriptSegment] = []
  let start = ProcessInfo.processInfo.systemUptime
  var prepared: Double?
  func append(_ segment: STTTranscriptSegment) { segments.append(segment) }
  func markPrepared() { if prepared == nil { prepared = ProcessInfo.processInfo.systemUptime } }
  func result(duration: Double) -> ASRResult {
    let end = ProcessInfo.processInfo.systemUptime
    let prepared = prepared ?? start
    return ASRResult(
      segments: segments, audioSeconds: duration, preparationSeconds: prepared - start,
      inferenceSeconds: end - prepared)
  }
}

public enum ASRRuntime {
  public static func makeRecognizer(directory: URL, options: ASROptions = .init()) throws
    -> any STTTranscribing
  {
    let metadata =
      try JSONSerialization.jsonObject(
        with: Data(contentsOf: directory.appending(path: "metadata.json"))) as? [String: Any]
    let format = metadata?["format"] as? String ?? ""
    let fixedFormats = [
      "granite-turboctc-coreai-v1", "parakeet-tdt-coreai-v1", "parakeet-hybrid-coreai-v1",
      "cohere-transcribe-coreai-v1", "cohere-transcribe-coreai-v2", "qwen3-asr-coreai-v1",
      "parakeet-hybrid-coreml-v1",
      "parakeet-tdt-coreml-v1",
    ]
    if options.transcriptionStyle != nil && format != "cohere-transcribe-coreai-v2" {
      throw GladeCatalogError.invalid(
        "Runtime transcription style selection requires a Cohere Transcribe 2 bundle")
    }
    if options.cpuOnly && !format.hasSuffix("coreml-v1") {
      throw GladeCatalogError.invalid("CPU-only scheduling is available here for Core ML bundles")
    }
    if options.compute != .ane && fixedFormats.contains(format) {
      throw GladeCatalogError.invalid("Hybrid scheduling requires a tiled STT bundle")
    }
    if options.qwenDecoder != .ane && format != "qwen3-asr-coreai-v1" {
      throw GladeCatalogError.invalid("Qwen decoder placement requires a Qwen3-ASR bundle")
    }
    if options.decoding == .ctc
      && !["parakeet-hybrid-coreai-v1", "parakeet-hybrid-coreml-v1"].contains(format)
    {
      throw GladeCatalogError.invalid("CTC decoding requires a hybrid TDT/CTC bundle")
    }
    if options.encoderConcurrency != nil
      && !["granite-turboctc-coreai-v1", "parakeet-tdt-coreai-v1", "parakeet-hybrid-coreai-v1"]
        .contains(format)
    {
      throw GladeCatalogError.invalid("This bundle does not expose encoder concurrency")
    }
    if options.coreMLConcurrency != nil && !format.hasSuffix("coreml-v1") {
      throw GladeCatalogError.invalid("Core ML concurrency requires a Core ML bundle")
    }
    switch metadata?["format"] as? String {
    case "granite-turboctc-coreai-v1":
      return try TurboCTCModelBundle(directory: directory).makeTranscriber(
        encoderConcurrency: options.encoderConcurrency ?? 2)
    case "parakeet-tdt-coreai-v1":
      return try ParakeetModelBundle(directory: directory).makeTranscriber(
        encoderConcurrency: options.encoderConcurrency)
    case "parakeet-hybrid-coreai-v1":
      return try ParakeetHybridModelBundle(directory: directory).makeTranscriber(
        mode: options.decoding, encoderConcurrency: options.encoderConcurrency)
    case "parakeet-hybrid-coreml-v1":
      return try CoreMLHybridTranscriber(
        bundle: CoreMLHybridModelBundle(directory: directory),
        mode: options.decoding, cpuOnly: options.cpuOnly, concurrency: options.coreMLConcurrency,
        fastPrediction: options.fastPrediction)
    case "parakeet-tdt-coreml-v1":
      return try CoreMLParakeetTDTTranscriber(
        directory: directory, cpuOnly: options.cpuOnly, concurrency: options.coreMLConcurrency ?? 1)
    case "cohere-transcribe-coreai-v1", "cohere-transcribe-coreai-v2":
      return try CohereModelBundle(directory: directory).makeTranscriber(
        language: options.language, style: options.transcriptionStyle ?? .verbatim,
        includeWordTimings: options.includeNativeWordTimings || options.wordTimings != .notRequested
      )
    case "qwen3-asr-coreai-v1":
      return try QwenASRModelBundle(directory: directory).makeTranscriber(
        language: options.language.isAutomatic ? nil : options.language,
        decoderPlacement: options.qwenDecoder)
    default:
      return try GraniteNARModelBundle(directory: directory).makeTranscriber(
        computePolicy: options.compute)
    }
  }
  public static func alignment(directory: URL, language: GladeLanguage) throws -> STTForcedAlignment {
    if FileManager.default.fileExists(atPath: directory.appending(path: "acoustic/meta.json").path)
    {
      return try MFAForcedAlignerBundle(directory: directory).alignment()
    }
    if let cohere = try? CohereModelBundle(directory: directory) {
      return try cohere.alignment(language: language)
    }
    #if canImport(CoreAI)
      return STTForcedAlignment(language: language) {
        try QwenForcedAligner(bundle: QwenForcedAlignerBundle(directory: directory))
      }
    #else
      throw STTError.unsupportedPlatform
    #endif
  }
  public static func transcribe(
    directory: URL, file: URL, options: ASROptions = .init(),
    modelStore: GladeModelStore? = nil,
    progress: @escaping @Sendable (String, Double?) async -> Void = { _, _ in },
    receive: @escaping @Sendable (STTTranscriptSegment) async throws -> Void = { _ in }
  ) async throws -> ASRResult {
    let collector = ASRCollector()
    let duration = try STTAudioFileReader(url: file).duration
    let metadata =
      try JSONSerialization.jsonObject(
        with: Data(contentsOf: directory.appending(path: "metadata.json"))) as? [String: Any]
    if metadata?["format"] as? String == "nemotron-rnnt-streaming-coreai-v1" {
      try options.validateStreamingFileOptions()
      #if canImport(CoreAI)
        let runtime = try NemotronLiveTranscriber(
          bundle: NemotronModelBundle(directory: directory),
          language: options.language, wordTimings: options.wordTimings, lowLatencyPreview: false)
        do {
          await progress("Preparing live transcription", nil)
          try await runtime.prepare()
          await collector.markPrepared()
          let reader = try STTAudioFileReader(url: file)
          while let pcm = try reader.readMono16k(seconds: 1.12) {
            try Task.checkCancellation()
            let update = try await runtime.process(pcm: pcm, policy: .catchUp)
            await progress(
              "Transcribing", min(1, Double(update.samplesReceived) / 16000 / max(duration, 0.001)))
          }
          let final = try await runtime.finish()
          let segment = STTTranscriptSegment(
            text: final.text, startSample: 0, sampleCount: final.samplesReceived,
            tokenIDs: final.tokenIDs, wordTimings: final.wordTimings)
          await collector.append(segment)
          try await receive(segment)
          try await runtime.unload()
        } catch {
          try? await runtime.unload()
          throw error
        }
      #else
        throw STTError.unsupportedPlatform
      #endif
    } else {
      let runtime = try makeRecognizer(directory: directory, options: options)
      #if canImport(CoreAI)
        let batched = runtime as? any STTBatchTranscribing
        let supportsVAD = await batched?.supportsRecordingVAD ?? true
        var vadDirectory = supportsVAD ? options.vadDirectory : nil
        if supportsVAD, vadDirectory == nil, let modelStore, let batched,
          let modelDirectory = await batched.recordingPauseDetectorDirectory
        {
          await progress("Preparing speech detection", nil)
          vadDirectory = try await modelStore.recordingVADDirectory(for: modelDirectory)
        }
        let vad = try vadDirectory.map { try SileroVAD(directory: $0) }
      #else
        let vad: (any VoiceActivityDetecting)? = nil
      #endif
      let aligner = try options.alignerDirectory.map {
        try alignment(directory: $0, language: options.language)
      }
      let recording = try STTRecordingTranscriber(
        runtime: runtime, vad: vad,
        maximumChunkSeconds: options.maximumChunkSeconds, scheduling: options.scheduling,
        handoffStorage: options.handoffStorage,
        wordTimings: options.wordTimings, alignment: aligner)
      await progress("Preparing transcription", nil)
      try await recording.transcribe(
        fileURL: file, onPrepared: { await collector.markPrepared() },
        onProgress: { value in
          await progress(
            String(describing: value.phase).capitalized,
            value.phase == .loading || value.phase == .finalizing
              ? nil : value.passFractionCompleted)
        }
      ) { segment in
        await collector.append(segment)
        try await receive(segment)
      }
    }
    return await collector.result(duration: duration)
  }
}
