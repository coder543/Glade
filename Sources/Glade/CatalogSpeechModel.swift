import Foundation

/// Options for `GladeCatalogModel.makeSpeechTranscriber(at:options:)`. Every
/// typed bundle factory accepts preparation progress; the catalog
/// factory forwards it (and the other shared knobs) instead of dropping
/// them. Deliberately not expressed here (use the typed bundles):
/// experimental GPU placements (Granite compute policy, Qwen decoder
/// placement) and Cohere batch-size/reuse knobs. Everything else shared
/// is forwarded; anything accepted here reaches its runtime.
public struct STTSpeechTranscriberOptions: Sendable {
  /// Spoken language. Nil selects each bundle's own default (automatic
  /// detection where the model supports it). The factory validates the
  /// language against the model's declared languages; only families with
  /// a language parameter consume it beyond that check.
  public var language: GladeLanguage?
  /// Cohere transcription style. Nil keeps the family default (`.clean`
  /// for Cohere Transcribe 2.x, verbatim for the legacy bundle). Setting
  /// this for a non-Cohere model is an error.
  public var style: SpeechTranscriptionStyle?
  /// Whether Cohere bundles produce word timings. Nil keeps the bundle
  /// default (timings on). Setting this for a non-Cohere model is an error.
  public var includeWordTimings: Bool?
  /// Encoder parallelism where the family exposes it; nil keeps the
  /// bundle's runtime-policy default.
  public var encoderConcurrency: Int?
  /// Hybrid Parakeet decoding mode; nil keeps the bundle default.
  public var hybridDecodingMode: ParakeetDecodingMode?
  /// Granite NAR shape retention; nil keeps the bundle default.
  public var retainAllShapes: Bool?
  public var preparationProgress: (@Sendable (STTPreparationProgress) async -> Void)?

  public init(
    language: GladeLanguage? = nil,
    style: SpeechTranscriptionStyle? = nil,
    includeWordTimings: Bool? = nil,
    encoderConcurrency: Int? = nil,
    hybridDecodingMode: ParakeetDecodingMode? = nil,
    retainAllShapes: Bool? = nil,
    preparationProgress: (@Sendable (STTPreparationProgress) async -> Void)? = nil
  ) {
    self.language = language
    self.style = style
    self.includeWordTimings = includeWordTimings
    self.encoderConcurrency = encoderConcurrency
    self.hybridDecodingMode = hybridDecodingMode
    self.retainAllShapes = retainAllShapes
    self.preparationProgress = preparationProgress
  }
}

/// Resolves a locale to one of a live bundle's supported language tags:
/// exact tag, then language-region, then bare language, then any
/// supported tag with the same language (metadata sometimes carries only
/// a regional spelling such as "sw-KE").
/// Catalog language codes and bundle prompt tags disagree on aliases
/// (catalog "no" vs bundle "nb-NO", catalog "tl" vs bundle "fil-*",
/// "cmn" vs "zh-*"); every catalog language comparison normalizes
/// through this table so the spellings can never drift apart again.
func canonicalCatalogLanguageCode(_ tag: String) -> String {
  if let language = GladeLanguage(identifier: tag) { return language.code }
  return tag.split(separator: "-").first.map { $0.lowercased() } ?? tag
}

func liveLanguageHint(for language: GladeLanguage, supported: [String]) -> String? {
  guard !language.isAutomatic else { return nil }
  var candidates = [language.identifier]
  // Maximal-default region (en -> en-US, fr -> fr-FR, zh-Hant ->
  // zh-TW) outranks the bare code: regional-only key sets must pick
  // the maximal region, not the lexicographically first regional tag.
  if let maximal = GladeLanguage(
    identifier: Locale(identifier: language.identifier).language.maximalIdentifier),
    let maximalRegion = maximal.region
  {
    candidates.append(language.code + "-" + maximalRegion)
  }
  if let region = language.region { candidates.append(language.code + "-" + region) }
  candidates.append(language.code)
  if let exact = candidates.first(where: supported.contains) { return exact }
  return supported.sorted().first { canonicalCatalogLanguageCode($0) == language.code }
}

extension GladeCatalogModel {
  public func supports(_ language: GladeLanguage) -> Bool {
    guard !language.isAutomatic else { return false }
    return languageCodes?.contains(language.code) == true
  }

  /// The model's declared languages as typed values, sorted by
  /// identifier; empty when the catalog entry declares none.
  public var languages: [GladeLanguage] {
    (languageCodes ?? []).compactMap { GladeLanguage(identifier: $0) }
      .sorted { $0.identifier < $1.identifier }
  }

  /// Core AI speech distributions that can use the shared native speech lifecycle.
  public var isCoreAISpeechModel: Bool {
    (task == .asr || task == .liveASR) && family != .hybridCoreML
  }

  /// Stable relative directories let clients share one installed bundle.
  public var speechStorageDirectory: String {
    switch id {
    case "granite-4.1": return "GraniteSpeechCoreAI"
    case "granite-5": return "GraniteTurboCTCCoreAI"
    case "cohere": return "CohereTranscribeCoreAI"
    case "qwen-asr": return "QwenASRCoreAI"
    case "parakeet-ultra": return "ParakeetUltraCoreAI"
    case "silero": return "SileroVADCoreAI"
    case "nemotron-en": return "NemotronCoreAI/nemotronEnglish"
    case "nemotron-multilingual": return "NemotronCoreAI/nemotronMultilingual"
    case "parakeet-v2-fast": return "ParakeetV2CoreAI/fast"
    case "parakeet-v2-quality": return "ParakeetV2CoreAI/quality"
    case "parakeet-v3-fast": return "ParakeetV3CoreAI/fast"
    case "parakeet-v3-quality": return "ParakeetV3CoreAI/quality"
    default:
      if id == "parakeet-110-fast" { return "Parakeet110CoreAI/fast" }
      if id == "parakeet-110-quality" { return "Parakeet110CoreAI/quality" }
      return "Glade/" + id
    }
  }

  public var profile: String? {
    ["fast/", "quality/"].contains(prefix) ? String(prefix.dropLast()) : nil
  }

  public var supportsCohereTranscriptionModes: Bool {
    family == .cohere && (id == "cohere-2" || id == "cohere-2-nano")
  }

  public var supportsRecordingVAD: Bool { !supportsCohereTranscriptionModes }

  /// Whether recordings from this model need a forced-alignment pass for
  /// word timings (Granite NAR, legacy Cohere, and Qwen ASR produce no
  /// native timings; Cohere 2.x and the Parakeet families do).
  public var requiresForcedAlignment: Bool {
    family == .granite || id == "cohere" || family == .qwenASR
  }

  /// Whether this model only ever produces native word timings, so a
  /// forced aligner would never be consulted.
  public var usesNativeWordTimingsOnly: Bool { supportsCohereTranscriptionModes }

  public var trimsLongRecordingPauses: Bool {
    supportsRecordingVAD && family.trimsLongRecordingPauses
  }

  public var speechDownloadFiles: [String] {
    let sidecars: [String]
    switch family {
    case .granite: sidecars = ["metadata.json", "embeddings.f16", "tokenizer.json"]
    case .turboCTC: sidecars = ["metadata.json", "tokenizer.json"]
    case .cohere:
      sidecars =
        [
          "metadata.json", "decoder-graph.json", "embeddings.f32", "embeddings.json",
          "vocabulary.json", "prompts.json", "mel-filter.f32", "window.f32",
        ]
        + (supportsCohereTranscriptionModes ? ["tokenizer.json", "alignment-tokenizer.json"] : [])
    case .qwenASR:
      sidecars = [
        "metadata.json", "embeddings.f16", "tokenizer.json", "prompts.json", "mel-filter.f32",
        "window.f32",
      ]
    case .nemotron:
      sidecars = [
        "metadata.json", "embeddings.f16", "vocabulary.json", "mel-filter.f32", "window.f32",
      ]
    case .parakeet, .hybrid:
      var files = [
        "metadata.json", "runtime.json", "vocabulary.json", "mel-filter.f32", "window.f32",
      ]
      if id == "bark-plus" || id == "bark-pro" {
        files += ["decoder.bin", "decoder-packed.json"]
      } else if id.hasPrefix("phonon-") {
        files += ["decoder.i6", "decoder-packed.json"]
      } else {
        files += ["decoder.f32", "decoder.json"]
      }
      if id == "parakeet-ultra" { files += ["vad.f32", "vad.json"] }
      if id == "phonon-size" { files += ["encoder.fv", "encoder-packed.json"] }
      sidecars = files
    default: sidecars = []
    }
    return sidecars + ["LICENSE", "README.md"]
      + (transcriptionStyle != nil || supportsCohereTranscriptionModes ? ["NOTICE"] : [])
  }

  private var speechSourceRepository: String? {
    switch id {
    case "fluid-speech-pro-clean", "fluid-speech-pro-verbatim":
      return "FluidVoice-Labs/fluid-speech-pro"
    case "cohere": return CohereModelBundle.repository
    case "cohere-2": return "CohereLabs/cohere-transcribe-2.0"
    case "cohere-2-nano": return "CohereLabs/cohere-transcribe-2.0-nano"
    case "bark-plus": return "ConwayResearch/Underdog-Bark-3.0-Plus"
    case "bark-pro": return "ConwayResearch/Underdog-Bark-3.0-Pro"
    case "parakeet-ultra": return "moondream/parakeet-ultra"
    case "parakeet-v2-fast", "parakeet-v2-quality": return "nvidia/parakeet-tdt-0.6b-v2"
    case "parakeet-v3-fast", "parakeet-v3-quality": return "nvidia/parakeet-tdt-0.6b-v3"
    case "phonon-lut4", "phonon-lut6", "phonon-size": return "FermionResearch/Phonon-2"
    case "nemotron-en": return "nvidia/nemotron-speech-streaming-en-0.6b"
    case "nemotron-multilingual": return "nvidia/nemotron-3.5-asr-streaming-0.6b"
    default: return nil
    }
  }

  public func speechModelNames(at directory: URL) throws -> [String] {
    switch family {
    case .granite: return try GraniteNARModelBundle(directory: directory).modelNames
    case .turboCTC: return try TurboCTCModelBundle(directory: directory).modelNames
    case .qwenASR: return try QwenASRModelBundle(directory: directory).modelNames
    case .cohere: return try cohereBundle(at: directory).modelNames
    case .hybrid:
      let bundle = try ParakeetHybridModelBundle(directory: directory)
      guard bundle.profile == profile else {
        throw STTError.unsupportedConfiguration("Unexpected speech model profile")
      }
      return bundle.modelNames
    case .parakeet:
      let bundle = try ParakeetModelBundle(directory: directory)
      guard bundle.repository == speechSourceRepository,
        profile == nil || bundle.profile == profile,
        transcriptionStyle == nil || bundle.transcriptionStyle == transcriptionStyle?.rawValue,
        id != "parakeet-ultra"
          || (bundle.nativeVAD != nil && bundle.runtimePolicy?.chunkPolicy == "learned")
      else { throw STTError.unsupportedConfiguration("Unexpected speech model identity or profile") }
      return bundle.modelNames
    case .nemotron:
      let bundle = try NemotronModelBundle(directory: directory)
      guard bundle.repository == speechSourceRepository, bundle.usesANEDecoder else {
        throw STTError.unsupportedConfiguration("Unexpected streaming speech model")
      }
      return bundle.modelNames
    default: throw STTError.unsupportedConfiguration("This catalog entry is not a Core AI speech model")
    }
  }

  private func cohereBundle(at directory: URL) throws -> CohereModelBundle {
    let bundle = try CohereModelBundle(directory: directory)
    guard bundle.sourceRepository == speechSourceRepository else {
      throw STTError.unsupportedConfiguration("Unexpected Cohere speech model")
    }
    return bundle
  }

  public func speechModelFiles(at directory: URL) throws -> [String] {
    let cohere = family == .cohere ? try cohereBundle(at: directory) : nil
    let names = try cohere?.modelNames ?? speechModelNames(at: directory)
    if family == .granite { return try GraniteNARModelBundle(directory: directory).modelFiles }
    if family == .nemotron { return try NemotronModelBundle(directory: directory).modelFiles }
    let hostTiming =
      cohere?.usesHostTimestampProjection == true ? CohereModelBundle.hostTimestampFiles : []
    return speechDownloadFiles.filter { !["LICENSE", "README.md"].contains($0) }
      + hostTiming
      + names.flatMap { name in
        ["main.mlirb", "main.hash", "metadata.json"].map { name + ".aimodel/" + $0 }
      }
  }

  /// Creates an offline transcriber for this catalog model, carrying the
  /// preparation-progress and placement options the typed bundle
  /// factories accept. Family-specific knobs that are not expressed here
  /// remain available on the typed bundles.
  public func makeSpeechTranscriber(
    at directory: URL, options: STTSpeechTranscriberOptions = .init()
  ) throws -> any STTTranscribing {
    let language = options.language
    if let language, !language.isAutomatic, !supports(language), !supportsCohereTranscriptionModes {
      throw STTError.unsupportedLanguage("Unsupported speech language")
    }
    // Explicitly-set knobs a family cannot honor are errors, never silent
    // drops: nil always means "family default" and is accepted everywhere.
    if options.style != nil || options.includeWordTimings != nil, family != .cohere {
      throw STTError.invalidInput("style and includeWordTimings apply only to Cohere models")
    }
    if options.encoderConcurrency != nil,
      ![ModelFamily.turboCTC, .cohere, .hybrid, .parakeet].contains(family)
    {
      throw STTError.invalidInput("encoderConcurrency is not supported by this model family")
    }
    if options.retainAllShapes != nil, family != .granite {
      throw STTError.invalidInput("retainAllShapes applies only to Granite models")
    }
    _ = try speechModelNames(at: directory)
    switch family {
    case .granite:
      return try GraniteNARModelBundle(directory: directory).makeTranscriber(
        retainAllShapes: options.retainAllShapes,
        preparationProgress: options.preparationProgress)
    case .turboCTC:
      return try TurboCTCModelBundle(directory: directory).makeTranscriber(
        encoderConcurrency: options.encoderConcurrency ?? 2,
        preparationProgress: options.preparationProgress)
    case .cohere:
      let language = language ?? (supportsCohereTranscriptionModes ? .automatic : .english)
      // Only Cohere Transcribe 2.x bundles accept a style choice; the
      // legacy bundle rejects anything but verbatim, so the clean
      // default must not leak into it.
      let style = supportsCohereTranscriptionModes ? (options.style ?? .clean) : .verbatim
      return try CohereModelBundle(directory: directory).makeTranscriber(
        language: language, style: style,
        includeWordTimings: options.includeWordTimings ?? true,
        encoderConcurrency: options.encoderConcurrency,
        preparationProgress: options.preparationProgress)
    case .qwenASR:
      // The Qwen transcriber maps the canonical tl code back to
      // upstream's fil prompt key itself.
      let qwenLanguage = language
      return try QwenASRModelBundle(directory: directory).makeTranscriber(
        language: qwenLanguage,
        preparationProgress: options.preparationProgress)
    case .hybrid:
      return try ParakeetHybridModelBundle(directory: directory).makeTranscriber(
        mode: options.hybridDecodingMode,
        encoderConcurrency: options.encoderConcurrency,
        preparationProgress: options.preparationProgress)
    case .parakeet:
      return try ParakeetModelBundle(directory: directory).makeTranscriber(
        encoderConcurrency: options.encoderConcurrency,
        preparationProgress: options.preparationProgress)
    default: throw STTError.invalidInput("This model requires a streaming speech session")
    }
  }

  /// Creates the live streaming transcriber for this catalog model. The
  /// bundle's supported locales are authoritative; a locale with no
  /// matching supported language is rejected here instead of failing
  /// later inside the runtime's prompt validation.
  #if canImport(CoreAI)
    public func makeLiveTranscriber(
      at directory: URL, language: GladeLanguage? = nil,
      wordTimings: STTWordTimingPolicy = .notRequested,
      lowLatencyPreview: Bool = true
    ) throws -> any STTLiveTranscribing<NemotronStreamingUpdate> {
      guard family == .nemotron else {
        throw STTError.invalidInput("This model requires an offline speech session")
      }
      _ = try speechModelNames(at: directory)
      let bundle = try NemotronModelBundle(directory: directory)
      return try bundle.makeLiveTranscriber(
        language: language, wordTimings: wordTimings, lowLatencyPreview: lowLatencyPreview)
    }
  #endif

  /// Every runtime file this catalog entry requires under `directory`,
  /// generalized to non-ASR families (Silero, diarization, aligners)
  /// whose bundles publish their own file lists.
  public func files(at directory: URL) throws -> [String] {
    switch family {
    case .silero:
      return [
        "metadata.json", "silero.aimodel/main.mlirb", "silero.aimodel/main.hash",
        "silero.aimodel/metadata.json",
      ]
    case .diarizer:
      return try NemotronDiarizationModelBundle(directory: directory).modelFiles
    case .mfa:
      return MFAForcedAlignerBundle.requiredFiles
    case .qwenAligner:
      return try QwenForcedAlignerBundle(directory: directory).modelFiles
    default:
      return try speechModelFiles(at: directory)
    }
  }

  #if canImport(CoreAI)
    /// Creates the Silero VAD for this catalog model.
    public func makeVAD(
      at directory: URL, computePolicy: SileroVAD.ComputePolicy = .cpu
    ) throws -> any VoiceActivityDetecting {
      guard family == .silero else {
        throw STTError.invalidInput("This catalog entry is not a VAD model")
      }
      return try SileroVAD(directory: directory, computePolicy: computePolicy)
    }

    /// Creates the diarizer for this catalog model.
    public func makeDiarizer(at directory: URL) throws -> any STTDiarizing {
      guard family == .diarizer else {
        throw STTError.invalidInput("This catalog entry is not a diarization model")
      }
      return try NemotronDiarizer(bundle: NemotronDiarizationModelBundle(directory: directory))
    }
  #endif

  /// Creates the forced aligner for this catalog model (MFA, Qwen, or
  /// Cohere's native alignment runtime where the bundle provides one).
  public func makeForcedAligner(at directory: URL) throws -> any STTForcedAligning {
    switch family {
    case .mfa:
      return MFAForcedAligner(bundle: try MFAForcedAlignerBundle(directory: directory))
    case .qwenAligner:
      #if canImport(CoreAI)
        return try QwenForcedAligner(bundle: QwenForcedAlignerBundle(directory: directory))
      #else
        throw STTError.unsupportedPlatform
      #endif
    case .cohere:
      return try cohereBundle(at: directory).makeForcedAligner()
    default:
      throw STTError.invalidInput("This catalog entry has no forced aligner")
    }
  }

  /// Live word aligner backed by this catalog model's forced aligner.
  public func makeLiveWordAligner(
    at directory: URL, language: GladeLanguage = .english, windowSeconds: Double = 8
  ) throws -> STTLiveWordAligner {
    try STTLiveWordAligner(
      aligner: makeForcedAligner(at: directory), language: language,
      windowSeconds: windowSeconds)
  }

  /// Resolves a complete download plan for this model from one Hub
  /// snapshot: catalog-filtered files sorted largest-first, with the
  /// declared runtime set and every .aimodel graph required to be
  /// present. Transfer engines stay with the client; this owns only
  /// the manifest decision both clients duplicated.
  public func downloadPlan(
    siblings: [(path: String, bytes: Int64)], sha: String
  ) throws -> GladeDownloadPlan {
    guard isCoreAISpeechModel else {
      throw STTError.invalidInput("Download plans cover Core AI speech models")
    }
    guard !sha.isEmpty, sha.allSatisfy(\.isHexDigit) else {
      throw STTError.invalidInput("Invalid Hub snapshot revision")
    }
    var files: [GladeDownloadPlan.File] = []
    var seen = Set<String>()
    for sibling in siblings where sibling.path.hasPrefix(prefix) {
      let path = String(sibling.path.dropFirst(prefix.count))
      guard !path.split(separator: "/", omittingEmptySubsequences: false)
        .contains(where: { $0.isEmpty || $0 == "." || $0 == ".." }),
        !path.contains("\\")
      else { throw STTError.invalidInput("Unsafe path in model inventory: \(path)") }
      guard includes(path) else { continue }
      guard sibling.bytes > 0, seen.insert(path).inserted else {
        throw STTError.invalidInput("Invalid or duplicate file in model inventory: \(path)")
      }
      files.append(.init(path: path, bytes: sibling.bytes))
    }
    let paths = Set(files.map(\.path))
    // Mirror on-disk validation: LICENSE/README are not required, NOTICE
    // is required wherever the catalog lists it, and Cohere modes models
    // require their host-timestamp files. (A graph missing *entirely* from
    // the inventory cannot be detected without the bundle; graph trios
    // present in the inventory are checked below, and clients validate
    // the staged bundle before publishing in any case.)
    var required = Set(speechDownloadFiles).subtracting(["LICENSE", "README.md"])
    if supportsCohereTranscriptionModes {
      required.formUnion(CohereModelBundle.hostTimestampFiles)
    }
    let graphs = Set(
      paths.compactMap { path -> String? in
        guard let root = path.split(separator: "/").first, root.hasSuffix(".aimodel") else {
          return nil
        }
        return String(root)
      })
    let graphFiles = graphs.flatMap { graph in
      ["main.mlirb", "main.hash", "metadata.json"].map { graph + "/" + $0 }
    }
    guard !files.isEmpty, required.isSubset(of: paths), !graphs.isEmpty,
      Set(graphFiles).isSubset(of: paths)
    else { throw STTError.unsupportedConfiguration("Incomplete model download inventory") }
    return GladeDownloadPlan(
      revision: sha, files: files.sorted { $0.bytes > $1.bytes })
  }

  /// Specializes and loads the runtime once so a later first use does not
  /// pay compilation cost, then unloads it — retains nothing. For live
  /// models the live runtime is prepared; offline models use the catalog
  /// factory with `options` (language is overridden per call by the caller
  /// if they set one).
  public func prepareForUse(
    at directory: URL, options: STTSpeechTranscriberOptions = .init()
  ) async throws {
    if task == .liveASR {
      #if canImport(CoreAI)
        let runtime = try makeLiveTranscriber(at: directory, language: options.language)
        do {
          try await runtime.prepare()
          try? await runtime.unload()
        } catch {
          try? await runtime.unload()
          throw error
        }
      #else
        throw STTError.unsupportedPlatform
      #endif
    } else {
      let runtime = try makeSpeechTranscriber(at: directory, options: options)
      do {
        try await runtime.prepare()
        try? await runtime.unload()
      } catch {
        try? await runtime.unload()
        throw error
      }
    }
  }

  /// Verifies every runtime file the bundle declares is present under
  /// `directory`. Strict validation additionally requires regular,
  /// non-symlink files with nonzero size.
  public func validate(at directory: URL, strict: Bool = false) throws {
    for file in try files(at: directory) {
      let url = directory.appending(path: file)
      if strict {
        let value = try url.resourceValues(forKeys: [
          .isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey,
        ])
        guard value.isRegularFile == true, value.isSymbolicLink != true, (value.fileSize ?? 0) > 0
        else { throw STTError.invalidBundle("Missing model file: \(file)") }
      } else {
        guard FileManager.default.fileExists(atPath: url.path)
        else { throw STTError.invalidBundle("Missing model file: \(file)") }
      }
    }
  }

  public func isInstalled(at directory: URL) -> Bool {
    (try? validate(at: directory)) != nil
  }

  /// Top-level runtime roots (model names) for update checks.
  public func runtimeRoots(at directory: URL) throws -> Set<String> {
    Set(try files(at: directory).map { String($0.split(separator: "/")[0]) })
  }

  public func warnsOnMissingANE(assetName: String) -> Bool {
    family != .parakeet || !["decoder.aimodel", "decoder.aimodelc"].contains(assetName)
  }
}
