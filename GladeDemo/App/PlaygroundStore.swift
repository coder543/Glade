import Foundation
import Glade
import GladeTools
import Observation
import SwiftModelHub

struct ASRTimingResult: Identifiable, Codable {
  let id, name: String
  let words: [STTWordTiming]
  let seconds: Double?
}

enum InitialModelDownload: Equatable {
  case bundle
  case language(String)
  case chooseLanguage

  static func selection(catalog: ModelLanguageDownloads?, userLanguage: String) -> Self {
    guard let catalog else { return .bundle }
    if catalog.languages.count == 1 { return .language(catalog.languages[0].id) }
    let normalized = userLanguage.replacingOccurrences(of: "_", with: "-").lowercased()
    if let exact = catalog.languages.first(where: { $0.id.lowercased() == normalized }) {
      return .language(exact.id)
    }
    let locale = Locale(identifier: userLanguage)
    let code = locale.language.languageCode?.identifier
    let matches = catalog.languages.filter {
      Locale(identifier: $0.id).language.languageCode?.identifier == code
    }
    guard let first = matches.first else { return .chooseLanguage }
    if let region = locale.region?.identifier,
      let regional = matches.first(where: { Locale(identifier: $0.id).region?.identifier == region }
      )
    {
      return .language(regional.id)
    }
    return .language(matches.first(where: { $0.id == catalog.defaultLanguage })?.id ?? first.id)
  }
}

struct DemoASRServices: Sendable {
  var transcribe:
    @Sendable (
      URL, URL, ASROptions, GladeModelStore,
      @escaping @Sendable (String, Double?) async -> Void,
      @escaping @Sendable (STTTranscriptSegment) async throws -> Void
    ) async throws -> ASRResult
  var align:
    @Sendable (
      URL, URL, [STTTranscriptSegment], GladeLanguage,
      @escaping @Sendable (Double) async -> Void
    ) async throws -> [STTWordTiming]
  static let live = DemoASRServices(
    transcribe: {
      try await ASRRuntime.transcribe(
        directory: $0, file: $1, options: $2, modelStore: $3, progress: $4, receive: $5)
    },
    align: {
      try await AudioAnalysis.align(
        directory: $0, file: $1, segments: $2, language: $3, progress: $4)
    })
}

struct DemoTTSModelServices: Sendable {
  var voices: @Sendable (URL) throws -> [String]
  var languages: @Sendable (URL) throws -> [TTSRuntime.Language]
  static let live = DemoTTSModelServices(
    voices: { try TTSRuntime.voices(at: $0) },
    languages: { try TTSRuntime.languages(at: $0) })
}

enum MingDemoMode: String, CaseIterable {
  case standard = "Standard"
  case emotion = "Emotion"
  case delivery = "Delivery"
  case dialect = "Dialect"
  case voiceDesign = "Voice design"
  case instruction = "Speaking instruction"
}

@MainActor @Observable final class PlaygroundStore {
  enum Tab: Hashable { case asr, tts, settings }
  var tab: Tab = .asr
  var asrModelID = "cohere-2-nano"
  var ttsModelID = "kokoro"
  var installed = Set<String>()
  var transfers: [String: TransferProgress] = [:]
  var downloading = Set<String>()
  var languageModel: GladeCatalogModel?
  var modelErrors: [String: String] = [:]
  var updates = Set<String>()
  var placements: [String: [ComponentPlacement]] = [:]
  var checkingUpdates = false
  var busy = false
  var status = ""
  var fraction: Double?
  var error: String?
  var asrFile: URL?
  var asrResult: ASRResult?
  var transcript = ""
  var asrLanguage = "en"
  /// The ASR field holds a code ("en", "en-US", "auto"); GladeLanguage
  /// parses all of those. An empty field means automatic detection;
  /// invalid non-empty text falls back to English, the ASROptions default.
  var gladeASRLanguage: GladeLanguage {
    let text = asrLanguage.trimmingCharacters(in: .whitespacesAndNewlines)
    if text.isEmpty { return .automatic }
    return GladeLanguage(identifier: text) ?? .english
  }
  var asrTranscriptionStyle: SpeechTranscriptionStyle = .verbatim
  var timingResults: [ASRTimingResult] = []
  var selectedTimingID = ""
  var timingErrors: [String: String] = [:]
  var useVAD = false
  var useDiarization = false
  var lowLatency = true
  var decoding: ParakeetDecodingMode = .tdt
  var speakerRegions: [AudioRegion] = []
  var speechRegions: [AudioRegion] = []
  var ttsText =
    "Sunlight pours through the trees. A gentle breeze moves across the clearing. Welcome to Glade."
  var ttsVoice = "af_heart"
  var ttsLanguage = "English"
  var ttsSpeed: Double = 1
  var mingMode: MingDemoMode = .standard
  var mingEmotion: MingTTSTask.Emotion = .neutral
  var mingSpeed: MingTTSTask.Speed = .medium
  var mingPitch: MingTTSTask.Level = .medium
  var mingVolume: MingTTSTask.Level = .medium
  var mingDialect: MingTTSTask.Dialect = .sichuanese
  var mingInstruction = ""
  private var previousTinyMode: MingDemoMode = .standard
  private var tinyStandardVoices: [String: String] = [:]
  private var tinyReferenceVoice: String?
  private var tinyInstructionVoice: String?
  var streaming = true
  var memory: SynthesisMemory = .phased
  var alignTTS = true
  var ttsFile: URL?
  var ttsMetrics: TTSRunMetrics?
  var ttsWords: [TTSWordTimingUpdate] = []
  var playbackText = PlaybackText()
  var hasPlaybackText: Bool {
    playbackText.source == ttsText && !playbackText.timings.isEmpty && !voicePreviewPlayer.isPlaying
  }
  var supportsTTSWordTimings: Bool {
    let language = [.moss, .mossLocal].contains(ttsModel.family) ? ttsLanguage : synthesisLanguage
    let base = language.lowercased().split(whereSeparator: { $0 == "-" || $0 == "_" }).first ?? ""
    return base == "en" || base == "english"
  }
  var bufferStatus: TTSBufferStatus?
  var benchmarks: [BenchmarkMeasurement] = []
  var recorder = MicrophoneRecorder()
  var asrPlayer = AudioPlayer()
  var ttsPlayer = AudioPlayer()
  var voicePreviewPlayer = AudioPlayer()
  let models: GladeModelStore
  @ObservationIgnored private let files: HuggingFaceModelAssetManager
  let outputs: URL
  @ObservationIgnored private var operation: Task<Void, Never>?
  @ObservationIgnored private var downloadTasks: [String: Task<Void, Never>] = [:]
  @ObservationIgnored private var bufferObserver: Task<Void, Never>?
  @ObservationIgnored private var revision = 0
  @ObservationIgnored private let asrServices: DemoASRServices
  @ObservationIgnored private let ttsModels: DemoTTSModelServices
  private let historyURL: URL

  init(
    root: URL = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
      .appending(path: "GladeDemo"),
    asrServices: DemoASRServices = .live,
    ttsModels: DemoTTSModelServices = .live
  ) {
    self.asrServices = asrServices
    self.ttsModels = ttsModels
    models = GladeModelStore(root: root.appending(path: "Models"))
    outputs = root.appending(path: "Outputs")
    files = HuggingFaceModelAssetManager(applicationSupportDirectory: root)
    historyURL = root.appending(path: "benchmarks.json")
    benchmarks =
      (try? JSONDecoder().decode([BenchmarkMeasurement].self, from: Data(contentsOf: historyURL)))
      ?? []
    try? FileManager.default.createDirectory(at: outputs, withIntermediateDirectories: true)
  }
  var asrModel: GladeCatalogModel { GladeModelCatalog.models.first { $0.id == asrModelID }! }
  var ttsModel: GladeCatalogModel { GladeModelCatalog.models.first { $0.id == ttsModelID }! }
  var availableASR: [GladeCatalogModel] {
    GladeModelCatalog.models.filter { $0.supportsRecorder && installed.contains($0.id) }
  }
  var availableTTS: [GladeCatalogModel] {
    GladeModelCatalog.models.filter { $0.task == .tts && installed.contains($0.id) }
  }
  var recorderHeading: String {
    if busy { return asrFile != nil ? "Recorded audio" : "Recording unavailable" }
    return installed.contains(asrModelID) ? "Ready to record" : "Speech model required"
  }
  var recorderDetail: String {
    if busy { return status }
    if !installed.contains(asrModelID) { return "Download a speech model in Settings" }
    return asrModel.task == .liveASR
      ? "Live text appears as you speak" : "Transcription begins when you stop"
  }
  var selectedTimingResult: ASRTimingResult? { timingResults.first { $0.id == selectedTimingID } }
  var usesNativeChunking: Bool {
    guard asrModel.family == .parakeet else { return false }
    let directory = models.directory(for: asrModel)
    let metadata = (try? Data(contentsOf: directory.appending(path: "metadata.json"))).flatMap {
      try? JSONSerialization.jsonObject(with: $0) as? [String: Any]
    }
    let policy = (try? Data(contentsOf: directory.appending(path: "runtime.json"))).flatMap {
      try? JSONSerialization.jsonObject(with: $0) as? [String: Any]
    }
    return policy?["chunk_policy"] as? String == "phonon"
      || (metadata?["vad"] is [String: Any] && policy?["chunk_policy"] as? String != "fixed")
  }
  var canUseSileroPlanning: Bool {
    asrModel.task != .liveASR && !usesNativeChunking && asrModel.supportsRecordingVAD
      && !asrModel.trimsLongRecordingPauses
  }
  var voices: [String] {
    (try? ttsModels.voices(models.directory(for: ttsModel)))
      ?? ExampleVoices.forModel(ttsModel.family).map(\.id)
  }
  var synthesisLanguages: [TTSRuntime.Language] {
    (try? ttsModels.languages(models.directory(for: ttsModel))) ?? []
  }
  var synthesisLanguage: String {
    if [.mingTTS, .mingTiny].contains(ttsModel.family) {
      if mingMode == .dialect { return "zh" }
      return synthesisLanguages.first {
        $0.id == ttsLanguage || $0.name.caseInsensitiveCompare(ttsLanguage) == .orderedSame
      }?.id ?? "en"
    }
    if ttsModel.family == .pocket,
      let selected = synthesisLanguages.first(where: {
        $0.id == ttsLanguage || $0.name.caseInsensitiveCompare(ttsLanguage) == .orderedSame
      }), selected.voices.contains(ttsVoice)
    {
      return selected.id
    }
    return synthesisLanguages.first(where: { $0.voices.contains(ttsVoice) })?.id ?? "en"
  }
  var languageVoices: [String] {
    let choices = synthesisLanguages.first(where: { $0.id == synthesisLanguage })?.voices ?? voices
    if ttsModel.family == .mingTiny, mingMode != .standard {
      let references = Set(ExampleVoices.forModel(.mingTiny).map(\.id))
      return choices.filter { references.contains($0) }
    }
    return choices
  }
  var showsMingControls: Bool { [.mingTTS, .mingTiny].contains(ttsModel.family) }
  var allowsUnconditionedVoice: Bool {
    ttsModel.family.supportsUnconditionedVoice
      || (ttsModel.family == .mingTiny && mingMode == .instruction)
  }
  var showsVoicePicker: Bool {
    if ttsModel.family == .mingTiny { return mingMode != .voiceDesign }
    return ttsModel.family != .mingTTS || mingMode == .standard
  }
  var showsLanguagePicker: Bool {
    if ttsModel.family == .mingTiny { return mingMode == .standard }
    return ttsModel.family != .mingTTS || mingMode != .dialect
  }
  var synthesisOptionsComplete: Bool {
    !showsMingControls || ![.voiceDesign, .instruction].contains(mingMode)
      || !mingInstruction.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
  }
  func selectSynthesisLanguage(_ identifier: String) {
    if [.mingTTS, .mingTiny, .pocket].contains(ttsModel.family) {
      ttsLanguage = identifier
      let available = synthesisLanguages.first(where: { $0.id == identifier })?.voices ?? []
      if !available.contains(ttsVoice),
        !(ttsVoice.isEmpty && allowsUnconditionedVoice)
      {
        ttsVoice = defaultSynthesisVoice(in: available)
      }
    } else if let voice = synthesisLanguages.first(where: { $0.id == identifier })?.voices.first {
      ttsVoice = voice
    }
  }
  func changeMingMode() {
    if ttsModel.family == .mingTiny {
      let references = Set(ExampleVoices.forModel(.mingTiny).map(\.id))
      if previousTinyMode == .standard, mingMode != .standard {
        tinyStandardVoices[ttsLanguage] = ttsVoice
      } else if previousTinyMode == .instruction,
        ttsVoice.isEmpty || references.contains(ttsVoice)
      {
        tinyInstructionVoice = ttsVoice
      } else if previousTinyMode != .standard, previousTinyMode != .voiceDesign,
        previousTinyMode != .instruction,
        references.contains(ttsVoice)
      {
        tinyReferenceVoice = ttsVoice
      }
      if mingMode == .standard {
        if let remembered = tinyStandardVoices[ttsLanguage], languageVoices.contains(remembered) {
          ttsVoice = remembered
        }
      } else if mingMode == .instruction {
        let remembered = tinyInstructionVoice ?? ""
        ttsVoice = remembered.isEmpty || languageVoices.contains(remembered) ? remembered : ""
      } else if showsVoicePicker {
        let returningToReferences =
          [.standard, .instruction, .voiceDesign].contains(previousTinyMode)
        if returningToReferences, let remembered = tinyReferenceVoice,
          languageVoices.contains(remembered)
        {
          ttsVoice = remembered
        } else if !languageVoices.contains(ttsVoice) {
          ttsVoice = defaultSynthesisVoice(in: languageVoices)
        }
      }
      previousTinyMode = mingMode
    }
    if mingMode == .standard { reconcileModelSelections() }
  }
  func refresh() async {
    installed = await models.installed()
    reconcileModelSelections()
  }
  func reconcileModelSelections() {
    guard !busy else { return }
    if !installed.contains("silero") { useVAD = false }
    if !installed.contains("diarizer-quality") { useDiarization = false }
    if !installed.contains(asrModelID), let first = availableASR.first {
      asrModelID = first.id
      changeASRModel()
    }
    if !installed.contains(ttsModelID), let first = availableTTS.first {
      ttsModelID = first.id
      changeTTSModel()
    }
    if installed.contains(ttsModelID), showsVoicePicker {
      let availableVoices = languageVoices
      if !availableVoices.isEmpty, !availableVoices.contains(ttsVoice),
        !(ttsVoice.isEmpty && allowsUnconditionedVoice)
      {
        ttsVoice = defaultSynthesisVoice(in: availableVoices)
      }
    }
  }
  func changeASRModel() {
    if !canUseSileroPlanning { useVAD = false }
    if ![.hybrid, .hybridCoreML].contains(asrModel.family) { decoding = .tdt }
  }
  func changeTTSModel() {
    ttsSpeed = 1
    mingMode = .standard
    previousTinyMode = .standard
    tinyStandardVoices = [:]
    tinyReferenceVoice = nil
    tinyInstructionVoice = nil
    ttsLanguage = "English"
    if [.mingTTS, .mingTiny, .pocket].contains(ttsModel.family),
      let language = synthesisLanguages.first(where: { $0.id == "en" }) ?? synthesisLanguages.first
    {
      ttsLanguage = language.id
      ttsVoice = defaultSynthesisVoice(in: language.voices)
    } else {
      ttsVoice = defaultSynthesisVoice(in: voices)
    }
  }
  private func defaultSynthesisVoice(in voices: [String], family: ModelFamily? = nil) -> String {
    if (family ?? ttsModel.family).acceptsReferenceAudio, voices.contains("example-kokoro-heart") {
      return "example-kokoro-heart"
    }
    return voices.contains("af_heart") ? "af_heart" : voices.first ?? ""
  }
  func voiceName(_ id: String) -> String {
    if let voice = ExampleVoices.all.first(where: { $0.id == id }) { return voice.name }
    if ttsModel.family == .kokoro {
      return id.split(separator: "_").dropFirst().joined(separator: " ").capitalized
    }
    if ttsModel.family == .pocket { return id.capitalized }
    if [.mingTTS, .mingTiny].contains(ttsModel.family) {
      let parts = id.split(separator: "_")
      if parts.count == 2, ["US", "UK"].contains(String(parts[0])) {
        return "\(parts[1]) · \(parts[0])"
      }
      return id.replacingOccurrences(of: "_", with: " · ")
    }
    switch id {
    case "af_heart": return "Heart"
    default: return id
    }
  }
  func playVoiceExample(_ url: URL) throws {
    if ttsPlayer.isPlaying { ttsPlayer.toggle() }
    try voicePreviewPlayer.load(url, autoplay: true)
  }
  func download(_ model: GladeCatalogModel, languages: Set<String>? = nil) {
    guard downloadTasks[model.id] == nil else { return }
    modelErrors[model.id] = nil
    downloading.insert(model.id)
    downloadTasks[model.id] = Task {
      defer {
        transfers[model.id] = nil
        downloadTasks[model.id] = nil
        downloading.remove(model.id)
      }
      do {
        var selection = languages
        if selection == nil && !installed.contains(model.id) {
          let catalog = try await models.languageCatalog(model)
          try Task.checkCancellation()
          let userLanguage =
            Locale.preferredLanguages.first ?? Locale.autoupdatingCurrent.identifier
          switch InitialModelDownload.selection(catalog: catalog, userLanguage: userLanguage) {
          case .bundle: break
          case .language(let id): selection = [id]
          case .chooseLanguage:
            languageModel = model
            return
          }
        }
        try await models.download(model, languages: selection) { [self] progress in
          self.transfers[model.id] = progress
        }
        updates.remove(model.id)
        placements[model.id] = nil
        await refresh()
      } catch { if !(error is CancellationError) { modelErrors[model.id] = Self.detail(error) } }
    }
  }
  func removeLanguage(_ language: String, from model: GladeCatalogModel) async {
    guard !busy, downloadTasks[model.id] == nil else { return }
    do {
      try await models.removeLanguage(language, from: model)
      placements[model.id] = nil
      await refresh()
    } catch { modelErrors[model.id] = Self.detail(error) }
  }
  func cancelDownload(_ model: GladeCatalogModel) { downloadTasks[model.id]?.cancel() }
  func delete(_ model: GladeCatalogModel) {
    guard !busy, downloadTasks[model.id] == nil else { return }
    Task {
      do {
        try await models.delete(model)
        placements[model.id] = nil
        await refresh()
      } catch { modelErrors[model.id] = Self.detail(error) }
    }
  }
  func checkUpdates() async {
    guard !checkingUpdates else { return }
    checkingUpdates = true
    defer { checkingUpdates = false }
    for model in GladeModelCatalog.models where installed.contains(model.id) {
      do {
        if try await models.checkUpdate(model) {
          updates.insert(model.id)
        } else {
          updates.remove(model.id)
        }
      } catch { modelErrors[model.id] = Self.detail(error) }
    }
  }
  func clearCache(_ model: GladeCatalogModel) {
    guard !busy else { return }
    placements[model.id] = nil
    run("Clearing model preparation cache") { [models] in
      let directory = models.directory(for: model)
      #if canImport(CoreAI)
        try STTModelCache.deleteEntries(in: directory)
      #endif
    }
  }
  func prepare(_ model: GladeCatalogModel) {
    run("Preparing \(model.name)") {
      self.placements[model.id] = try await ModelPreparation.prepare(
        directory: self.models.directory(for: model))
    }
  }
  func run(_ label: String, work: @escaping @MainActor () async throws -> Void) {
    guard !busy else { return }
    revision += 1
    let current = revision
    busy = true
    error = nil
    status = label
    fraction = nil
    PlatformServices.keepAwake(true)
    operation = Task {
      do { try await work() } catch {
        if !(error is CancellationError) { self.error = Self.detail(error) }
      }
      guard current == revision else { return }
      busy = false
      status = ""
      fraction = nil
      operation = nil
      reconcileModelSelections()
      PlatformServices.keepAwake(false)
    }
  }
  func cancel() {
    if recorder.isRecording { try? recorder.stop() }
    operation?.cancel()
    ttsPlayer.stop()
    bufferObserver?.cancel()
    status = "Cancelling"
  }
  func importedAudio(_ url: URL) {
    run("Opening audio") {
      let copied = try await Self.copyImport(url, into: self.outputs)
      self.asrFile = copied
      self.clearASRResults()
      try self.asrPlayer.load(copied)
    }
  }
  func importedText(_ url: URL) {
    run("Opening text") {
      self.ttsText = try await Task.detached { () throws -> String in
        let access = url.startAccessingSecurityScopedResource()
        defer { if access { url.stopAccessingSecurityScopedResource() } }
        return try ToolText.load(url)
      }.value
    }
  }
  nonisolated static func copyImport(_ url: URL, into directory: URL) async throws -> URL {
    try await Task.detached {
      let access = url.startAccessingSecurityScopedResource()
      defer { if access { url.stopAccessingSecurityScopedResource() } }
      let destination = directory.appending(path: "input-\(UUID().uuidString).\(url.pathExtension)")
      try FileManager.default.copyItem(at: url, to: destination)
      return destination
    }.value
  }
  private func recognitionOptions() throws -> ASROptions {
    var options = ASROptions()
    options.language = gladeASRLanguage
    if asrModel.supportsCohereTranscriptionModes {
      options.transcriptionStyle = asrTranscriptionStyle
      options.includeNativeWordTimings = true
    }
    options.decoding = decoding
    options.wordTimings = asrModel.task == .liveASR ? .requested : .notRequested
    options.lowLatencyPreview = lowLatency
    if useVAD && canUseSileroPlanning {
      let model = try GladeModelCatalog.model("silero")
      guard installed.contains(model.id) else {
        throw GladeCatalogError.invalid("Download Silero VAD in Settings")
      }
      options.vadDirectory = models.directory(for: model)
    }
    return options
  }
  func transcribe() {
    guard !busy, let file = asrFile else { return }
    let model = asrModel
    guard installed.contains(model.id) else {
      download(model)
      return
    }
    run("Preparing transcription") { try await self.recognize(file: file, model: model) }
  }
  private func recognize(file: URL, model: GladeCatalogModel) async throws {
    let options = try recognitionOptions()
    clearASRResults()
    asrResult = try await asrServices.transcribe(
      models.directory(for: model), file, options, models,
      { [self] label, fraction in await self.progress(label, fraction) },
      { [self] segment in await self.appendTranscript(segment.text) }
    )
    try await compareWordTimings(file: file, language: options.language)
    try await analyze(file)
  }
  private func clearASRResults() {
    transcript = ""
    asrResult = nil
    speakerRegions = []
    speechRegions = []
    timingResults = []
    selectedTimingID = ""
    timingErrors = [:]
  }
  private func compareWordTimings(file: URL, language: GladeLanguage) async throws {
    guard let result = asrResult else { return }
    let native = result.segments.flatMap { segment in
      (segment.wordTimings ?? []).map {
        STTWordTiming(
          text: $0.text,
          startSeconds: $0.startSeconds + segment.startSeconds,
          endSeconds: $0.endSeconds + segment.startSeconds)
      }
    }
    if !native.isEmpty {
      timingResults.append(.init(id: "native", name: "Native", words: native, seconds: nil))
      selectedTimingID = "native"
    }
    guard !result.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return }
    let aligners = GladeModelCatalog.models.filter {
      $0.task == .alignment && installed.contains($0.id)
    }
    for model in aligners {
      try Task.checkCancellation()
      progress("Preparing \(model.name)")
      let start = ProcessInfo.processInfo.systemUptime
      do {
        let words = try await asrServices.align(
          models.directory(for: model), file, result.segments, language
        ) { [self] fraction in
          await self.progress("Aligning words · \(model.name)", fraction)
        }
        guard !words.isEmpty else {
          throw GladeCatalogError.invalid("The aligner returned no word timings")
        }
        timingResults.append(
          .init(
            id: model.id, name: model.name, words: words,
            seconds: ProcessInfo.processInfo.systemUptime - start))
        if selectedTimingID.isEmpty { selectedTimingID = model.id }
      } catch {
        if error is CancellationError { throw error }
        try Task.checkCancellation()
        timingErrors[model.name] = Self.detail(error)
      }
    }
  }
  private func appendTranscript(_ text: String) {
    transcript += (transcript.isEmpty ? "" : " ") + text
  }
  func progress(_ label: String, _ fraction: Double? = nil) {
    status = label
    self.fraction = fraction
  }
  private func analyze(_ file: URL) async throws {
    if useDiarization {
      let model = try GladeModelCatalog.model("diarizer-quality")
      guard installed.contains(model.id) else {
        throw GladeCatalogError.invalid("Download Nemotron Diarization Quality in Settings")
      }
      speakerRegions = try await AudioAnalysis.diarize(
        directory: models.directory(for: model), file: file
      ) { [self] fraction in
        await self.progress(
          fraction == nil ? "Loading speaker detection" : "Detecting speakers", fraction)
      }
    }
    if useVAD && canUseSileroPlanning {
      progress("Detecting speech")
      speechRegions = try await AudioAnalysis.speech(
        directory: models.directory(for: GladeModelCatalog.model("silero")), file: file)
    }
  }
  func startRecording() {
    let model = asrModel
    guard installed.contains(model.id) else {
      download(model)
      return
    }
    asrPlayer.stop()
    run("Starting microphone") {
      self.clearASRResults()
      self.asrFile = nil
      try await self.recorder.start(in: self.outputs)
      do {
        if model.task == .liveASR {
          #if canImport(CoreAI)
            let preparationStart = ProcessInfo.processInfo.systemUptime
            let live = try NemotronLiveTranscriber(
              bundle: NemotronModelBundle(directory: self.models.directory(for: model)),
              language: self.gladeASRLanguage, wordTimings: .requested,
              lowLatencyPreview: self.lowLatency)
            do {
              self.progress("Preparing live transcription")
              try await live.prepare()
              let preparation = ProcessInfo.processInfo.systemUptime - preparationStart
              var activeSeconds = 0.0
              var processedSamples = 0
              let reader = try RawPCMReader(url: self.recorder.rawURL!)
              while true {
                try Task.checkCancellation()
                let pcm = try await reader.read()
                if pcm.isEmpty {
                  if !self.recorder.isRecording { break }
                  try await Task.sleep(for: .milliseconds(80))
                  continue
                }
                let catchingUp =
                  !self.recorder.isRecording
                  || self.recorder.seconds - Double(processedSamples) / 16000 > 2.24
                self.progress(catchingUp ? "Catching up" : "Recording")
                let begin = ProcessInfo.processInfo.systemUptime
                let update =
                  try await live.process(
                    pcm: try STTMono16kPCM(samples: pcm), policy: catchingUp ? .catchUp : .live)
                processedSamples += pcm.count
                activeSeconds += ProcessInfo.processInfo.systemUptime - begin
                self.transcript = update.text
              }
              let begin = ProcessInfo.processInfo.systemUptime
              let final = try await live.finish()
              activeSeconds += ProcessInfo.processInfo.systemUptime - begin
              self.transcript = final.text
              self.asrResult = ASRResult(
                segments: [
                  STTTranscriptSegment(
                    text: final.text, startSample: 0, sampleCount: final.samplesReceived,
                    tokenIDs: final.tokenIDs, wordTimings: final.wordTimings)
                ], audioSeconds: Double(final.samplesReceived) / 16000,
                preparationSeconds: preparation, inferenceSeconds: activeSeconds)
              try await live.unload()
            } catch {
              try? await live.unload()
              throw error
            }
          #else
            throw STTError.unsupportedPlatform
          #endif
        } else {
          self.progress("Recording")
          while self.recorder.isRecording {
            try Task.checkCancellation()
            try await Task.sleep(for: .milliseconds(80))
          }
        }
        let file = self.outputs.appending(path: "recording-\(UUID().uuidString).wav")
        try await self.recorder.export(to: file)
        self.asrFile = file
        try self.asrPlayer.load(file)
        if model.task == .asr {
          try await self.recognize(file: file, model: model)
        } else {
          try await self.compareWordTimings(file: file, language: self.gladeASRLanguage)
          try await self.analyze(file)
        }
      } catch {
        try? self.recorder.stop()
        // Keep captured audio even when preparation, inference or cancellation fails.
        let file = self.outputs.appending(path: "recording-\(UUID().uuidString).wav")
        let recovery = Task.detached { [recorder = self.recorder] in
          try await recorder.export(to: file)
        }
        if (try? await recovery.value) != nil {
          self.asrFile = file
          try? self.asrPlayer.load(file)
        }
        throw error
      }
    }
  }
  func stopRecording() {
    do {
      try recorder.stop()
      progress("Finishing recording")
    } catch { self.error = Self.detail(error) }
  }
  // SynthesisOptions.language is a GladeLanguage. MOSS derives its prompt
  // language from GladeLanguage.englishName, so a GladeLanguage is required
  // at this boundary even though the demo's MOSS field is free text
  // (default "English", which GladeLanguage(identifier:) rejects). Accept
  // codes ("en", "fr"), the English names from GladeLanguage's own table,
  // common aliases, and any other English locale name via reverse Locale
  // lookup; anything unrecognized falls back to English, the demo/library
  // default.
  nonisolated static func gladeLanguage(fromNameOrCode text: String) -> GladeLanguage {
    if let language = GladeLanguage(identifier: text) { return language }
    let codesByEnglishName = [
      "english": "en", "spanish": "es", "french": "fr", "german": "de",
      "italian": "it", "portuguese": "pt", "chinese": "zh", "japanese": "ja",
      "korean": "ko", "russian": "ru", "arabic": "ar", "hindi": "hi",
      "dutch": "nl", "polish": "pl", "turkish": "tr", "vietnamese": "vi",
      "thai": "th", "indonesian": "id", "ukrainian": "uk", "swedish": "sv",
      "norwegian": "no", "danish": "da", "finnish": "fi", "czech": "cs",
      "greek": "el", "hebrew": "he", "persian": "fa", "urdu": "ur",
      "bengali": "bn", "tamil": "ta", "telugu": "te", "swahili": "sw",
      "cantonese": "yue",
    ]
    let name = text.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    if let language = codesByEnglishName[name].flatMap({ GladeLanguage(identifier: $0) }) {
      return language
    }
    let aliases = [
      "mandarin": "zh", "mandarin chinese": "zh", "cantonese chinese": "yue",
      "brazilian portuguese": "pt-BR", "flemish": "nl",
    ]
    if let language = aliases[name].flatMap({ GladeLanguage(identifier: $0) }) {
      return language
    }
    let english = Locale(identifier: "en")
    if let identifier = Locale.availableIdentifiers.first(where: {
      english.localizedString(forIdentifier: $0)?.lowercased() == name
    }), let language = GladeLanguage(identifier: identifier) {
      return language
    }
    return .english
  }
  func synthesisOptions() -> SynthesisOptions {
    var options = SynthesisOptions()
    options.voice = ttsVoice.isEmpty ? nil : ttsVoice
    if [.mingTTS, .mingTiny, .pocket].contains(ttsModel.family) {
      options.language = GladeLanguage(identifier: synthesisLanguage) ?? .english
    } else if [.moss, .mossLocal].contains(ttsModel.family) {
      options.language = Self.gladeLanguage(fromNameOrCode: ttsLanguage)
    }
    options.speed = Float(ttsSpeed)
    options.memory = memory
    if ttsModel.family == .mingTTS {
      switch mingMode {
      case .standard: break
      case .emotion: options.mingTask = .emotion(mingEmotion)
      case .delivery:
        options.mingTask = .attributes(speed: mingSpeed, pitch: mingPitch, volume: mingVolume)
      case .dialect:
        options.mingTask = .dialect(mingDialect)
        options.language = nil
      case .voiceDesign: options.mingTask = .voiceDesign(mingInstruction)
      case .instruction: options.mingTask = .instruction(mingInstruction)
      }
      if mingMode != .standard { options.voice = nil }
    }
    if ttsModel.family == .mingTiny {
      options.seed = 1234
      switch mingMode {
      case .standard: break
      case .emotion:
        options.mingTinyTask = .emotion(MingTinyTask.Emotion(rawValue: mingEmotion.rawValue)!)
      case .delivery:
        options.mingTinyTask = .attributes(
          speed: MingTinyTask.Speed(rawValue: mingSpeed.rawValue)!,
          pitch: MingTinyTask.Level(rawValue: mingPitch.rawValue)!,
          volume: MingTinyTask.Level(rawValue: mingVolume.rawValue)!)
      case .dialect:
        options.mingTinyTask = .dialect(mingDialect == .cantonese ? .cantonese : .sichuanese)
      case .voiceDesign:
        options.mingTinyTask = .voiceDesign(mingInstruction)
        options.voice = nil
      case .instruction:
        options.mingTinyTask = .instruction(mingInstruction)
      }
      if mingMode != .standard { options.language = nil }
    }
    if alignTTS, supportsTTSWordTimings, installed.contains("mfa") {
      options.mfaDirectory = models.directory(
        for: GladeModelCatalog.models.first { $0.id == "mfa" }!)
    }
    return options
  }
  func synthesize() {
    let model = ttsModel
    guard installed.contains(model.id) else {
      download(model)
      return
    }
    ttsText = ttsText.replacingOccurrences(of: "\r\n", with: "\n")
    let texts = [ttsText]
    let configuration = synthesisOptions()
    let followWords = alignTTS && supportsTTSWordTimings
    let streaming = streaming
    run("Preparing synthesis") {
      self.voicePreviewPlayer.stop()
      self.ttsPlayer.stop()
      self.ttsFile = nil
      self.ttsMetrics = nil
      self.ttsWords = []
      self.playbackText = PlaybackText(texts[0])
      self.bufferStatus = nil
      var configuration = configuration
      if followWords {
        let aligner = try GladeModelCatalog.model("mfa")
        if !self.installed.contains(aligner.id) {
          self.progress("Downloading English word timings")
          let owned = self.downloadTasks[aligner.id] == nil
          self.download(aligner)
          if let pending = self.downloadTasks[aligner.id] {
            try await SharedDownload.wait(for: pending, owned: owned)
          }
          try Task.checkCancellation()
          guard self.installed.contains(aligner.id) else {
            throw GladeCatalogError.invalid(
              self.modelErrors[aligner.id] ?? "English word timings could not be downloaded")
          }
        }
        configuration.mfaDirectory = self.models.directory(for: aligner)
      }
      let file = self.outputs.appending(path: "speech-\(UUID().uuidString).wav")
      let writer = try AudioOutput(url: file)
      let buffer = streaming ? TTSPlaybackBuffer(adaptive: .standard) : nil
      if let buffer {
        try self.ttsPlayer.beginStream(buffer: buffer)
        let updates = await buffer.updates()
        self.bufferObserver = Task {
          for await value in updates {
            self.bufferStatus = value
            self.ttsPlayer.updateBufferStatus(value)
          }
        }
      }
      do {
        self.ttsMetrics = try await TTSRuntime.synthesize(
          directory: self.models.directory(for: model), texts: texts, options: configuration,
          streaming: streaming, buffer: buffer,
          progress: { [self] label in await self.progress(label) },
          wordTimings: { [self] update in await self.appendWords(update) }
        ) { [self] audio in
          try await writer.append(audio)
          if streaming { try await self.playPacket(audio) }
        }
        await writer.finish()
        self.ttsFile = file
        if streaming {
          try self.ttsPlayer.completeStream(file)
        } else {
          try self.ttsPlayer.load(file)
        }
        self.bufferObserver?.cancel()
        self.bufferObserver = nil
      } catch {
        await writer.finish()
        self.bufferObserver?.cancel()
        self.bufferObserver = nil
        if await writer.duration > 0 {
          self.ttsFile = file
          try? self.ttsPlayer.load(file)
        }
        throw error
      }
    }
  }
  private func playPacket(_ audio: TTSAudio) throws { try ttsPlayer.enqueue(audio) }
  func appendWords(_ update: TTSWordTimingUpdate) {
    ttsWords.append(update)
    guard update.order == [0], update.sourceText == playbackText.source,
      let offset = update.audioOffsetSeconds
    else { return }
    for word in update.words {
      playbackText.append(
        range: word.sourceRangeUTF16,
        start: offset + word.startSeconds, end: offset + word.endSeconds)
    }
  }
  func runASRBenchmark(model: GladeCatalogModel, file: URL, decoding: ParakeetDecodingMode = .tdt) {
    var options = ASROptions()
    options.decoding = decoding
    let configuration = options
    run("ASR benchmark") {
      let name =
        [.hybrid, .hybridCoreML].contains(model.family)
        ? "\(model.name) · \(decoding.rawValue.uppercased())" : model.name
      var options = configuration
      if model.trimsLongRecordingPauses {
        options.vadDirectory = try await self.models.recordingVADDirectory(
          for: self.models.directory(for: model))
      }
      let result = try await GladeBenchmarks.asr(
        model: name, directory: self.models.directory(for: model), file: file,
        options: options,
        progress: { [self] label in await self.progress(label) })
      self.saveBenchmark(result)
    }
  }
  func fetchBenchmarkAudio(receive: @escaping @MainActor (URL) -> Void) {
    run("Downloading benchmark audio") {
      let destination = self.outputs.appending(path: "moon-\(UUID().uuidString).wav")
      // Benchmark audio lives on GitHub, not the Hub, so there is no Hub
      // checksum to verify against; download it explicitly unverified.
      try await self.files.downloadFile(
        from: URL(
          string:
            "https://raw.githubusercontent.com/coder543/stt-bench-matrix/main/samples/jfk_rice_16k.wav"
        )!, to: destination, verification: .allowUnverified
      ) { [self] update in
        self.fraction = update.fraction
      }
      receive(destination)
    }
  }
  func runTTSBenchmark(
    model: GladeCatalogModel, text: String, batches: [Int]? = nil, policies: [SynthesisMemory],
    modes: [BenchmarkSynthesisMode]
  ) {
    let options = benchmarkSynthesisOptions(for: model)
    run("TTS benchmark") {
      _ = try await GladeBenchmarks.tts(
        model: model.name, directory: self.models.directory(for: model),
        texts: [text], options: options,
        batches: batches, policies: policies, modes: modes,
        progress: { [self] label in await self.progress(label) },
        receive: { [self] result in await self.saveBenchmark(result) })
    }
  }
  func benchmarkSynthesisOptions(for model: GladeCatalogModel) -> SynthesisOptions {
    var options = synthesisOptions()
    options.mfaDirectory = nil
    guard model.id != ttsModelID else { return options }
    let directory = models.directory(for: model)
    let languages = (try? ttsModels.languages(directory)) ?? []
    let language = languages.first(where: { $0.id == "en" }) ?? languages.first
    let choices = language?.voices ?? (try? ttsModels.voices(directory)) ?? []
    let selected = defaultSynthesisVoice(in: choices, family: model.family)
    options.voice = selected.isEmpty ? nil : selected
    options.speed = 1
    options.seed = model.family == .mingTiny ? 1234 : SynthesisOptions().seed
    if [.mingTTS, .mingTiny, .pocket].contains(model.family) {
      options.language = language.flatMap { GladeLanguage(identifier: $0.id) }
    } else {
      options.language = nil
    }
    options.mingTask = .speech
    options.mingSpeaker = nil
    options.mingTinyTask = .speech
    options.mingTinyReferences = []
    return options
  }
  func saveBenchmark(_ measurement: BenchmarkMeasurement) {
    benchmarks.insert(measurement, at: 0)
    persistBenchmarks()
  }
  func removeBenchmarks() {
    benchmarks = []
    persistBenchmarks()
  }
  private func persistBenchmarks() {
    try? JSONEncoder().encode(benchmarks).write(to: historyURL, options: .atomic)
  }
  func exportTranscript() throws -> URL {
    let file = outputs.appending(path: "transcript-\(UUID().uuidString).txt")
    try transcript.write(to: file, atomically: true, encoding: .utf8)
    return file
  }
  func exportJSON() throws -> URL {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    let file = outputs.appending(path: "result-\(UUID().uuidString).json")
    if let asrResult {
      struct Export: Encodable {
        let recognition: ASRResult
        let wordTimingResults: [ASRTimingResult]
        let selectedWordTimings: String
        let alignmentErrors: [String: String]
      }
      try encoder.encode(
        Export(
          recognition: asrResult, wordTimingResults: timingResults,
          selectedWordTimings: selectedTimingID, alignmentErrors: timingErrors)
      ).write(to: file)
    } else {
      try encoder.encode(speakerRegions).write(to: file)
    }
    return file
  }
  func benchmarkJSON() -> String {
    (try? String(data: JSONEncoder().encode(benchmarks), encoding: .utf8)) ?? "[]"
  }
  nonisolated static func detail(_ error: any Error) -> String {
    let ns = error as NSError
    return error.localizedDescription + "\n\(ns.domain) (\(ns.code))\n" + String(reflecting: error)
  }
}
