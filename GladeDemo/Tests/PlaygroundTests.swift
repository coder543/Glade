import Foundation
import Glade
import GladeTools
import Testing

@testable import GladeDemoCore

private func languageCatalog(_ identifiers: [String], defaultLanguage: String) throws
  -> ModelLanguageDownloads
{
  let profiles = identifiers.map {
    ModelLanguageDownloads.Language(id: $0, name: $0, files: [$0 + ".bin"])
  }
  return try ModelLanguageDownloads(
    defaultLanguage: defaultLanguage, sharedFiles: ["shared.bin"], languages: profiles,
    fileSizes: Dictionary(
      uniqueKeysWithValues: (["shared.bin"] + identifiers.map { $0 + ".bin" }).map {
        ($0, Int64(0))
      }))
}

@Test func initialDownloadSelectsTheSoleLanguageWithoutPrompting() throws {
  #expect(InitialModelDownload.selection(catalog: nil, userLanguage: "ja-JP") == .bundle)
  let catalog = try languageCatalog(["en-US"], defaultLanguage: "en-US")
  #expect(
    InitialModelDownload.selection(catalog: catalog, userLanguage: "ja-JP") == .language("en-US"))
}

@Test func initialDownloadMatchesLanguageAndRegionalVariants() throws {
  let catalog = try languageCatalog(["en-GB", "en-US", "fr-FR", "zh"], defaultLanguage: "en-US")
  #expect(
    InitialModelDownload.selection(catalog: catalog, userLanguage: "en-GB") == .language("en-GB"))
  #expect(
    InitialModelDownload.selection(catalog: catalog, userLanguage: "en-Latn-GB")
      == .language("en-GB"))
  #expect(
    InitialModelDownload.selection(catalog: catalog, userLanguage: "en_US") == .language("en-US"))
  #expect(
    InitialModelDownload.selection(catalog: catalog, userLanguage: "fr-CA") == .language("fr-FR"))
  #expect(
    InitialModelDownload.selection(catalog: catalog, userLanguage: "zh-Hant-TW") == .language("zh"))
  #expect(
    InitialModelDownload.selection(catalog: catalog, userLanguage: "en-AU") == .language("en-US"))
  #expect(
    InitialModelDownload.selection(catalog: catalog, userLanguage: "ko-KR") == .chooseLanguage)
}

@MainActor @Test func pocketVoiceNamesUseConsistentCapitalization() {
  let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: root) }
  let store = PlaygroundStore(root: root)
  store.ttsModelID = "pocket"
  #expect(store.voiceName("alba") == "Alba")
  #expect(store.voiceName("anna") == "Anna")
  #expect(store.voiceName("estelle") == "Estelle")
  #expect(store.voiceName("rafael") == "Rafael")
}

@MainActor @Test func localLanguageSurvivesModelSelectionReconciliation() {
  let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: root) }
  let store = PlaygroundStore(root: root)
  store.installed = ["moss-local"]
  store.ttsModelID = "moss-local"
  store.changeTTSModel()
  store.ttsLanguage = "French"
  store.reconcileModelSelections()
  store.reconcileModelSelections()
  #expect(store.voices.contains(store.ttsVoice))
  #expect(store.ttsLanguage == "French")
}

@MainActor @Test func referenceModelsKeepTheExplicitUnconditionedSelectionAfterRefresh() {
  let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: root) }
  let store = PlaygroundStore(root: root)
  for id in ["moss", "moss-local", "moss-nano"] {
    store.installed = [id]
    store.ttsModelID = id
    store.changeTTSModel()
    #expect(store.voices == ExampleVoices.all.map(\.id))
    #expect(store.voices.contains(store.ttsVoice))
    store.ttsVoice = ""
    store.ttsLanguage = "French"
    store.reconcileModelSelections()
    store.reconcileModelSelections()
    #expect(store.ttsVoice.isEmpty)
    #expect(store.ttsLanguage == "French")
  }
}

@MainActor @Test func pocketKeepsSampleVoicesAlongsidePresetsAndRequiresASelection() throws {
  let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: root) }
  let store = PlaygroundStore(root: root)
  let directory = store.models.directory(for: try GladeModelCatalog.model("pocket"))
  let voices = ["alba", "anna"] + ExampleVoices.all.map(\.id)
  try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
  var metadata: [String: Any] = [
    "schema_version": 3, "model_family": "pocket", "language": "en", "sample_rate": 24000,
    "latent_dimension": 32, "hidden_size": 1024, "layers": 6, "heads": 16, "head_dimension": 64,
    "kv_heads": 16, "vocabulary_size": 4001, "condition_size": 1024,
    "variant": "english", "flow_type": "lsd",
    "context_capacity": 512, "prefill_positions": 32, "codec_positions": 16,
    "codec_context_capacity": 256, "codec_attention_context": 250, "codec_layers": 2,
    "codec_heads": 8, "codec_head_dimension": 64,
    "samples_per_latent": 1920, "sampler_decode_steps": 1,
    "minimum_frames_before_eos": 6, "maximum_tokens_per_chunk": 50, "temperature": 0.3,
    "eos_threshold": -4, "tokens_per_second_estimate": 3, "generation_seconds_padding": 2,
    "voices": voices,
    "voice_prefix_positions": Dictionary(uniqueKeysWithValues: voices.map { ($0, 100) }),
    "preprocessing": [
      "pad_with_spaces_for_short_inputs": true, "remove_semicolons": true,
      "append_terminal_punctuation": true, "capitalize_first_letter": true,
      "replace_characters": [:],
    ] as [String: Any],
    "codec_state_layout": [], "codec_batches": [1, 2, 4, 8],
    "compute_units": [
      "language": "neural_engine", "codec": "neural_engine", "voice_encoder": "neural_engine",
    ],
    "voice_encoder": [
      "samples_per_call": 15360, "positions_per_call": 128, "latents_per_call": 8,
      "layers": 2, "heads": 8, "head_dimension": 64, "context_capacity": 256,
      "attention_context": 250, "insert_bos": false, "state_layout": [],
    ] as [String: Any],
  ]
  let path = directory.appending(path: "metadata.json")
  try JSONSerialization.data(withJSONObject: metadata).write(to: path)
  for name in ["language.aimodel", "codec.aimodel", "voice_encoder.aimodel"] {
    try FileManager.default.createDirectory(
      at: directory.appending(path: name), withIntermediateDirectories: true)
  }
  for name in ["tokenizer.json", "embeddings.f16", "input-projection.f32", "bos.f32"]
    + voices.flatMap({ [$0 + "-keys.f16", $0 + "-values.f16"] })
  { try Data().write(to: directory.appending(path: name)) }
  store.installed = ["pocket"]
  store.ttsModelID = "pocket"
  store.changeTTSModel()
  #expect(store.languageVoices == voices)
  #expect(store.synthesisLanguages.first?.name == "English")
  #expect(!store.ttsModel.family.supportsUnconditionedVoice)
  store.ttsVoice = "example-kokoro-adam"
  store.reconcileModelSelections()
  #expect(store.ttsVoice == "example-kokoro-adam")
  #expect(store.voiceName(store.ttsVoice) == "Kokoro Adam")
  store.ttsVoice = ""
  store.reconcileModelSelections()
  #expect(store.ttsVoice == "example-kokoro-heart")
  metadata["voices"] = ["../invalid"]
  metadata["voice_prefix_positions"] = ["../invalid": 100]
  try JSONSerialization.data(withJSONObject: metadata).write(to: path)
  #expect(throws: PocketError.self) { try PocketModelBundle(directory: directory) }
}

@MainActor @Test func recorderReadinessReflectsProcessingAndModelAvailability() {
  let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: root) }
  let store = PlaygroundStore(root: root)
  #expect(store.recorderHeading == "Speech model required")
  store.installed = [store.asrModelID]
  #expect(store.recorderHeading == "Ready to record")
  store.asrFile = URL(filePath: "/unused/saved-recording.wav")
  store.busy = true
  store.status = "Preparing transcription"
  #expect(store.recorderHeading == "Recorded audio")
  #expect(store.recorderDetail == "Preparing transcription")
  store.asrFile = nil
  #expect(store.recorderHeading == "Recording unavailable")
  store.busy = false
  #expect(store.recorderHeading == "Ready to record")
}

@MainActor @Test func benchmarkHistorySurvivesReopening() throws {
  let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: root) }
  let store = PlaygroundStore(root: root)
  let measurement = BenchmarkMeasurement(
    model: "Fake", mode: "complete · phased", batchSize: 4, repetitions: 3,
    preparationSeconds: 5, audioSeconds: 60, seconds: 2, actualBatchSize: 2,
    cacheUpperBoundBytes: 1000)
  store.saveBenchmark(measurement)
  let reopened = PlaygroundStore(root: root)
  #expect(reopened.benchmarks.count == 1)
  #expect(reopened.benchmarks[0].id == measurement.id)
  #expect(reopened.benchmarks[0].actualBatchSize == 2)
  reopened.removeBenchmarks()
  #expect(PlaygroundStore(root: root).benchmarks.isEmpty)
}
@MainActor @Test func cancellationJoinsBeforeAnotherOperationStarts() async throws {
  let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: root) }
  let store = PlaygroundStore(root: root)
  var joined = false
  var unexpected = false
  store.run("Fake work") {
    defer { joined = true }
    try await Task.sleep(for: .seconds(10))
  }
  #expect(store.busy)
  await Task.yield()
  store.run("Must not overlap") { unexpected = true }
  #expect(!unexpected)
  store.cancel()
  for _ in 0..<100 where store.busy { try await Task.sleep(for: .milliseconds(5)) }
  #expect(joined)
  #expect(!store.busy)
  #expect(store.error == nil)
}
@Test func rawSpoolReaderPreservesPartialFloatWrites() async throws {
  let url = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: url) }
  FileManager.default.createFile(atPath: url.path, contents: nil)
  let writer = try FileHandle(forWritingTo: url)
  let reader = try RawPCMReader(url: url)
  let samples: [Float] = [0.25, -0.5, 1]
  let bytes = samples.withUnsafeBytes { Data($0) }
  try writer.write(contentsOf: bytes.prefix(3))
  #expect(try await reader.read().isEmpty)
  try writer.write(contentsOf: bytes.dropFirst(3).prefix(3))
  #expect(try await reader.read() == [0.25])
  try writer.write(contentsOf: bytes.dropFirst(6))
  #expect(try await reader.read() == [-0.5, 1])
  try writer.close()
}
@MainActor @Test func openingTheStoreDoesNotDownloadOrLoadModels() async throws {
  let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: root) }
  let store = PlaygroundStore(root: root)
  await store.refresh()
  #expect(store.installed.isEmpty)
  #expect(store.transfers.isEmpty)
  #expect(!store.busy)
  #expect(store.asrModelID == "cohere-2-nano")
}
@Test func renderClockExcludesUnderrunGaps() {
  var clock = StreamPlaybackClock()
  #expect(clock.position(renderedSeconds: 1, submittedThrough: 2) == 1)
  #expect(clock.position(renderedSeconds: 4, submittedThrough: 2) == 2)
  clock.enqueue(renderedSeconds: 4, submittedThrough: 2)
  #expect(clock.position(renderedSeconds: 4.5, submittedThrough: 5) == 2.5)
  clock.enqueue(renderedSeconds: 5, submittedThrough: 5)
  #expect(clock.position(renderedSeconds: 5.5, submittedThrough: 7) == 3.5)
}
@Test func renderClockHandlesPausedOrResetTransport() {
  var clock = StreamPlaybackClock()
  clock.resume(renderedSeconds: 0, position: 3)
  #expect(clock.position(renderedSeconds: 0.5, submittedThrough: 7) == 3.5)
  #expect(clock.position(renderedSeconds: .nan, submittedThrough: 7) == 0)
}

@Test func finishedGenerationLeavesQueuedAudioPlayingUntilItDrains() {
  var drain = StreamPlaybackDrain()
  let first = drain.enqueue()
  let second = drain.enqueue()
  let file = URL(filePath: "/unused/generated.wav")
  #expect(drain.finish(file) == nil)
  #expect(drain.finishedFile == file)
  #expect(drain.played(first) == nil)
  #expect(drain.played(first) == nil)
  #expect(drain.played(second) == file)
  #expect(drain.played(second) == nil)
}

@Test func oldStreamCallbacksCannotCompleteAReplacementStream() {
  var drain = StreamPlaybackDrain()
  let old = drain.enqueue()
  drain.reset()
  let replacement = drain.enqueue()
  let file = URL(filePath: "/unused/replacement.wav")
  #expect(drain.finish(file) == nil)
  #expect(drain.played(old) == nil)
  #expect(drain.played(replacement) == file)
}

@Test func generationFinishingAfterAudioAlreadyDrainedMakesTheFileReady() {
  var drain = StreamPlaybackDrain()
  let queued = drain.enqueue()
  let file = URL(filePath: "/unused/generated.wav")
  #expect(drain.played(queued) == nil)
  #expect(drain.finish(file) == file)
}

private actor DemoASRFake {
  var recognitions: [(model: String, file: URL, decoding: ParakeetDecodingMode, vad: URL?)] = []
  var alignments: [String] = []
  var failMFA = false
  var services: DemoASRServices {
    DemoASRServices(
      transcribe: { directory, file, options, _, _, receive in
        await self.record(directory, file, options)
        let native: [STTWordTiming]? =
          directory.lastPathComponent == "cohere"
          ? nil : [.init(text: "Hello", startSeconds: 0.1, endSeconds: 0.4)]
        let segment = STTTranscriptSegment(
          text: "Hello", startSample: 16000, sampleCount: 16000, wordTimings: native)
        try await receive(segment)
        return ASRResult(
          segments: [segment], audioSeconds: 2, preparationSeconds: 0, inferenceSeconds: 0.1)
      },
      align: { directory, _, _, _, _ in
        try await self.align(directory.lastPathComponent)
      })
  }
  private func record(_ directory: URL, _ file: URL, _ options: ASROptions) {
    recognitions.append((directory.lastPathComponent, file, options.decoding, options.vadDirectory))
  }
  private func align(_ id: String) throws -> [STTWordTiming] {
    alignments.append(id)
    if failMFA && id == "mfa" { throw GladeCatalogError.invalid("Fake alignment failure") }
    return [.init(text: "Hello", startSeconds: id == "mfa" ? 1.2 : 1.3, endSeconds: 1.6)]
  }
  func failFirstAligner() { failMFA = true }
}
@MainActor private func waitForOperation(_ store: PlaygroundStore) async throws {
  for _ in 0..<200 where store.busy { try await Task.sleep(for: .milliseconds(5)) }
  #expect(!store.busy)
}

@MainActor @Test func repeatedTranscriptionReusesAudioAndRetainsIndependentTimingResults()
  async throws
{
  let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: root) }
  let fake = DemoASRFake()
  let store = PlaygroundStore(root: root, asrServices: await fake.services)
  let audio = store.outputs.appending(path: "recorded.wav")
  let bytes = Data("unchanged capture".utf8)
  try bytes.write(to: audio)
  store.asrFile = audio
  store.installed = ["cohere", "parakeet-110-fast", "mfa", "qwen-aligner"]
  // This test exercises the cohere model specifically; the store default
  // is now cohere-2-nano.
  store.asrModelID = "cohere"
  store.transcribe()
  try await waitForOperation(store)
  #expect(store.timingResults.map(\.id) == ["mfa", "qwen-aligner"])
  #expect(store.transcript == "Hello")
  store.selectedTimingID = "qwen-aligner"
  #expect(store.selectedTimingResult?.words.first?.startSeconds == 1.3)
  #expect(await fake.alignments.count == 2)
  store.asrModelID = "parakeet-110-fast"
  store.decoding = .ctc
  store.transcribe()
  try await waitForOperation(store)
  #expect(store.asrFile == audio)
  #expect(try Data(contentsOf: audio) == bytes)
  #expect(store.timingResults.map(\.id) == ["native", "mfa", "qwen-aligner"])
  #expect(store.timingResults.first?.words.first?.startSeconds == 1.1)
  let calls = await fake.recognitions
  #expect(calls.map(\.file) == [audio, audio])
  #expect(calls.map(\.model) == ["cohere", "parakeet-110-fast"])
  #expect(calls.last?.decoding == .ctc)
  #expect(store.error == nil)
}

@MainActor @Test func oneAlignmentFailureDoesNotDiscardTranscriptOrOtherTimings() async throws {
  let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: root) }
  let fake = DemoASRFake()
  await fake.failFirstAligner()
  let store = PlaygroundStore(root: root, asrServices: await fake.services)
  store.installed = ["cohere", "mfa", "qwen-aligner"]
  store.asrModelID = "cohere"
  store.asrFile = root.appending(path: "fake.wav")
  store.transcribe()
  try await waitForOperation(store)
  #expect(store.transcript == "Hello")
  #expect(store.timingResults.map(\.id) == ["qwen-aligner"])
  #expect(store.timingErrors.count == 1)
  #expect(store.error == nil)
}

@MainActor @Test
func selectorsOnlyIncludeInstalledModelsAndNativeChunkingRejectsStaleSileroSelection() async throws
{
  let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: root) }
  let fake = DemoASRFake()
  let store = PlaygroundStore(root: root, asrServices: await fake.services)
  #expect(store.availableASR.isEmpty && store.availableTTS.isEmpty)
  store.installed = ["parakeet-ultra", "pocket", "silero"]
  let directory = store.models.directory(for: try GladeModelCatalog.model("parakeet-ultra"))
  try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
  try Data(#"{"vad":{}}"#.utf8).write(to: directory.appending(path: "metadata.json"))
  try Data(#"{"chunk_policy":"learned"}"#.utf8).write(to: directory.appending(path: "runtime.json"))
  store.reconcileModelSelections()
  #expect(store.asrModelID == "parakeet-ultra")
  #expect(store.ttsModelID == "pocket")
  #expect(store.availableASR.map(\.id) == ["parakeet-ultra"])
  #expect(store.availableTTS.map(\.id) == ["pocket"])
  #expect(store.usesNativeChunking && !store.canUseSileroPlanning)
  store.useVAD = true
  store.asrFile = root.appending(path: "fake.wav")
  store.transcribe()
  try await waitForOperation(store)
  #expect(await fake.recognitions.first?.vad == nil)
}

@Test func mossLanguageMappingAcceptsCodesNamesAndAliases() {
  #expect(PlaygroundStore.gladeLanguage(fromNameOrCode: "fr") == GladeLanguage(identifier: "fr"))
  #expect(PlaygroundStore.gladeLanguage(fromNameOrCode: "French") == GladeLanguage(identifier: "fr"))
  #expect(PlaygroundStore.gladeLanguage(fromNameOrCode: "Mandarin") == GladeLanguage(identifier: "zh"))
  #expect(
    PlaygroundStore.gladeLanguage(fromNameOrCode: "Brazilian Portuguese")
      == GladeLanguage(identifier: "pt-BR"))
  #expect(PlaygroundStore.gladeLanguage(fromNameOrCode: "Serbian") == GladeLanguage(identifier: "sr"))
  #expect(PlaygroundStore.gladeLanguage(fromNameOrCode: "Klingon") == .english)
  #expect(PlaygroundStore.gladeLanguage(fromNameOrCode: "English") == .english)
}

@MainActor @Test(arguments: ["cohere-2", "cohere-2-nano"])
func cohere2SkipsSileroEvenWhenPreviouslySelected(modelID: String) async throws {
  let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: root) }
  let fake = DemoASRFake()
  let store = PlaygroundStore(root: root, asrServices: await fake.services)
  store.installed = [modelID, "silero"]
  store.reconcileModelSelections()
  #expect(store.asrModelID == modelID)
  #expect(!store.canUseSileroPlanning)
  store.useVAD = true
  store.asrFile = root.appending(path: "fake.wav")
  store.transcribe()
  try await waitForOperation(store)
  #expect(await fake.recognitions.count == 1)
  #expect(await fake.recognitions.first?.vad == nil)
}
