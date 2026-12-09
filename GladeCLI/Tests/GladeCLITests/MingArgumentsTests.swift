import Foundation
import Glade
import GladeTools
import Testing

@testable import GladeCLI

private func arguments(_ values: [String]) throws -> CommandArguments {
  try CommandArguments(values, values: GladeCLI.valueOptions, flags: GladeCLI.flagOptions)
}

@Test func mingTinyCLIResolvesNativeVoicesAndOriginalDefaultSeeds() async throws {
  let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: root) }
  let store = GladeModelStore(root: root)
  let voice = try await GladeCLI.synthesisOptions(
    arguments(["--voice", "US_James"]), store: store, family: .mingTiny)
  #expect(voice.mingTinyTask == .voice("US_James"))
  #expect(voice.voice == nil)
  #expect(voice.seed == 1234)
  let speaker = try await GladeCLI.synthesisOptions(
    arguments(["--voice", "example-reader-b", "--dialect", "sichuanese"]), store: store,
    family: .mingTiny)
  #expect(speaker.mingTinyTask == .dialect(.sichuanese))
  #expect(speaker.voice == "example-reader-b")
  let explicit = try await GladeCLI.synthesisOptions(
    arguments(["--seed", "42", "--ming-task", "paralinguistic"]), store: store, family: .mingTiny)
  #expect(explicit.seed == 42)
  #expect(explicit.mingTinyTask == .paralinguistic)
}

@Test func mingTinyCLIPodcastPreservesOrderedRelativeReferences() async throws {
  let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: root) }
  for name in ["first.wav", "second.wav", "third.wav"] {
    try Data().write(to: root.appending(path: name))
  }
  let references = root.appending(path: "references.json")
  try Data(
    #"[{"audio":"first.wav","transcript":"First."},{"audio":"second.wav","transcript":"Second."},{"audio":"third.wav","transcript":"Third."}]"#
      .utf8
  ).write(to: references)
  let options = try await GladeCLI.synthesisOptions(
    arguments(["--ming-task", "podcast", "--voice-references", references.path]),
    store: GladeModelStore(root: root.appending(path: "models")), family: .mingTiny)
  #expect(options.seed == 1235)
  #expect(options.mingTinyTask == .podcast)
  #expect(options.mingTinyReferences.map(\.transcript) == ["First.", "Second.", "Third."])
  #expect(
    options.mingTinyReferences.map { $0.audio.audioURL.lastPathComponent } == [
      "first.wav", "second.wav", "third.wav",
    ])
}

@Test func mingTinyCLIRejectsCompetingTasksAndOtherModelUse() async throws {
  let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: root) }
  let store = GladeModelStore(root: root)
  await #expect(throws: GladeCatalogError.self) {
    try await GladeCLI.synthesisOptions(
      arguments(["--ming-task", "podcast", "--emotion", "sad"]), store: store, family: .mingTiny)
  }
  await #expect(throws: GladeCatalogError.self) {
    try await GladeCLI.synthesisOptions(
      arguments(["--ming-task", "speech"]), store: store, family: .pocket)
  }
  await #expect(throws: GladeCatalogError.self) {
    try await GladeCLI.synthesisOptions(
      arguments(["--voice", "US_James", "--emotion", "sad"]), store: store, family: .mingTiny)
  }
}

@Test func mingTinyCLIPreservesPodcastParagraphBoundariesWithinOneRequest() throws {
  let text = "speaker_1: Hello.\n\nspeaker_2: Welcome."
  #expect(try GladeCLI.texts(arguments(["--text", text])) == [text])
}

@Test func cliTextInputIsOneRequestAndOnlyExplicitJobListsCreateMultipleSubmissions() throws {
  let text = "A first paragraph.\n\nThe second paragraph continues its context.\nOne last line."
  let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: root) }
  let file = root.appending(path: "input.txt")
  try Data(text.utf8).write(to: file)
  #expect(try GladeCLI.texts(arguments(["--text", text])) == [text])
  #expect(try GladeCLI.texts(arguments(["--text-file", file.path])) == [text])
  let jobs = [text, "An intentionally independent request."]
  let list = root.appending(path: "jobs.json")
  try JSONEncoder().encode(jobs).write(to: list)
  #expect(try GladeCLI.texts(arguments(["--texts-json", list.path])) == jobs)
}

@Test func mingCLIDeliveryAttributesFormOneTask() throws {
  #expect(
    try GladeCLI.mingTask(
      arguments(["--delivery-speed", "slow", "--pitch", "high", "--volume", "medium"]))
      == .attributes(speed: .slow, pitch: .high, volume: .medium))
}

@Test func mingCLIRejectsConflictingAndUnknownControls() throws {
  for values in [
    ["--emotion", "happy", "--dialect", "cantonese"],
    ["--instruction", "Whisper", "--voice-description", "Low voice"],
    ["--delivery-speed", "slow", "--emotion", "sad"],
    ["--emotion", "unknown"],
    ["--dialect", "unknown"],
    ["--pitch", "unknown"],
    ["--volume", "unknown"],
    ["--delivery-speed", "unknown"],
  ] {
    #expect(throws: GladeCatalogError.self) { try GladeCLI.mingTask(arguments(values)) }
  }
}

@Test func mingCLIExposesEachExpressiveTaskWithoutRewritingInstructions() throws {
  #expect(try GladeCLI.mingTask(arguments([])) == .speech)
  #expect(try GladeCLI.mingTask(arguments(["--emotion", "surprised"])) == .emotion(.surprised))
  #expect(try GladeCLI.mingTask(arguments(["--dialect", "sichuanese"])) == .dialect(.sichuanese))
  #expect(
    try GladeCLI.mingTask(arguments(["--voice-description", "A low, calm voice"]))
      == .voiceDesign("A low, calm voice"))
  #expect(
    try GladeCLI.mingTask(arguments(["--instruction", "Speak softly."]))
      == .instruction("Speak softly."))
}

@Test func normalTTSCliDoesNotRequireOrExposeLaneCounts() async throws {
  let options = try await GladeCLI.synthesisOptions(
    arguments([]), store: GladeModelStore(root: FileManager.default.temporaryDirectory),
    family: .mingTTS)
  #expect(options.benchmarkBatchSize == nil)
  #expect(!GladeCLI.valueOptions.contains("--batch-size"))
}
