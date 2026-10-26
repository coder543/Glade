import Foundation
import Glade
import GladeTools
import Testing

@testable import GladeDemoCore

private actor DownloadGate {
  private var open = false
  private var waiters: [CheckedContinuation<Void, Never>] = []
  func wait() async {
    if open { return }
    await withCheckedContinuation { waiters.append($0) }
  }
  func finish() {
    open = true
    for waiter in waiters { waiter.resume() }
    waiters.removeAll()
  }
}

@Test func cancellingABorrowedDownloadWaitDoesNotCancelTheTransfer() async throws {
  for owned in [false, true] {
    let gate = DownloadGate()
    let transfer = Task { await gate.wait() }
    let waiter = Task { try await SharedDownload.wait(for: transfer, owned: owned) }
    try await Task.sleep(for: .milliseconds(10))
    waiter.cancel()
    do {
      try await waiter.value
      Issue.record("Cancelled download wait completed")
    } catch is CancellationError {} catch { Issue.record("Unexpected error: \(error)") }
    #expect(transfer.isCancelled == owned)
    await gate.finish()
    await transfer.value
  }
  let completed = Task {}
  try await SharedDownload.wait(for: completed, owned: true)
  #expect(!completed.isCancelled)
}

@MainActor @Test func voicePreviewsAndEditedInputDoNotUseGeneratedWordTimings() {
  let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: root) }
  let store = PlaygroundStore(root: root)
  store.ttsText = "Hello world."
  store.playbackText = PlaybackText(store.ttsText)
  store.playbackText.append(range: 0..<5, start: 0, end: 1)
  #expect(store.hasPlaybackText)
  store.voicePreviewPlayer.isPlaying = true
  #expect(!store.hasPlaybackText)
  store.voicePreviewPlayer.isPlaying = false
  #expect(store.hasPlaybackText)
  store.ttsText = "Edited input."
  #expect(!store.hasPlaybackText)
}

@Test func playbackWordsHandleUnicodeLateTimingsPausesAndBackwardSeeking() throws {
  let source = "A café 🙂 breeze.\n\nAnother line."
  var text = PlaybackText(source)
  let tokens = text.tokens
  #expect(tokens.map(\.text) == ["A", "café", "🙂", "breeze.", "Another", "line."])
  #expect(tokens[4].lineBreaks == 2)
  #expect(text.activeToken(at: 2.2) == nil)
  // Alignment may arrive after playback starts, and updates may arrive in
  // separate scopes. Index by audio time, not callback order.
  text.append(range: tokens[2].range, start: 2, end: 2.5)
  text.append(range: tokens[0].range, start: 0, end: 0.5)
  text.append(range: tokens[1].range, start: 1, end: 1.5)
  text.append(range: tokens[2].range, start: 2, end: 2.5)
  #expect(text.timings.count == 3)
  #expect(text.activeToken(at: 2.2) == tokens[2].id)
  #expect(text.activeToken(at: 1.2) == tokens[1].id)
  #expect(text.activeToken(at: 0.2) == tokens[0].id)
  #expect(text.activeToken(at: 0.8) == nil)
  #expect(text.activeToken(at: 9) == nil)
  #expect(text.activeToken(at: .nan) == nil)
  text.append(
    range: tokens[2].range.lowerBound..<(tokens[2].range.upperBound - 1), start: 3, end: 4)
  text.append(range: 0..<999, start: 3, end: 4)
  text.append(range: tokens[3].range, start: -.infinity, end: 4)
  text.append(range: tokens[3].range, start: 4, end: 3)
  #expect(text.timings.count == 3)
}

@MainActor @Test func allCloningModelsDefaultToHeartAndNativeModelsRetainTheirVoices() throws {
  let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: root) }
  let choices = DemoTTSModelServices(
    voices: { _ in ["native-example", "example-reader-a", "example-kokoro-heart"] },
    languages: { _ in [] })
  let store = PlaygroundStore(root: root, ttsModels: choices)
  for id in [
    "pocket", "pocket-2m", "ming-tts-0.5b", "ming-tts-tiny", "moss", "moss-local", "moss-nano",
  ] {
    let model = try GladeModelCatalog.model(id)
    #expect(model.family.acceptsReferenceAudio)
    store.ttsModelID = id
    store.changeTTSModel()
    #expect(store.ttsVoice == "example-kokoro-heart")
  }
  store.ttsModelID = "kokoro"
  store.changeTTSModel()
  #expect(store.ttsVoice == "native-example")
  #expect(store.alignTTS)
  store.ttsModelID = "moss"
  store.ttsLanguage = "French"
  #expect(!store.supportsTTSWordTimings)
  #expect(store.synthesisOptions().mfaDirectory == nil)
  store.ttsLanguage = "English"
  #expect(store.supportsTTSWordTimings)
  // Performance benchmarks continue measuring synthesis without optional alignment.
  store.installed.insert("mfa")
  #expect(store.synthesisOptions().mfaDirectory != nil)
  #expect(
    store.benchmarkSynthesisOptions(for: try GladeModelCatalog.model("moss")).mfaDirectory == nil)
}
