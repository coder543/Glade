import Foundation
import Glade
import GladeEarlybird
import Testing

struct EarlybirdBundleTests {
  private func fixture(step: Int = 1280) throws -> URL {
    let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    let metadata: [String: Any] = [
      "schemaVersion": 1, "modelFamily": "earlybird",
      "repository": "sahilmahendrakar/Earlybird-29M",
      "revision": String(repeating: "a", count: 40), "weights": "earlybird.safetensors",
      "precision": "original-packed-4bit", "sampleRate": 16000, "stepSamples": step,
      "preferredEncoder": "mlx",
      "defaultGuesses": 0, "minimumDecodeSeconds": 0.24,
      "tokensPerSecondBudget": 6.5, "tokenBudgetMargin": 4, "sampler": "greedy",
      "finalFramePolicy": "zero-pad-incomplete-5ms-frame",
      "frameSamples": 80, "encoderStride": 4, "hiddenSize": 320, "layers": 6, "heads": 8,
      "vocabularySize": 19007, "audioPositions": 4096,
      "slidingWindows": [[16, 4], [16, 4], [16, 0], [16, 0], [16, 4], [16, 4]],
    ]
    try JSONSerialization.data(withJSONObject: metadata).write(
      to: directory.appending(path: "metadata.json"))
    for name in ["earlybird.safetensors", "vocabulary.json", "LICENSE", "NOTICE"] {
      try Data().write(to: directory.appending(path: name))
    }
    return directory
  }

  @Test func reservesProvisionalAudioPositions() throws {
    let directory = try fixture()
    defer { try? FileManager.default.removeItem(at: directory) }
    let bundle = try EarlybirdModelBundle(directory: directory)
    #expect(bundle.maximumAudioSamples == 1_309_760)
    #expect(bundle.stepSamples == 1280)
  }

  @Test func rejectsUnsupportedCadenceBeforeLoadingWeights() throws {
    let directory = try fixture(step: 1600)
    defer { try? FileManager.default.removeItem(at: directory) }
    #expect(throws: (any Error).self) { try EarlybirdModelBundle(directory: directory) }
  }

  @Test func rejectsUnsupportedSchedulingBeforeLoadingWeights() throws {
    let directory = try fixture()
    defer { try? FileManager.default.removeItem(at: directory) }
    let file = directory.appending(path: "metadata.json")
    var metadata = try #require(
      JSONSerialization.jsonObject(with: Data(contentsOf: file)) as? [String: Any])
    metadata["tokensPerSecondBudget"] = 10
    try JSONSerialization.data(withJSONObject: metadata).write(to: file)
    #expect(throws: (any Error).self) { try EarlybirdModelBundle(directory: directory) }
  }

  @Test func requiresPreparationAndValidGuessCount() async throws {
    let directory = try fixture()
    defer { try? FileManager.default.removeItem(at: directory) }
    let bundle = try EarlybirdModelBundle(directory: directory)
    #expect(throws: (any Error).self) {
      try EarlybirdStreamingTranscriber(bundle: bundle, guesses: 3)
    }
    let engine = try EarlybirdStreamingTranscriber(bundle: bundle)
    await #expect(throws: (any Error).self) { try await engine.process(pcm: STTMono16kPCM(samples: [])) }
    await #expect(throws: (any Error).self) { try await engine.finish() }
    try await engine.unload()
    try await engine.unload()
  }

  @Test func cancelledPreparationDoesNotOpenModelWeights() async throws {
    let directory = try fixture()
    defer { try? FileManager.default.removeItem(at: directory) }
    let engine = try EarlybirdStreamingTranscriber(
      bundle: EarlybirdModelBundle(directory: directory))
    let task = Task {
      withUnsafeCurrentTask { $0?.cancel() }
      try await engine.prepare()
    }
    switch await task.result {
    case .success: Issue.record("cancelled preparation succeeded")
    case .failure(let error): #expect(error is CancellationError)
    }
  }

  @Test func malformedPackedHeaderFailsBeforeMLXReadsTensorData() throws {
    let directory = try fixture()
    defer { try? FileManager.default.removeItem(at: directory) }
    let url = directory.appending(path: "earlybird.safetensors")
    try Data(repeating: 255, count: 8).write(to: url)
    #expect(throws: (any Error).self) { _ = try EarlybirdWeights.load(url) }
  }
}
