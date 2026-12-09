import Foundation
import Testing

@testable import Glade

private actor AutomaticLanguageTTS: TTSSynthesizing, TTSLanguageResolving {
  var targets: [String?] = []
  var alignmentLanguages: [String?] = []
  func resolvedLanguage(for request: TTSRequest) -> String { request.language ?? "Chinese" }
  func prepare() {}
  func unload() {}
  func synthesize(_ request: TTSRequest) throws -> TTSAudio {
    targets.append(request.language)
    alignmentLanguages.append(request.alignmentLanguage)
    return try TTSAudio(pcm: [0.1, 0.2, 0.1], sampleRate: 44100)
  }
}

@Test func alignmentLanguageDoesNotOverrideAutomaticModelConditioning() async throws {
  let model = AutomaticLanguageTTS()
  let session = TTSSynthesisSession(model)
  _ = try await session.offline([
    TTSRequest(.text("你好。")), TTSRequest(.text("こんにちは。"), language: "ja"),
  ]) { _ in }
  #expect(await model.targets == [nil, "ja"])
  #expect(await model.alignmentLanguages == ["Chinese", "ja"])
}
