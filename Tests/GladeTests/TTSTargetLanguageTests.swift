import Foundation
import Testing

@testable import Glade

private actor AutomaticLanguageTTS: TTSSynthesizing, TTSLanguageResolving {
  var targets: [GladeLanguage?] = []
  var alignmentLanguages: [GladeLanguage?] = []
  func resolvedLanguage(for request: TTSRequest) -> GladeLanguage { request.language ?? GladeLanguage(identifier: "zh")! }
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
    TTSRequest(.text("你好。")), TTSRequest(.text("こんにちは。"), language: GladeLanguage(identifier: "ja")!),
  ]) { _ in }
  #expect(await model.targets == [nil, GladeLanguage(identifier: "ja")!])
  #expect(await model.alignmentLanguages == [GladeLanguage(identifier: "zh")!, GladeLanguage(identifier: "ja")!])
}
