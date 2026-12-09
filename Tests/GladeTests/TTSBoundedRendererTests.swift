import Foundation
import Testing

@testable import Glade

private actor CapacityRenderer {
  var delivered: [String] = []
  func attempt(_ request: TTSRequest) throws -> TTSAudio {
    guard case .text(let text) = request.input else {
      throw TTSError.invalidRequest("Expected text")
    }
    if text.split(whereSeparator: \.isWhitespace).count > 3 { throw KokoroError.audioTooLong }
    delivered.append(text)
    return try TTSAudio(pcm: Array(repeating: 1, count: text.count), sampleRate: 24000)
  }
}
@Test func acousticRecoveryPreservesTextAndSourceOrder() async throws {
  let renderer = CapacityRenderer()
  let text = "One two three four five six seven eight nine ten."
  let audio = try await TTSBoundedRenderer.render(TTSRequest(.text(text))) {
    try await renderer.attempt($0)
  }
  #expect(await renderer.delivered.joined() == text)
  #expect(audio.pcm.count == text.count)
}
@Test func acousticRecoveryDoesNotHideBackendFailures() async throws {
  await #expect(throws: KokoroError.self) {
    try await TTSBoundedRenderer.render(TTSRequest(.text("A normal sentence."))) { _ in
      throw KokoroError.nonfiniteOutput
    }
  }
}
@Test func acousticRecoveryHonorsCancellationBeforeRetrying() async throws {
  let task = Task {
    try await TTSBoundedRenderer.render(TTSRequest(.text("One two three four."))) { _ in
      try await Task.sleep(for: .seconds(10))
      throw KokoroError.audioTooLong
    }
  }
  task.cancel()
  await #expect(throws: CancellationError.self) { try await task.value }
}
