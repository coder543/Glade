import Foundation
import Testing

@testable import Glade

@Test func pocketVoicePromptReplacesTrailingSilenceWithOnePause() throws {
  let samples = [Float](repeating: 0.5, count: 960) + [Float](repeating: 0, count: 2400)
  let result = try PocketVoicePrompt.endingOnPause(samples)
  #expect(result.count == 960 + 1920)
  #expect(result[479] == 0.5)
  #expect(result[480] == 0.5)
  #expect(result[959] == 0)
  #expect(result.suffix(1920).allSatisfy { $0 == 0 })
}

@Test func pocketVoicePromptRetainsQuietSpeechWithinRelativeFloor() throws {
  let loud = [Float](repeating: 1, count: 480)
  let quiet = [Float](repeating: 0.02, count: 480)
  let silence = [Float](repeating: 0, count: 480)
  #expect(
    try PocketVoicePrompt.endingOnPause(loud + silence + quiet + silence).count == 1440 + 1920)
  #expect(throws: (any Error).self) { try PocketVoicePrompt.endingOnPause([.nan]) }
  #expect(throws: (any Error).self) { try PocketVoicePrompt.endingOnPause([]) }
}
