import Foundation
import Testing

@testable import Glade

@Test func requireIdleSetsFlagAndThrowsWhileBusy() throws {
  var busy = false
  #expect(throws: Never.self) { try requireIdle(&busy, STTError.busy) }
  #expect(busy == true)
  #expect(throws: STTError.self) { try requireIdle(&busy, STTError.busy) }
  busy = false
  #expect(throws: Never.self) { try requireIdle(&busy, TTSError.busy) }
  #expect(busy == true)
}
