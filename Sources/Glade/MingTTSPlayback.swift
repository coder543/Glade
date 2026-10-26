/// Keep failed-attempt cost in the current production observation, and honor
/// playback demand when draining already-decoded audio as well as before compute.
actor MingTTSPlayback {
  private let buffer: TTSPlaybackBuffer
  private var observing = false
  init(_ buffer: TTSPlaybackBuffer) { self.buffer = buffer }

  func beginBatch() async throws {
    try await beforeDelivery()
    if !observing, await buffer.usesAdaptivePolicy {
      await buffer.productionStarted()
      observing = true
    }
  }
  func generated(seconds: Double) async {
    await buffer.producedBatch(firstSourceAudioSeconds: seconds)
    observing = false
  }
  func beforeDelivery() async throws {
    if !(await buffer.canAdmit) { try await buffer.waitForDemand() }
  }
}
