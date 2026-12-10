import Foundation
import Testing
@testable import Glade

private actor FakeLeaseRuntime: STTTranscribing {
  nonisolated let maximumAudioSeconds: Double = 60
  nonisolated var maximumChunkSeconds: Double { maximumAudioSeconds }
  var prepares = 0
  var unloads = 0
  var gatePrepare = false
  var prepareError: Error?
  private var prepareStarted = false
  private var prepareGate: CheckedContinuation<Void, Never>?

  func prepare() async throws {
    prepares += 1
    prepareStarted = true
    if gatePrepare {
      await withCheckedContinuation { prepareGate = $0 }
    }
    if let prepareError { throw prepareError }
  }
  func unload() async { unloads += 1 }
  func transcribe(pcm: STTMono16kPCM) async throws -> STTTranscript {
    STTTranscript(text: "fake", audioSeconds: Double(pcm.count) / 16_000)
  }
  func setGatePrepare(_ value: Bool) { gatePrepare = value }
  func setPrepareError(_ error: Error?) { prepareError = error }
  func waitUntilPreparing() async {
    while !prepareStarted { try? await Task.sleep(for: .milliseconds(1)) }
  }
  func releasePrepare() {
    prepareGate?.resume()
    prepareGate = nil
  }
}

private final class LeaseRuntimeVendor: @unchecked Sendable {
  private let lock = NSLock()
  private var runtimes: [FakeLeaseRuntime]
  private var vendedCount = 0
  var vended: Int { lock.withLock { vendedCount } }

  init(_ runtimes: [FakeLeaseRuntime]) { self.runtimes = runtimes }
  func next() throws -> any STTTranscribing {
    try lock.withLock {
      guard !runtimes.isEmpty else { throw STTError.invalidBundle("no fake runtime") }
      vendedCount += 1
      return runtimes.removeFirst()
    }
  }
}

private actor WorkGate {
  private var gate: CheckedContinuation<Void, Never>?
  private var opened = false
  func wait() async {
    if opened { return }
    await withCheckedContinuation { gate = $0 }
  }
  func open() {
    opened = true
    gate?.resume()
    gate = nil
  }
}

struct SpeechTranscriberLeaseTests {
  private func lease(vending runtimes: [FakeLeaseRuntime]) -> SpeechTranscriberLease {
    let vendor = LeaseRuntimeVendor(runtimes)
    return SpeechTranscriberLease(makeRuntime: { _ in try vendor.next() })
  }

  @Test func prepareRetainedRegistersOnceUntilUnloaded() async throws {
    let runtime = FakeLeaseRuntime()
    let lease = lease(vending: [runtime])
    let locale = GladeLanguage(identifier: "en-US")!
    try await lease.prepareRetained(language: locale)
    try await lease.prepareRetained(language: locale)
    #expect(await runtime.prepares == 1)
    #expect(await runtime.unloads == 0)
    #expect(await lease.isPrepared(for: locale))
    await lease.requestUnload()
    #expect(await runtime.unloads == 1)
    #expect(await lease.isPrepared(for: locale) == false)
  }

  @Test func withRetainedRuntimeReusesPreparedRuntime() async throws {
    let runtime = FakeLeaseRuntime()
    let spare = FakeLeaseRuntime()
    let lease = lease(vending: [runtime, spare])
    let locale = GladeLanguage(identifier: "en-US")!
    try await lease.prepareRetained(language: locale)
    let first = try await lease.withRetainedRuntime(language: locale) { $0 }
    let second = try await lease.withRetainedRuntime(language: locale) { $0 }
    #expect((first as? FakeLeaseRuntime) === runtime)
    #expect((second as? FakeLeaseRuntime) === runtime)
    #expect(await spare.prepares == 0)
  }

  @Test func candidateFailureDoesNotRegisterAndUnloadsCandidate() async throws {
    let failing = FakeLeaseRuntime()
    let succeeding = FakeLeaseRuntime()
    let lease = lease(vending: [failing, succeeding])
    let locale = GladeLanguage(identifier: "en-US")!
    await #expect(throws: STTError.self) {
      try await lease.withRetainedRuntime(language: locale) { _async in
        throw STTError.invalidBundle("pass failure")
      }
    }
    #expect(await failing.unloads == 1)
    #expect(await lease.isPrepared(for: locale) == false)
    let used = try await lease.withRetainedRuntime(language: locale) { $0 }
    #expect((used as? FakeLeaseRuntime) === succeeding)
    #expect(await lease.isPrepared(for: locale))
  }

  @Test func genuineFailureOnRetainedRuntimeUnloadsIt() async throws {
    let runtime = FakeLeaseRuntime()
    let lease = lease(vending: [runtime])
    let locale = GladeLanguage(identifier: "en-US")!
    try await lease.prepareRetained(language: locale)
    await #expect(throws: STTError.self) {
      try await lease.withRetainedRuntime(language: locale) { _async in
        throw STTError.invalidBundle("pass failure")
      }
    }
    #expect(await runtime.unloads == 1)
    #expect(await lease.isPrepared(for: locale) == false)
  }

  @Test func cancelledPassKeepsRetainedRuntimeUsable() async throws {
    let runtime = FakeLeaseRuntime()
    let lease = lease(vending: [runtime])
    let locale = GladeLanguage(identifier: "en-US")!
    try await lease.prepareRetained(language: locale)
    await #expect(throws: CancellationError.self) {
      try await lease.withRetainedRuntime(language: locale) { _async in
        throw CancellationError()
      }
    }
    #expect(await runtime.unloads == 0)
    #expect(await lease.isPrepared(for: locale))
  }

  @Test func unloadDuringPreparationIsDeferredToPreparationFinish() async throws {
    let runtime = FakeLeaseRuntime()
    await runtime.setGatePrepare(true)
    let lease = lease(vending: [runtime])
    let preparing = Task { try await lease.prepareRetained(language: GladeLanguage(identifier: "en-US")!) }
    await runtime.waitUntilPreparing()
    await lease.requestUnload()
    #expect(await runtime.unloads == 0)
    await runtime.releasePrepare()
    try await preparing.value
    #expect(await runtime.prepares == 1)
    #expect(await runtime.unloads == 1)
  }

  @Test func candidateRegistrationAdoptsPreparationDeferral() async throws {
    // Candidate pass starts first (gated inside its work), preparation
    // starts after and an unload is deferred against its token while
    // both are gated. The candidate registers first and becomes the
    // surviving runtime: the deferral lands on it exactly once when the
    // last user finishes.
    let candidateRuntime = FakeLeaseRuntime()
    let prepRuntime = FakeLeaseRuntime()
    await prepRuntime.setGatePrepare(true)
    let spare = FakeLeaseRuntime()
    let vendor = LeaseRuntimeVendor([candidateRuntime, prepRuntime, spare])
    let lease = SpeechTranscriberLease(makeRuntime: { _ in try vendor.next() })
    let locale = GladeLanguage(identifier: "en-US")!
    let workGate = WorkGate()
    let candidate = Task {
      try await lease.withRetainedRuntime(language: locale) { _async in
        await workGate.wait()
      }
    }
    for _ in 0..<300 where vendor.vended < 1 {
      try await Task.sleep(for: .milliseconds(10))
    }
    #expect(vendor.vended == 1)
    let preparing = Task { try await lease.prepareRetained(language: locale) }
    for _ in 0..<300 where vendor.vended < 2 {
      try await Task.sleep(for: .milliseconds(10))
    }
    #expect(vendor.vended == 2)
    await lease.requestUnload()
    await workGate.open()
    try await candidate.value
    await prepRuntime.releasePrepare()
    try await preparing.value
    #expect(await prepRuntime.unloads == 1)
    #expect(await candidateRuntime.unloads == 1)
    #expect(await spare.prepares == 1)
    #expect(await spare.unloads == 0)
  }

  @Test func deferredUnloadWaitsForBorrow() async throws {
    let runtime = FakeLeaseRuntime()
    let lease = lease(vending: [runtime])
    let locale = GladeLanguage(identifier: "en-US")!
    _ = try await lease.beginRetainedBorrow(language: locale)
    await lease.requestUnload()
    #expect(await runtime.unloads == 0)
    #expect(await lease.isPrepared(for: locale))
    await lease.endRetainedBorrow()
    #expect(await runtime.unloads == 1)
    #expect(await lease.isPrepared(for: locale) == false)
  }

  @Test func borrowSurvivesDeferralConsumedDuringPreparation() async throws {
    // An unload deferred against the in-flight preparation is
    // honored when that preparation registers, removing its
    // runtime; the borrow must loop back and prepare a fresh
    // runtime instead of failing spuriously.
    let first = FakeLeaseRuntime()
    await first.setGatePrepare(true)
    let second = FakeLeaseRuntime()
    let lease = lease(vending: [first, second])
    let locale = GladeLanguage(identifier: "en-US")!
    let borrowing = Task { try await lease.beginRetainedBorrow(language: locale) }
    await first.waitUntilPreparing()
    await lease.requestUnload()
    #expect(await first.unloads == 0)
    await first.releasePrepare()
    let borrowed = try await borrowing.value
    #expect((borrowed as? FakeLeaseRuntime) === second)
    #expect(await first.unloads == 1)
    #expect(await lease.isPrepared(for: locale))
    await lease.endRetainedBorrow()
    #expect(await second.unloads == 0)
    #expect(await lease.isPrepared(for: locale))
  }

  @Test func preparationFailureBeforeLeaseTransfersDeferralToCandidate() async throws {
    // Candidate in flight (gated in its work); preparation installs its
    // token then fails in the prepare hook while an unload is deferred
    // against that token. The deferral transfers to unscoped so the
    // candidate's registration adopts it.
    let candidateRuntime = FakeLeaseRuntime()
    let prepRuntime = FakeLeaseRuntime()
    await prepRuntime.setGatePrepare(true)
    await prepRuntime.setPrepareError(STTError.invalidBundle("prepare failure"))
    let vendor = LeaseRuntimeVendor([candidateRuntime, prepRuntime])
    let lease = SpeechTranscriberLease(makeRuntime: { _ in try vendor.next() })
    let locale = GladeLanguage(identifier: "en-US")!
    let workGate = WorkGate()
    let candidate = Task {
      try await lease.withRetainedRuntime(language: locale) { _async in
        await workGate.wait()
      }
    }
    for _ in 0..<300 where vendor.vended < 1 {
      try await Task.sleep(for: .milliseconds(10))
    }
    #expect(vendor.vended == 1)
    let preparing = Task { try await lease.prepareRetained(language: locale) }
    await prepRuntime.waitUntilPreparing()
    await lease.requestUnload()
    await prepRuntime.releasePrepare()
    await #expect(throws: STTError.self) { try await preparing.value }
    await workGate.open()
    try await candidate.value
    #expect(await candidateRuntime.unloads == 1)
  }
}
