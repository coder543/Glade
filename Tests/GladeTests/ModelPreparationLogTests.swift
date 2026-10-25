import Darwin
import Foundation
import Testing

@testable import Glade

private func preparationFixture() throws -> (URL, URL) {
  let root = URL.temporaryDirectory.appending(path: UUID().uuidString)
  try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
  let asset = root.appending(path: "stage.aimodel")
  try FileManager.default.createDirectory(at: asset, withIntermediateDirectories: true)
  try Data(repeating: 42, count: 32).write(to: asset.appending(path: "main.hash"))
  try Data(
    #"{"repository":"example/model","revision":"test-revision","transcript":"must not log this"}"#
      .utf8
  )
  .write(to: root.appending(path: "metadata.json"))
  return (root, asset)
}

private func preparationAttempt(_ asset: URL, _ file: URL, unknown: Bool = true)
  -> ModelPreparationLog.Attempt
{
  .init(
    asset: asset, backend: "coreai", operation: "specialize",
    options: ["preferredComputeUnit": "neuralEngine"],
    url: file, logFastUnknownLoads: unknown, automaticHeartbeat: false)
}

@Test func preparationHistoryPersistsIncompleteProgressAndFinalOutcome() async throws {
  let (root, asset) = try preparationFixture()
  defer { try? FileManager.default.removeItem(at: root) }
  let file = root.appending(path: "history.jsonl")
  let attempt = preparationAttempt(asset, file)
  attempt.progress(elapsed: 35)
  await ModelPreparationLog.flush()
  let pending = try ModelPreparationLog.read(from: file)
  #expect(pending.map(\.phase) == ["started", "progress"])
  #expect(pending.last?.elapsedSeconds == 35)
  attempt.finish(
    cacheEvidence: .artifactCreatedOrUpdatedDuringCall, functions: ["shape_768"], elapsed: 70,
    assetHash: String(repeating: "2a", count: 32))
  attempt.progress(elapsed: 80)
  attempt.finish(elapsed: 90)
  await ModelPreparationLog.flush()
  let events = try ModelPreparationLog.read(from: file)
  #expect(events.map(\.phase) == ["started", "progress", "completed"])
  #expect(Set(events.map(\.id)).count == 1)
  #expect(events.last?.elapsedSeconds == 70)
  #expect(events.last?.functions == ["shape_768"])
  #expect(events.last?.assetPath == asset.path)
  #expect(events.last?.assetHash?.count == 64)
  #expect(
    !String(decoding: try Data(contentsOf: file), as: UTF8.self).contains("must not log this"))
}

@Test func preparationHistoryFiltersOnlyFastConfirmedOlderCoreAICacheArtifacts() async throws {
  let (root, asset) = try preparationFixture()
  defer { try? FileManager.default.removeItem(at: root) }
  let file = root.appending(path: "history.jsonl")
  preparationAttempt(asset, file).finish(cacheEvidence: .artifactPredatesCall, elapsed: 0.2)
  await ModelPreparationLog.flush()
  #expect(!FileManager.default.fileExists(atPath: file.path))
  preparationAttempt(asset, file).finish(
    cacheEvidence: .artifactCreatedOrUpdatedDuringCall, elapsed: 0.3)
  preparationAttempt(asset, file).finish(cacheEvidence: .unknown, elapsed: 0.4)
  preparationAttempt(asset, file).finish(cacheEvidence: .artifactPredatesCall, elapsed: 12)
  await ModelPreparationLog.flush()
  let completed = try ModelPreparationLog.read(from: file).filter { $0.phase == "completed" }
  #expect(completed.map(\.elapsedSeconds) == [0.3, 0.4, 12])
}

@Test func preparationHistoryRetainsFastErrorsAndCancellationAndRepairsPartialTail() async throws {
  let (root, asset) = try preparationFixture()
  defer { try? FileManager.default.removeItem(at: root) }
  let file = root.appending(path: "history.jsonl")
  try Data("{partial".utf8).write(to: file)
  preparationAttempt(asset, file).finish(error: NSError(domain: "fixture", code: 17), elapsed: 0.1)
  preparationAttempt(asset, file).finish(
    error: NSError(domain: "framework-cancellation", code: -999), elapsed: 0.2, cancelled: true)
  await ModelPreparationLog.flush()
  let events = try ModelPreparationLog.read(from: file)
  #expect(events.map(\.phase) == ["started", "failed", "started", "cancelled"])
  #expect(events[1].errorDomain == "fixture" && events[1].errorCode == 17)
  #expect(events[3].errorDomain == "framework-cancellation" && events[3].errorCode == -999)
}

@Test func preparationHistoryConcurrentAttemptsProduceCompleteIndependentRecords() async throws {
  let (root, asset) = try preparationFixture()
  defer { try? FileManager.default.removeItem(at: root) }
  let file = root.appending(path: "history.jsonl")
  await withTaskGroup(of: Void.self) { group in
    for index in 0..<24 {
      group.addTask {
        preparationAttempt(asset, file).finish(elapsed: Double(index + 10))
      }
    }
  }
  await ModelPreparationLog.flush()
  let events = try ModelPreparationLog.read(from: file)
  #expect(events.count == 48)
  let groups = Dictionary(grouping: events, by: \.id)
  #expect(groups.count == 24)
  #expect(groups.values.allSatisfy { $0.map(\.phase) == ["started", "completed"] })
}

@Test func preparationHistoryWriteFailureNeverThrowsIntoTheModelOperation() async throws {
  let (root, asset) = try preparationFixture()
  defer { try? FileManager.default.removeItem(at: root) }
  let blockingFile = root.appending(path: "not-a-directory")
  try Data().write(to: blockingFile)
  preparationAttempt(asset, blockingFile.appending(path: "history.jsonl")).finish(elapsed: 20)
  await ModelPreparationLog.flush()
}

@Test func preparationHistoryCacheEvidenceUsesTheCompletedCallWindow() throws {
  let (root, asset) = try preparationFixture()
  defer { try? FileManager.default.removeItem(at: root) }
  let values = try asset.resourceValues(forKeys: [.creationDateKey, .contentModificationDateKey])
  let latest = max(try #require(values.creationDate), try #require(values.contentModificationDate))
  #expect(
    ModelPreparationLog.cacheEvidence(
      artifact: asset, since: latest.addingTimeInterval(1), through: latest.addingTimeInterval(2))
      == .artifactPredatesCall)
  #expect(
    ModelPreparationLog.cacheEvidence(
      artifact: asset, since: latest.addingTimeInterval(-1), through: latest.addingTimeInterval(1))
      == .artifactCreatedOrUpdatedDuringCall)
  #expect(
    ModelPreparationLog.cacheEvidence(
      artifact: asset, since: latest.addingTimeInterval(-2), through: latest.addingTimeInterval(-1))
      == .unknown)
  #expect(
    ModelPreparationLog.cacheEvidence(artifact: nil, since: latest, through: latest) == .unknown)
}

@Test func preparationHistoryBlockedStorageDoesNotBlockModelCompletion() async throws {
  let (root, asset) = try preparationFixture()
  defer { try? FileManager.default.removeItem(at: root) }
  let file = root.appending(path: "history.jsonl")
  try Data().write(to: file)
  let descriptor = open(file.path, O_RDWR)
  #expect(descriptor >= 0)
  guard descriptor >= 0 else { return }
  defer { close(descriptor) }
  #expect(flock(descriptor, LOCK_EX) == 0)
  let returned = DispatchSemaphore(value: 0)
  DispatchQueue.global().async {
    let attempt = preparationAttempt(asset, file)
    attempt.progress(elapsed: 10)
    attempt.finish(elapsed: 20)
    returned.signal()
  }
  let result = await withCheckedContinuation { continuation in
    DispatchQueue.global().async {
      continuation.resume(returning: returned.wait(timeout: .now() + 2))
    }
  }
  flock(descriptor, LOCK_UN)
  await ModelPreparationLog.flush()
  #expect(result == .success)
  #expect(try ModelPreparationLog.read(from: file).last?.phase == "completed")
}
