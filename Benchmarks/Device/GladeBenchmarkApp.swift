import AVFoundation
import CoreAI
import CoreML
import CryptoKit
import Darwin
import Foundation
import Observation
import SwiftUI
import Synchronization
import os

// Access our library's experimental stage boundary in this benchmark only.
// Apple runtime calls use public APIs exclusively.
@testable import Glade

@MainActor @Observable private final class BenchmarkDisplay {
  var text = "Waiting for --run-benchmark."
  func update(_ value: String) { text = value }
}

/// Explicit hardware benchmark, separate from Lexeme and routine XCTest runs.
@main struct GladeBenchmarkApp: App {
  @Environment(\.scenePhase) private var scenePhase
  @State private var display = BenchmarkDisplay()
  @State private var hasStarted = false

  var body: some Scene {
    WindowGroup {
      ScrollView {
        if let modelTitle = DeviceBenchmark.modelTitle {
          Text("Model: \(modelTitle)").font(.headline)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        Text(display.text).font(.system(.body, design: .monospaced))
          #if os(iOS)
            .textSelection(.enabled)
          #endif
          .padding()
      }
      .onChange(of: scenePhase, initial: true) { _, phase in
        DeviceBenchmark.recordLifecycle(phase)
      }
      .task {
        if !hasStarted, let source = DeviceBenchmark.option("--install-mfa") {
          hasStarted = true
          var exitCode: Int32 = 0
          do {
            display.text = try await Task.detached {
              try DeviceBenchmark.installMFA(source: source)
            }.value
            print(display.text)
          } catch {
            display.text = error.localizedDescription
            print("MFA installation failed: \(error)")
            exitCode = 1
          }
          if ProcessInfo.processInfo.arguments.contains("--exit-after-run") {
            try? await Task.sleep(for: .seconds(1))
            exit(exitCode)
          }
          return
        }
        #if os(watchOS)
          if !hasStarted, let policies = DeviceBenchmark.option("--install-watch-policies") {
            hasStarted = true
            var exitCode: Int32 = 0
            do {
              let report = try await Task.detached {
                let result = try WatchModelSeeder.installPolicies(
                  source: policies, ultra: DeviceBenchmark.option("--install-watch-ultra"))
                return try JSONSerialization.data(
                  withJSONObject: result, options: [.prettyPrinted, .sortedKeys])
              }.value
              try report.write(
                to: URL.documentsDirectory.appendingPathComponent("watch-policy-install.json"),
                options: .atomic)
              display.text = "Watch model policies updated; other models preserved."
              print(display.text)
            } catch {
              display.text = error.localizedDescription
              print("Watch policy update failed: \(error)")
              exitCode = 1
            }
            if ProcessInfo.processInfo.arguments.contains("--exit-after-run") {
              try? await Task.sleep(for: .seconds(1))
              exit(exitCode)
            }
            return
          }
          if !hasStarted, ProcessInfo.processInfo.arguments.contains("--seed-watch-models") {
            hasStarted = true
            do {
              let display = display
              try await Task.detached {
                try await WatchModelSeeder.seed { await display.update($0) }
              }.value
              display.text = "Watch models installed."
              print("Watch models installed in shared storage.")
            } catch {
              display.text = error.localizedDescription
              print("Watch model installation failed: \(error)")
            }
            return
          }
        #endif
        guard !hasStarted, ProcessInfo.processInfo.arguments.contains("--run-benchmark") else {
          return
        }
        hasStarted = true
        display.text =
          "Preparing benchmark model: \(DeviceBenchmark.modelTitle ?? "unknown")…"
        let screenSleep = ScreenSleepService()
        screenSleep.setScreenSleepDisabled(true)
        defer { screenSleep.setScreenSleepDisabled(false) }
        let display = display
        var exitCode: Int32 = 0
        do {
          let result = try await Task.detached {
            try await DeviceBenchmark.run { await display.update($0) }
          }.value
          display.text = result
        } catch {
          display.text = error.localizedDescription
          let diagnostics = CoreAIModelAsset.diagnosticDescription(error)
          let output = DeviceBenchmark.option("--output") ?? "benchmark-result.json"
          if DeviceBenchmark.option("--benchmark-plan") == nil
            && DeviceBenchmark.option("--benchmark-queue") == nil
          {
            try? DeviceBenchmark.write(
              ["error": display.text, "diagnostics": diagnostics],
              to: URL.documentsDirectory.appendingPathComponent(output + ".error.json"))
          }
          print("STT benchmark failed: \(display.text)")
          print(diagnostics)
          exitCode = 1
        }
        await GladeDiagnostics.flushLogs()
        screenSleep.setScreenSleepDisabled(false)
        if ProcessInfo.processInfo.arguments.contains("--exit-after-run") {
          try? await Task.sleep(for: .seconds(2))
          exit(exitCode)
        }
      }
    }
  }
}

/// Retains the prepared runtime between benchmark repetitions, while the public
/// recording API owns normal chunking, capacity retries, file reads and VAD.
private actor BenchmarkRuntime: STTTranscribing {
  struct Segment: Sendable {
    let transcript: STTTranscript
    let start: Int64
    let end: Int64
    var json: [String: Any] {
      [
        "text": transcript.text, "draft": transcript.draft, "token_ids": transcript.tokenIDs,
        "start_sample": start, "end_sample": end,
      ]
    }
  }
  let base: any STTTranscribing
  var predictions: [STTTranscript] = []
  var segments: [STTTranscriptSegment] = []
  nonisolated let maximumAudioSeconds: Double
  nonisolated let maximumChunkSeconds: Double
  init(_ base: any STTTranscribing) {
    self.base = base
    maximumAudioSeconds = base.maximumAudioSeconds
    maximumChunkSeconds = base.maximumChunkSeconds
  }
  func prepare() async throws { try await base.prepare() }
  func unload() {}  // Deliberate benchmark-only retention; release() really unloads.
  func release() async { try? await base.unload() }
  func reset() {
    predictions.removeAll()
    segments.removeAll()
  }
  func append(_ segment: STTTranscriptSegment) { segments.append(segment) }
  func appendPredictions(_ values: [STTTranscript]) { predictions.append(contentsOf: values) }
  func transcribe(pcm: STTMono16kPCM) async throws -> STTTranscript {
    let result = try await base.transcribe(pcm: pcm)
    predictions.append(result)
    return result
  }
  func result(expectedSamples: Int64) throws -> [Segment] {
    guard predictions.count == segments.count else {
      throw STTError.invalidBundle("segment/output count mismatch")
    }
    var consumed: Int64 = 0
    var rows: [Segment] = []
    for (segment, prediction) in zip(segments, predictions) {
      guard segment.startSample == consumed, prediction.text == segment.text else {
        throw STTError.invalidBundle("noncontiguous or mismatched segment")
      }
      consumed += Int64(segment.sampleCount)
      rows.append(Segment(transcript: prediction, start: segment.startSample, end: consumed))
    }
    guard consumed == expectedSamples else {
      throw STTError.invalidBundle("audio samples were omitted")
    }
    return rows
  }
}

/// Preserve the model's batching capability while retaining the same ordered
/// recording collector. Erasing it would serialize TurboCTC in this harness.
private actor BatchBenchmarkRuntime: STTBatchTranscribing {
  let base: any STTBatchTranscribing
  let recorder: BenchmarkRuntime
  nonisolated let maximumAudioSeconds: Double
  nonisolated let maximumChunkSeconds: Double
  nonisolated let recordingBatchSize: Int
  nonisolated let recordingFixedChunks: Bool
  init(base: any STTBatchTranscribing, recorder: BenchmarkRuntime) {
    self.base = base
    self.recorder = recorder
    maximumAudioSeconds = base.maximumAudioSeconds
    maximumChunkSeconds = base.maximumChunkSeconds
    recordingBatchSize = base.recordingBatchSize
    recordingFixedChunks = base.recordingFixedChunks
  }
  func makeRecordingChunker(maximumSeconds: Double) async throws -> (any STTModelChunking)? {
    try await base.makeRecordingChunker(maximumSeconds: maximumSeconds)
  }
  func prepare() async throws { try await recorder.prepare() }
  func unload() {}  // The recorder releases the underlying model after all runs.
  func transcribe(pcm: STTMono16kPCM) async throws -> STTTranscript {
    try await recorder.transcribe(pcm: pcm)
  }
  func transcribeBatch(pcm: [STTMono16kPCM]) async throws -> [STTTranscript] {
    let results = try await base.transcribeBatch(pcm: pcm)
    await recorder.appendPredictions(results)
    return results
  }
}

enum DeviceBenchmark {
  @TaskLocal static var invocationArguments: [String]?
  static var arguments: [String] { invocationArguments ?? ProcessInfo.processInfo.arguments }

  private struct Plan: Decodable {
    struct Job: Decodable {
      let model: String
      let audio: String
      let output: String
      let runs: Int
      let verify: Bool?
      let encoderConcurrency: Int?
    }
    let jobs: [Job]
  }

  /// Keep a single foreground/idle-prevention lifetime across related TDT
  /// recording checks. Exiting after each long preparation can immediately
  /// lock a phone whose ordinary idle deadline has already elapsed.
  private static func runPlan(_ path: String, progress: @escaping @Sendable (String) async -> Void)
    async throws -> String
  {
    let summary = option("--output") ?? "benchmark-plan.json"
    func requireBasename(_ value: String) throws {
      guard !value.isEmpty, !value.contains("/"), value != ".", value != ".." else {
        throw STTError.invalidBundle("Benchmark plan paths must be Documents basenames")
      }
    }
    try requireBasename(path)
    try requireBasename(summary)
    let plan = try JSONDecoder().decode(
      Plan.self, from: Data(contentsOf: URL.documentsDirectory.appending(path: path)))
    guard (1...16).contains(plan.jobs.count), Set(plan.jobs.map(\.output)).count == plan.jobs.count
    else {
      throw STTError.invalidBundle("Invalid or duplicate benchmark plan jobs")
    }
    for job in plan.jobs {
      for value in [job.model, job.audio, job.output] { try requireBasename(value) }
      guard (1...100).contains(job.runs) else {
        throw STTError.invalidBundle("Invalid benchmark repetition count")
      }
      if let concurrency = job.encoderConcurrency, !(1...4).contains(concurrency) {
        throw STTError.invalidBundle("Invalid encoder concurrency")
      }
      let metadata =
        try JSONSerialization.jsonObject(
          with: Data(
            contentsOf: URL.documentsDirectory.appending(path: job.model + "/metadata.json")))
        as? [String: Any]
      guard metadata?["format"] as? String == "parakeet-tdt-coreai-v1" else {
        throw STTError.invalidBundle(
          "The recording plan currently supports Core AI TDT bundles")
      }
    }
    let inputs = Set(
      ([path, "jfk_rice_16k_20s.wav"] + plan.jobs.flatMap { [$0.model, $0.audio] })
        .map { $0.precomposedStringWithCanonicalMapping.lowercased() })
    let suffixes = [
      "", ".error.json", ".progress.json", ".preparation.json", ".stages.json",
      ".probabilities.f32",
    ]
    let destinations = (plan.jobs.map(\.output) + [summary]).flatMap { output in
      suffixes.map { output + $0 }
    }
    let keys = destinations.map { $0.precomposedStringWithCanonicalMapping.lowercased() }
    guard Set(keys).count == keys.count, inputs.isDisjoint(with: keys),
      destinations.allSatisfy({
        !FileManager.default.fileExists(atPath: URL.documentsDirectory.appending(path: $0).path)
      })
    else {
      throw STTError.invalidBundle(
        "Benchmark outputs must be new paths distinct from every input and report")
    }
    for job in plan.jobs {
      var args = [
        "--model", job.model, "--audio", job.audio, "--output", job.output, "--runs",
        String(job.runs),
      ]
      if job.verify == true { args.append("--verify-bundle") }
      if let concurrency = job.encoderConcurrency {
        args += ["--encoder-concurrency", String(concurrency)]
      }
      try await $invocationArguments.withValue(args) {
        do {
          _ = try await run(progress: progress)
        } catch {
          try? write(
            [
              "error": error.localizedDescription,
              "diagnostics": CoreAIModelAsset.diagnosticDescription(error),
            ],
            to: URL.documentsDirectory.appending(path: job.output + ".error.json"))
          throw error
        }
      }
    }
    try write(
      ["complete": true, "reports": plan.jobs.map(\.output)],
      to: URL.documentsDirectory.appending(path: summary))
    return "Benchmark plan completed."
  }

  #if os(iOS)
    private static func runQueue(
      _ name: String, progress: @escaping @Sendable (String) async -> Void
    )
      async throws -> String
    {
      guard name.range(of: "^[A-Za-z0-9_-]{1,80}$", options: .regularExpression) != nil else {
        throw STTError.invalidBundle("Invalid qualification queue name")
      }
      let queue = URL.documentsDirectory.appending(path: name)
      try FileManager.default.createDirectory(at: queue, withIntermediateDirectories: true)
      let root = URL.documentsDirectory.resolvingSymlinksInPath().standardizedFileURL
      guard queue.resolvingSymlinksInPath().standardizedFileURL.path.hasPrefix(root.path + "/")
      else {
        throw STTError.invalidBundle("Qualification queue escapes Documents")
      }
      var processed: Set<String> = []
      while true {
        try Task.checkCancellation()
        if FileManager.default.fileExists(atPath: queue.appending(path: "stop").path) {
          return "Qualification queue stopped."
        }
        let jobs = try FileManager.default.contentsOfDirectory(
          at: queue, includingPropertiesForKeys: nil
        )
        .filter {
          $0.lastPathComponent.hasSuffix(".job.json") && !processed.contains($0.lastPathComponent)
            && FileManager.default.fileExists(atPath: $0.appendingPathExtension("ready").path)
        }
        .sorted { $0.lastPathComponent < $1.lastPathComponent }
        guard let source = jobs.first else {
          await progress("Waiting for the next qualification job…")
          try await Task.sleep(for: .seconds(1))
          continue
        }
        processed.insert(source.lastPathComponent)
        let identity = try BenchmarkQueueJob.identity(for: source)
        do {
          let job = try BenchmarkQueueJob.load(from: source, queue: queue)
          let invocation = try job.invocation(documents: .documentsDirectory, queue: queue)
          var status: [String: Any] = ["id": job.id, "state": "running"]
          try write(status, to: identity.status)
          do {
            try await $invocationArguments.withValue(invocation.arguments) {
              _ = try await run(progress: progress)
            }
            status["state"] = "complete"
          } catch {
            status["state"] = "failed"
            status["error"] = error.localizedDescription
            try? write(
              [
                "error": error.localizedDescription,
                "diagnostics": CoreAIModelAsset.diagnosticDescription(error),
              ],
              to: invocation.report.appendingPathExtension("error.json"))
          }
          await GladeDiagnostics.flushLogs()
          try write(status, to: identity.status)
          print("Qualification job", job.id, status["state"]!)
        } catch {
          try write(
            ["id": identity.id, "state": "rejected", "error": error.localizedDescription],
            to: identity.status)
          print("Qualification job rejected:", source.lastPathComponent, error.localizedDescription)
          await progress("Qualification job rejected: \(error.localizedDescription)")
        }
      }
    }

  #endif

  #if DEBUG
    static let hostBuildConfiguration = "Debug"
  #else
    static let hostBuildConfiguration = "Release"
  #endif
  struct LifecycleEvent: Sendable, Codable {
    let state: String
    let uptime: Double
  }
  static let lifecycle = Mutex<[LifecycleEvent]>([])
  static func recordLifecycle(_ phase: ScenePhase) {
    let name: String
    switch phase {
    case .active: name = "active"
    case .inactive: name = "inactive"
    case .background: name = "background"
    @unknown default: name = "unknown"
    }
    lifecycle.withLock {
      $0.append(LifecycleEvent(state: name, uptime: ProcessInfo.processInfo.systemUptime))
    }
    print("Scene phase:", name)
  }
  static func lifecycleReport(from start: Double, to end: Double) -> [String: Any] {
    let events = lifecycle.withLock { $0 }
    let initialState = events.last(where: { $0.uptime <= start })?.state ?? "unknown"
    let during = events.filter { $0.uptime > start && $0.uptime <= end }
    return [
      "initial_state": initialState,
      "uninterrupted_foreground": initialState == "active"
        && during.allSatisfy { $0.state == "active" },
      "events": during.map {
        ["state": $0.state, "seconds_from_start": $0.uptime - start] as [String: Any]
      },
    ]
  }
  static var isActive: Bool { lifecycle.withLock { $0.last?.state == "active" } }
  struct SampleState: Sendable {
    var phase = "starting"
    var peak: UInt64 = 0
    var peakCombined: UInt64 = 0
    var peakNeural: UInt64 = 0
    var minimumAvailable = UInt64.max
  }
  static let signposter = OSSignposter(subsystem: "Glade", category: "DeviceBenchmark")
  /// Human-visible name of the model this launch is benchmarking, for the
  /// persistent UI header and log banners. Nil for plan/queue launches,
  /// whose jobs name their own models.
  static var modelTitle: String? {
    option("--model") ?? option("--group-model") ?? option("--mfa-model")
      ?? option("--coreml-hybrid") ?? option("--probe-asset") ?? option("--llm-model")
      ?? option("--cache-probe") ?? option("--tts-family")
  }
  static func option(_ key: String) -> String? {
    let args = arguments
    guard let index = args.firstIndex(of: key), index + 1 < args.count else { return nil }
    return args[index + 1]
  }
  static func write(_ value: [String: Any], to url: URL) throws {
    try JSONSerialization.data(withJSONObject: value, options: [.prettyPrinted, .sortedKeys]).write(
      to: url, options: .atomic)
  }
  static func waitForTrace(state: borrowing Mutex<SampleState>) async throws {
    guard let marker = option("--trace-ready-file") else { return }
    let url = URL.documentsDirectory.appendingPathComponent(marker)
    state.withLock { $0.phase = "Waiting for Instruments recording" }
    print("Trace ready pid", getpid())
    let deadline = ProcessInfo.processInfo.systemUptime + 120
    while (try? String(contentsOf: url, encoding: .utf8)) != "Recording started\n" {
      guard ProcessInfo.processInfo.systemUptime < deadline else {
        throw STTError.invalidBundle(
          "Instruments did not authorize the recording within 120 seconds")
      }
      try await Task.sleep(for: .milliseconds(100))
    }
    // devicectl reads destination metadata after writing it. Removing this
    // unique marker here races that acknowledgement and makes copy fail.
    guard lifecycle.withLock({ $0.last?.state }) == "active" else {
      throw STTError.invalidBundle("benchmark lost foreground while waiting for Instruments")
    }
    print("Trace recording acknowledged")
  }
  static func requireRelativeBenchmarkPath(_ path: String) throws {
    guard !path.isEmpty, !path.hasPrefix("/"),
      !path.split(separator: "/", omittingEmptySubsequences: false).contains(where: {
        $0.isEmpty || $0 == "." || $0 == ".."
      })
    else { throw STTError.invalidBundle("Invalid benchmark relative path") }
  }
  static func verify(_ directory: URL) throws -> Int {
    struct Entry: Decodable {
      let path: String
      let bytes: Int
      let sha256: String
    }
    let root = directory.resolvingSymlinksInPath()
    let manifest: URL
    if let path = option("--verification-manifest") {
      try requireRelativeBenchmarkPath(path)
      manifest = URL.documentsDirectory.appending(path: path)
      guard
        manifest.resolvingSymlinksInPath().path.hasPrefix(
          URL.documentsDirectory.resolvingSymlinksInPath().path + "/")
      else { throw STTError.invalidBundle("Verification manifest escapes Documents") }
    } else {
      manifest = directory.appending(path: "SHA256.json")
    }
    let handle = try FileHandle(forReadingFrom: manifest)
    defer { try? handle.close() }
    let raw = try handle.read(upToCount: 16 * 1024 * 1024 + 1) ?? Data()
    guard raw.count <= 16 * 1024 * 1024 else {
      throw STTError.invalidBundle("Verification manifest too large")
    }
    let entries = try JSONDecoder().decode([Entry].self, from: raw)
    guard !entries.isEmpty, entries.count <= 4096,
      Set(entries.map { $0.path.precomposedStringWithCanonicalMapping.lowercased() }).count
        == entries.count
    else { throw STTError.invalidBundle("Empty or duplicate verification manifest") }
    for entry in entries {
      try requireRelativeBenchmarkPath(entry.path)
      let url = directory.appendingPathComponent(entry.path).resolvingSymlinksInPath()
      guard entry.bytes >= 0,
        entry.sha256.range(of: "^[a-f0-9]{64}$", options: .regularExpression) != nil,
        url.path.hasPrefix(root.path + "/"),
        try url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true
      else { throw STTError.invalidBundle("Invalid verification entry") }
      let file = try FileHandle(forReadingFrom: url)
      defer { try? file.close() }
      var hash = SHA256()
      var count = 0
      while true {
        // FileHandle's bridged NSData may outlive its Swift binding
        // until the worker's autorelease pool drains. Bound verification
        // memory independently of the multi-gigabyte bundle size.
        let size = try autoreleasepool {
          guard let data = try file.read(upToCount: 1024 * 1024), !data.isEmpty else { return 0 }
          hash.update(data: data)
          return data.count
        }
        if size == 0 { break }
        count += size
      }
      let actual = hash.finalize().map { String(format: "%02x", $0) }.joined()
      guard count == entry.bytes, actual == entry.sha256 else {
        throw STTError.invalidBundle("checksum mismatch: \(entry.path)")
      }
    }
    return entries.count
  }
  static func run(progress: @escaping @Sendable (String) async -> Void) async throws -> String {
    setbuf(stdout, nil)
    #if os(iOS)
      if let queue = option("--benchmark-queue") {
        return try await runQueue(queue, progress: progress)
      }
    #endif
    if let plan = option("--benchmark-plan") { return try await runPlan(plan, progress: progress) }
    guard ["default", "fastPrediction"].contains(option("--coreml-strategy") ?? "fastPrediction")
    else {
      throw STTError.invalidBundle("--coreml-strategy must be default or fastPrediction")
    }
    // A cached load can finish before SwiftUI's first active-scene event.
    // Keep startup animation out of both warmup and clean timing intervals.
    let foregroundDeadline = ProcessInfo.processInfo.systemUptime + 30
    while lifecycle.withLock({ $0.last?.state }) != "active" {
      guard ProcessInfo.processInfo.systemUptime < foregroundDeadline else {
        throw STTError.invalidBundle("benchmark did not become active in the foreground")
      }
      try await Task.sleep(for: .milliseconds(100))
    }
    if let source = option("--install-nemotron-preview") {
      return try installNemotronPreview(source: source)
    }
    #if os(watchOS)
      if arguments.contains("--watch-catchup") {
        return try await WatchCatchupBenchmark.run(progress: progress)
      }
    #endif
    #if os(iOS)
      if option("--tts-family") != nil {
        return try await TTSDeviceBenchmark.run(progress: progress)
      }
    #endif
    if option("--mfa-model") != nil { return try await runMFA(progress: progress) }
    #if os(watchOS)
      if option("--llm-model") != nil {
        return try await WatchLlamaBenchmark.run(progress: progress)
      }
    #endif
    if option("--cache-probe") != nil {
      return try await runCacheProbe(progress: progress)
    }
    if option("--probe-asset") != nil {
      return try await runComputeProbe(progress: progress)
    }
    guard let modelName = option("--group-model") ?? option("--model"),
      let audioName = option("--audio")
    else {
      throw STTError.invalidBundle("Pass --model and --audio relative to Documents.")
    }
    let root = URL.documentsDirectory
    var modelDirectory: URL
    if option("--group-model") != nil {
      guard
        !modelName.split(separator: "/", omittingEmptySubsequences: false)
          .contains(where: { $0.isEmpty || $0 == "." || $0 == ".." }),
        let group = FileManager.default.containerURL(
          forSecurityApplicationGroupIdentifier: "group.zeropascals.Models")
      else {
        throw STTError.invalidBundle("Invalid shared model path")
      }
      modelDirectory = group.appendingPathComponent(modelName)
    } else {
      modelDirectory = root.appendingPathComponent(modelName)
    }
    var freshDirectory: URL?
    if arguments.contains("--fresh-coreml-source") {
      let copy = root.appendingPathComponent("CoreMLPreparation-" + UUID().uuidString)
      try FileManager.default.copyItem(at: modelDirectory, to: copy)
      modelDirectory = copy
      freshDirectory = copy
    }
    defer { if let freshDirectory { try? FileManager.default.removeItem(at: freshDirectory) } }
    let output = root.appendingPathComponent(option("--output") ?? "benchmark-result.json")
    let state = Mutex(SampleState())
    let stageTimings = Mutex<[String: [Double]]>([:])
    let started = ProcessInfo.processInfo.systemUptime
    let sampler = Task.detached {
      var lastHeartbeat = 0.0
      while !Task.isCancelled {
        let snapshot = memorySnapshot()
        let memory = snapshot["client_footprint_bytes", default: 0]
        let available = UInt64(os_proc_available_memory())
        let neural = snapshot["neural_nofootprint_total_bytes", default: 0]
        let phase = state.withLock { value in
          value.peak = max(value.peak, memory)
          value.peakNeural = max(value.peakNeural, neural)
          value.peakCombined = max(value.peakCombined, memory + neural)
          value.minimumAvailable = min(value.minimumAvailable, available)
          return value.phase
        }
        let elapsed = ProcessInfo.processInfo.systemUptime - started
        if elapsed - lastHeartbeat >= 5 {
          lastHeartbeat = elapsed
          let message =
            "\(phase) — \(Int(elapsed)) s elapsed; footprint \(memory / 1_000_000) MB; app headroom \(available / 1_000_000) MB; thermal \(ProcessInfo.processInfo.thermalState.rawValue)"
          print(message)
          try? write(
            [
              "phase": phase, "elapsed_seconds": elapsed, "footprint_bytes": memory,
              "available_app_bytes": available,
              "thermal": ProcessInfo.processInfo.thermalState.rawValue,
            ],
            to: output.appendingPathExtension("progress.json"))
          // Keep UI rendering out of the measured inference/ANE trace.
          if phase != "Warmup" && !phase.hasPrefix("Run ") { await progress(message) }
        }
        try? await Task.sleep(for: .milliseconds(50))
      }
    }
    defer { sampler.cancel() }
    var verifiedFiles = 0
    if arguments.contains("--verify-bundle") {
      state.withLock { $0.phase = "Verifying model files" }
      verifiedFiles = try verify(modelDirectory)
      print(
        "Verified", verifiedFiles, "model files; footprint", footprint(), "app headroom",
        os_proc_available_memory())
    }
    let preparationMemory = memorySnapshot()
    state.withLock {
      $0.phase = "Preparing model"
      $0.peak = preparationMemory["client_footprint_bytes", default: 0]
      $0.peakNeural = preparationMemory["neural_nofootprint_total_bytes", default: 0]
      $0.peakCombined = $0.peak + $0.peakNeural
      $0.minimumAvailable = UInt64(os_proc_available_memory())
    }
    let preparationStart = ProcessInfo.processInfo.systemUptime
    if arguments.contains("--respecialize") {
      let items = try FileManager.default.contentsOfDirectory(
        at: modelDirectory, includingPropertiesForKeys: nil)
      for asset in items.filter({ $0.pathExtension == "aimodel" }).sorted(by: { $0.path < $1.path })
      {
        try STTModelCache.deleteEntries(for: asset)
        print("Invalidated cached specialization for:", asset.lastPathComponent)
      }
    }
    if let name = option("--invalidate-asset-cache") {
      guard !name.isEmpty, !name.contains("/"), name.hasSuffix(".aimodel") else {
        throw STTError.invalidBundle("cache invalidation needs one .aimodel basename")
      }
      let asset = modelDirectory.appendingPathComponent(name)
      guard FileManager.default.fileExists(atPath: asset.path) else {
        throw STTError.invalidBundle("cache invalidation asset does not exist: \(name)")
      }
      try AIModelCache.default.deleteEntry(
        for: asset,
        options: SpecializationOptions(preferredComputeUnitKind: .neuralEngine))
      print("Invalidated requested ANE-preferred asset cache:", name)
    }
    let isNative = arguments.contains("--native")
    let metadata =
      isNative
      ? nil
      : try JSONSerialization.jsonObject(
        with: Data(contentsOf: modelDirectory.appendingPathComponent("metadata.json")))
        as? [String: Any]
    let format = metadata?["format"] as? String
    print(
      "=== Benchmark model: \(modelName) format: \(format ?? "unknown") audio: \(audioName) ===")
    await progress("Benchmark model: \(modelName) (\(format ?? "unknown"))")
    if option("--qwen-decoder") != nil, format != "qwen3-asr-coreai-v1" {
      throw STTError.invalidBundle("Decoder placement override requires Qwen3-ASR")
    }
    if arguments.contains("--cpu-only"),
      ![
        "parakeet-hybrid-coreai-v1", "parakeet-tdt-coreml-v1",
        "nemotron-rnnt-streaming-coreml-v1", "nemotron3-diarization-coreml-v1",
      ].contains(format ?? "")
    {
      throw STTError.invalidBundle("CPU-only control is unavailable for this model family")
    }
    if option("--encoder-concurrency") != nil, format != "parakeet-tdt-coreai-v1" {
      throw STTError.invalidBundle("Encoder concurrency override requires a Core AI TDT bundle")
    }
    if format == "qwen3-forced-aligner-coreai-v1" {
      return try await runAlignment(
        modelDirectory: modelDirectory, metadata: metadata!, output: output,
        state: state, verifiedFiles: verifiedFiles,
        onPreparationStage: { label in state.withLock { $0.phase = "Preparing model — \(label)" } },
        progress: progress)
    }
    if format == "nemotron-rnnt-streaming-coreai-v1" || format == "nemotron3-diarization-coreai-v1"
      || format == "nemotron3-diarization-coreml-v1"
      || format == "nemotron-rnnt-streaming-coreml-v1"
    {
      return try await runStateful(
        modelDirectory: modelDirectory, metadata: metadata!, output: output,
        state: state, verifiedFiles: verifiedFiles,
        onPreparationStage: { label in
          state.withLock { $0.phase = "Preparing model — \(label)" }
          Task { await progress(label) }
        }, progress: progress)
    }
    let isTurboCTC = format == "granite-turboctc-coreai-v1"
    let isCoreMLParakeet = format == "parakeet-tdt-coreml-v1"
    let parakeetBundle =
      format == "parakeet-tdt-coreai-v1" ? try ParakeetModelBundle(directory: modelDirectory) : nil
    let encoderConcurrency: Int?
    if let raw = option("--encoder-concurrency") {
      guard let value = Int(raw), (1...4).contains(value), parakeetBundle != nil else {
        throw STTError.invalidBundle(
          "--encoder-concurrency requires a Core AI TDT bundle and a value from 1 through 4")
      }
      encoderConcurrency = value
    } else {
      encoderConcurrency = nil
    }
    let hybridBundle =
      format == "parakeet-hybrid-coreai-v1"
      ? try ParakeetHybridModelBundle(directory: modelDirectory) : nil
    let coreMLHybrid = option("--coreml-hybrid")
    let isCoreMLAcoustic = coreMLHybrid != nil || isCoreMLParakeet
    guard let coreMLConcurrency = Int(option("--coreml-concurrency") ?? "1"),
      (1...4).contains(coreMLConcurrency),
      isCoreMLAcoustic || option("--coreml-concurrency") == nil
    else {
      throw STTError.invalidBundle(
        "--coreml-concurrency requires a Core ML acoustic runtime and a value from 1 through 4")
    }
    if let coreMLHybrid {
      guard hybridBundle != nil,
        !coreMLHybrid.split(separator: "/", omittingEmptySubsequences: false)
          .contains(where: { $0.isEmpty || $0 == "." || $0 == ".." })
      else {
        throw STTError.invalidBundle(
          "--coreml-hybrid needs a relative diagnostic directory and Parakeet hybrid bundle")
      }
    }
    let cpuOnly = arguments.contains("--cpu-only")
    if cpuOnly && hybridBundle == nil && !isCoreMLParakeet {
      throw STTError.invalidBundle(
        "--cpu-only requires a Parakeet hybrid or experimental Core ML bundle")
    }
    let cohereBundle =
      format == "cohere-transcribe-coreai-v1" || format == "cohere-transcribe-coreai-v2"
      ? try CohereModelBundle(directory: modelDirectory) : nil
    let qwenASRBundle =
      format == "qwen3-asr-coreai-v1" ? try QwenASRModelBundle(directory: modelDirectory) : nil
    let turboBundle = isTurboCTC ? try TurboCTCModelBundle(directory: modelDirectory) : nil
    let bundle =
      isTurboCTC || isNative || isCoreMLParakeet || parakeetBundle != nil || hybridBundle != nil
        || cohereBundle != nil || qwenASRBundle != nil
      ? nil : try GraniteNARModelBundle(directory: modelDirectory)
    let preparationEvents = Mutex<[STTPreparationProgress]>([])
    let preparationProgress: @Sendable (STTPreparationProgress) async -> Void = { event in
      let label: String
      let suffix = isCoreMLAcoustic ? "mlmodelc" : "aimodel"
      if event.phase != .starting { preparationEvents.withLock { $0.append(event) } }
      if event.phase == .ready {
        label =
          "Prepared \(event.completedAssets)/\(event.totalAssets): \(event.asset).\(suffix) — \(String(format: "%.2f", event.seconds)) s, \(event.functionCount) functions"
        print(label)
      } else if event.phase == .retrying {
        label =
          "Retrying \(event.asset).\(suffix) after \(String(format: "%.2f", event.seconds)) s: \(event.detail ?? "load failure")"
        print(label)
      } else {
        label =
          "Preparing \(event.asset).\(suffix) — \(event.completedAssets)/\(event.totalAssets) ready"
        print(label)
      }
      state.withLock { $0.phase = label }
      if event.phase != .starting {
        let memory = memorySnapshot()
        print("Preparation memory", event.asset, memory)
        try? write(
          ["asset": event.asset, "completed_assets": event.completedAssets, "memory": memory],
          to: output.appendingPathExtension("preparation.json"))
      }
      await progress(label)
    }
    let arguments = arguments
    let retainAllShapes: Bool? =
      arguments.contains("--all-shapes")
      ? true
      : (arguments.contains("--active-shapes") ? false : nil)
    if arguments.contains("--two-pass") {
      guard let bundle else {
        throw STTError.invalidBundle("TurboCTC has no editor or two-pass mode")
      }
      let runtime = try GraniteNARTiledTranscriber(
        bundle: bundle, retainAllShapes: retainAllShapes,
        preparationProgress: preparationProgress)
      return try await runTwoPass(
        runtime: runtime, bundle: bundle, state: state,
        output: output, progress: progress)
    }
    let base: any STTTranscribing
    if isNative {
      #if os(iOS)
        base = NativeBenchmarkRuntime(url: modelDirectory)
      #else
        throw STTError.invalidBundle("transcribe.cpp comparison is available only on iOS")
      #endif
    } else if let turboBundle {
      base = try TurboCTCTranscriber(
        bundle: turboBundle, preparationProgress: preparationProgress,
        stageTiming: { name, seconds in
          stageTimings.withLock { $0[name, default: []].append(seconds) }
        })
    } else if isCoreMLParakeet {
      guard option("--decoding") == nil || option("--decoding") == "tdt" else {
        throw STTError.invalidBundle("Parakeet V2 Core ML uses the TDT decoding head")
      }
      base = try CoreMLParakeetTDTBenchmark(
        directory: modelDirectory, cpuOnly: cpuOnly,
        concurrency: coreMLConcurrency, progress: preparationProgress,
        timing: { name, seconds in stageTimings.withLock { $0[name, default: []].append(seconds) } }
      )
    } else if let parakeetBundle {
      base = try parakeetBundle.makeTranscriber(
        encoderConcurrency: encoderConcurrency,
        preparationProgress: preparationProgress)
    } else if let hybridBundle {
      guard
        let mode = ParakeetDecodingMode(
          rawValue: option("--decoding") ?? hybridBundle.defaultDecodingMode.rawValue)
      else {
        throw STTError.invalidBundle("Parakeet 110M decoding must be tdt or ctc")
      }
      if let coreMLHybrid {
        base = try CoreMLHybridBenchmark(
          bundle: hybridBundle,
          directory: root.appendingPathComponent(coreMLHybrid), mode: mode, cpuOnly: cpuOnly,
          concurrency: coreMLConcurrency,
          progress: preparationProgress,
          timing: { name, seconds in stageTimings.withLock { $0[name, default: []].append(seconds) }
          })
      } else {
        base = try ParakeetHybridTranscriber(
          bundle: hybridBundle, mode: mode,
          decoderPlacement: cpuOnly ? .cpu : nil,
          encoderSpecialization: cpuOnly
            ? .cpuOnly : .init(preferredComputeUnitKind: .neuralEngine),
          preparationProgress: preparationProgress,
          stageTiming: { name, seconds in
            stageTimings.withLock { $0[name, default: []].append(seconds) }
          })
      }
    } else if let cohereBundle {
      let batchSize = option("--batch-size").flatMap(Int.init)
      base = try CohereTranscriber(
        bundle: cohereBundle, language: option("--language").flatMap(GladeLanguage.init(identifier:)) ?? .english, batchSize: batchSize,
        preparationProgress: preparationProgress,
        stageTiming: { name, seconds in
          stageTimings.withLock { $0[name, default: []].append(seconds) }
        })
    } else if let qwenASRBundle {
      guard
        let decoderPlacement = QwenASRDecoderPlacement(rawValue: option("--qwen-decoder") ?? "ane")
      else {
        throw STTError.invalidBundle("Qwen decoder must be ane or gpu")
      }
      base = try QwenASRTranscriber(
        bundle: qwenASRBundle, language: option("--language").flatMap(GladeLanguage.init(identifier:)), decoderPlacement: decoderPlacement,
        preparationProgress: preparationProgress,
        stageTiming: { name, seconds in
          stageTimings.withLock { $0[name, default: []].append(seconds) }
        })
    } else if let bundle {
      base = try bundle.makeTranscriber(
        retainAllShapes: retainAllShapes, preparationProgress: preparationProgress)
    } else {
      throw STTError.invalidBundle("missing model metadata")
    }
    let activeShapes = bundle != nil && (base as? GraniteNARTiledTranscriber)?.retainAllShapes != true
    let runtime = BenchmarkRuntime(base)
    let vad = try option("--vad").map { try SileroVAD(directory: root.appendingPathComponent($0)) }
    let recordingRuntime: any STTTranscribing
    if let batched = base as? any STTBatchTranscribing {
      recordingRuntime = BatchBenchmarkRuntime(base: batched, recorder: runtime)
    } else {
      recordingRuntime = runtime
    }
    let recording = try STTRecordingTranscriber(runtime: recordingRuntime, vad: vad)
    try await runtime.prepare()
    try await vad?.prepare()
    let preparation = ProcessInfo.processInfo.systemUptime - preparationStart
    var cachedPlacement: [String: STTModelPlacement] = [:]
    for asset in isCoreMLAcoustic ? [] : STTModelCache.loadedAssets(in: modelDirectory) {
      cachedPlacement[asset.lastPathComponent] = STTModelCache.placement(
        for: asset,
        options: cpuOnly ? .cpuOnly : .init(preferredComputeUnitKind: .neuralEngine))
    }
    let placementJSON = try JSONSerialization.jsonObject(
      with: JSONEncoder().encode(cachedPlacement))
    print("Cached placement", cachedPlacement.mapValues { $0.status.rawValue })
    let loadLifecycle = lifecycleReport(from: preparationStart, to: preparationStart + preparation)
    let loadMemory = state.withLock {
      [
        "peak_client_footprint_bytes": $0.peak,
        "peak_neural_nofootprint_total_bytes": $0.peakNeural,
        "peak_combined_attributed_bytes": $0.peakCombined,
        "minimum_available_app_bytes": $0.minimumAvailable,
      ]
    }
    print("Prepared model in", preparation, "seconds")
    let loadSnapshot = memorySnapshot()
    try write(
      [
        "load_seconds": preparation, "load_memory": loadMemory, "load_instant_memory": loadSnapshot,
        "load_scope": isCoreMLAcoustic
          ? "Loading precompiled .mlmodelc packages; any on-device specialization is included and not independently observed. Source compilation is measured separately."
          : "Core AI specialization and function loading",
        "cached_placement_evidence": placementJSON,
        "load_lifecycle": loadLifecycle,
        "preparation_assets": try JSONSerialization.jsonObject(
          with: JSONEncoder().encode(preparationEvents.withLock { $0 })),
      ],
      to: output.appendingPathExtension("preparation.json"))
    if let settle = option("--settle").flatMap(Double.init), settle > 0 {
      try await Task.sleep(for: .seconds(settle))
      print("Settled preparation memory", memorySnapshot())
    }
    if arguments.contains("--prepare-only") {
      try write(
        [
          "complete": true, "prepare_only": true, "load_seconds": preparation,
          "cached_placement_evidence": placementJSON,
          "load_memory": loadMemory, "before_settle": loadSnapshot,
          "after_settle": memorySnapshot(), "load_lifecycle": loadLifecycle,
        ], to: output)
      await runtime.release()
      return "Preparation complete."
    }
    await progress("Prepared. Running warmup and timed passes…")
    func transcribe(_ name: String, phase: String) async throws -> [String: Any] {
      let initialMemory = memorySnapshot()
      state.withLock {
        $0.phase = phase
        $0.peak = initialMemory["client_footprint_bytes", default: 0]
        $0.peakNeural = initialMemory["neural_nofootprint_total_bytes", default: 0]
        $0.peakCombined = $0.peak + $0.peakNeural
        $0.minimumAvailable = UInt64(os_proc_available_memory())
      }
      await runtime.reset()
      stageTimings.withLock { $0.removeAll(keepingCapacity: true) }
      let url = root.appendingPathComponent(name)
      let file = try AVAudioFile(forReading: url)
      guard file.processingFormat.sampleRate == 16000, file.processingFormat.channelCount == 1
      else {
        throw STTError.invalidBundle("benchmark expects mono 16 kHz WAV")
      }
      let begin = Mutex(0.0)
      let thermal = ProcessInfo.processInfo.thermalState.rawValue
      let scope = signposter.beginInterval(
        "STT recording", id: signposter.makeSignpostID(), "\(phase, privacy: .public)")
      try await recording.transcribe(
        fileURL: url,
        onPrepared: {
          begin.withLock { $0 = ProcessInfo.processInfo.systemUptime }
        }, onSegment: { segment in await runtime.append(segment) })
      let end = ProcessInfo.processInfo.systemUptime
      let start = begin.withLock { $0 }
      let seconds = end - start
      signposter.endInterval("STT recording", scope)
      let segments = try await runtime.result(expectedSamples: file.length)
      let memory = state.withLock {
        [
          "peak_client_footprint_bytes": $0.peak,
          "peak_neural_nofootprint_total_bytes": $0.peakNeural,
          "peak_combined_attributed_bytes": $0.peakCombined,
          "minimum_available_app_bytes": $0.minimumAvailable,
        ]
      }
      return [
        "seconds": seconds, "segments": segments.map(\.json), "consumed_samples": file.length,
        "text": segments.map { $0.transcript.text.trimmingCharacters(in: .whitespacesAndNewlines) }
          .joined(separator: " "),
        "memory": memory, "memory_at_end": memorySnapshot(),
        "lifecycle": lifecycleReport(from: start, to: end),
        "stage_timings": stageTimings.withLock { $0 },
        "thermal_start": thermal, "thermal_end": ProcessInfo.processInfo.thermalState.rawValue,
      ]
    }
    let warmup = try await transcribe(option("--warmup") ?? audioName, phase: "Warmup")
    print("Warmup", warmup["seconds"]!, warmup["text"]!)
    try await waitForTrace(state: state)
    let source = try AVAudioFile(forReading: root.appendingPathComponent(audioName))
    var runs: [[String: Any]] = []
    var report: [String: Any] = [
      "model": modelName,
      "decoding_mode": option("--decoding") ?? hybridBundle?.defaultDecodingMode.rawValue
        ?? (isCoreMLParakeet ? "tdt" : "model-default"),
      "host_build_configuration": hostBuildConfiguration,
      "qwen_decoder_placement": qwenASRBundle == nil
        ? NSNull() : (option("--qwen-decoder") ?? "ane") as Any,
      "backend": isNative
        ? "Lexeme packaged transcribe.cpp, Metal, 4 CPU threads"
        : (isCoreMLAcoustic
          ? "Experimental Core ML \(cpuOnly ? "CPU-only" : "CPU+ANE") encoder; CPU decoder; \(coreMLConcurrency) concurrent async requests"
          : (cpuOnly
            ? "Core AI CPU-only encoder; CPU decoder"
            : option("--qwen-decoder") == "gpu"
              ? "Core AI, ANE encoder/prefill and GPU decoder preferred" : "Core AI, ANE preferred")),
      "coreai_available_compute_units": ComputeUnitKind.availableKinds.map {
        String(describing: $0)
      }.sorted(),
      "revision": isNative
        ? "GGUF recorded separately"
        : metadata?["revision"] as? String ?? "recorded in bundle metadata",
      "weight_precision": isNative
        ? "Q8_0"
        : turboBundle?.weightPrecision ?? bundle?.weightPrecision ?? metadata?["precision"]
          as? String ?? "see bundle metadata",
      "activation_precision": isNative
        ? "native mixed precision"
        : turboBundle?.activationPrecision ?? bundle?.activationPrecision ?? "fp16",
      "bundle_metadata": metadata ?? [:],
      "parakeet_encoder_concurrency": parakeetBundle.map {
        encoderConcurrency ?? $0.runtimePolicy?.encoderConcurrency
          ?? 1
      } as Any? ?? NSNull(),
      "shape_residency": activeShapes ? "selected" : "all",
      "os": ProcessInfo.processInfo.operatingSystemVersionString,
      "device_architecture": AIModel.deviceArchitectureName,
      "physical_memory_bytes": ProcessInfo.processInfo.physicalMemory,
      "low_power_mode": ProcessInfo.processInfo.isLowPowerModeEnabled,
      "verified_model_files": verifiedFiles, "audio": audioName,
      "audio_seconds": Double(source.length) / 16000,
      "load_seconds": preparation, "load_memory": loadMemory, "load_lifecycle": loadLifecycle,
      "load_instant_memory": loadSnapshot,
      "cached_placement_evidence": placementJSON,
      "warmup": warmup, "vad": option("--vad") ?? "none",
      "preparation_assets": try JSONSerialization.jsonObject(
        with: JSONEncoder().encode(preparationEvents.withLock { $0 })),
      "encoder_tile_buckets": bundle?.tiles?.encoderBuckets ?? [],
      "editor_position_buckets": bundle?.editorPositionBuckets ?? [],
      "turboctc_frame_buckets": turboBundle?.frameBuckets ?? [],
      "complete": false,
      "scope":
        "Public STTRecordingTranscriber with the selected model-specific runtime. Timing begins after preparation, includes bounded WAV conversion, chunking, inference and decoding; excludes JSON serialization. Benchmark wrapper retains runtime across runs. Footprint sampled every 50 ms, excluding external driver allocations; app headroom is os_proc_available_memory, not system free RAM. Cached placement describes compiler plans; executed device placement requires a separate trace.",
      "invalidated_asset_cache": option("--invalidate-asset-cache") as Any? ?? NSNull(),
    ]
    if isCoreMLAcoustic {
      report["coreml_encoder_concurrency"] = coreMLConcurrency
      if let batched = base as? any STTBatchTranscribing {
        report["coreml_recording_batch_size"] = await batched.recordingBatchSize
      }
      report["coreml_prediction_api"] = "async"
      report["coreml_specialization_strategy"] = option("--coreml-strategy") ?? "fastPrediction"
      report["coreml_fresh_source_path"] = freshDirectory != nil
      report["coreml_requested_compute_units"] = cpuOnly ? "cpuOnly" : "cpuAndNeuralEngine"
      report["coreml_load_scope"] =
        "Loading precompiled .mlmodelc packages; any on-device specialization is included and not independently observed. Source compilation is measured separately."
      if let policyData = try? Data(
        contentsOf: modelDirectory.appendingPathComponent("runtime.json")),
        let policy = try? JSONSerialization.jsonObject(with: policyData)
      {
        report["coreml_runtime_policy"] = policy
      }
    }
    for index in 0..<max(1, Int(option("--runs") ?? "3") ?? 3) {
      let result = try await transcribe(audioName, phase: "Run \(index + 1)")
      runs.append(result)
      report["runs"] = runs
      try write(report, to: output)
      print("Run", index + 1, result["seconds"]!, result["text"]!)
    }
    await runtime.release()
    report["complete"] = true
    try write(report, to: output)
    return
      "Complete. Preparation: \(preparation) s. Runs: \(runs.map { $0["seconds"]! }).\n\n\(runs.last!["text"]!)"
  }
  /// Same stage APIs and lossless handoff as the Mac experiment. This path
  /// intentionally benchmarks one complete recording per fresh app process.
  static func runTwoPass(
    runtime: GraniteNARTiledTranscriber, bundle: GraniteNARModelBundle,
    state: borrowing Mutex<SampleState>, output: URL,
    progress: @escaping @Sendable (String) async -> Void
  ) async throws -> String {
    guard Int(option("--runs") ?? "1") == 1,
      !arguments.contains("--prepare-only"),
      option("--trace-ready-file") == nil,
      let audioName = option("--audio"), let vadName = option("--vad")
    else {
      throw STTError.invalidBundle(
        "two-pass benchmark needs --runs 1 and --vad; preparation-only and tracing are separate experiments"
      )
    }
    let root = URL.documentsDirectory
    let file = try AVAudioFile(forReading: root.appendingPathComponent(audioName))
    guard file.processingFormat.sampleRate == 16000, file.processingFormat.channelCount == 1 else {
      throw STTError.invalidBundle("benchmark expects mono 16 kHz WAV")
    }
    struct Boundary {
      let start: Int64
      let count: Int
    }
    func read(_ source: AVAudioFile, start: Int64, count: Int) throws -> [Float] {
      guard start >= 0, (320...960_000).contains(count), start + Int64(count) <= source.length,
        let buffer = AVAudioPCMBuffer(
          pcmFormat: source.processingFormat, frameCapacity: AVAudioFrameCount(count))
      else {
        throw STTError.invalidBundle("invalid two-pass audio boundary")
      }
      source.framePosition = start
      try source.read(into: buffer, frameCount: AVAudioFrameCount(count))
      guard buffer.frameLength == count else {
        throw STTError.invalidBundle("unexpected audio EOF")
      }
      return Array(UnsafeBufferPointer(start: buffer.floatChannelData![0], count: count))
    }
    let start = ProcessInfo.processInfo.systemUptime
    let thermalStart = ProcessInfo.processInfo.thermalState.rawValue
    var checkpoints: [[String: Any]] = []
    var times: [String: Double] = [:]
    var warmupSeconds = 0.0
    func checkpoint(_ phase: String) async throws {
      state.withLock {
        $0.phase = phase
        $0.peak = max($0.peak, footprint())
      }
      let memory = memorySnapshot()
      checkpoints.append([
        "phase": phase, "seconds": ProcessInfo.processInfo.systemUptime - start, "memory": memory,
      ])
      let message =
        "\(phase) — footprint \(memory["client_footprint_bytes", default: 0] / 1_000_000) MB"
      print(message)
      await progress(message)
      try write(
        ["phase": phase, "checkpoints": checkpoints],
        to: output.appendingPathExtension("stages.json"))
    }
    let vad = try SileroVAD(directory: root.appendingPathComponent(vadName), computePolicy: .cpu)
    let spool = try GraniteNAREncodedChunkSpool()
    defer { try? spool.remove() }
    var records: [GraniteNAREncodedChunkSpool.Record] = []
    var segments: [BenchmarkRuntime.Segment] = []
    var warmRecord: GraniteNAREncodedChunkSpool.Record?
    do {
      try await checkpoint("Two-pass: finding speech boundaries")
      var begin = ProcessInfo.processInfo.systemUptime
      try await vad.prepare()
      try await vad.reset()
      let reader = try STTAudioFileReader(url: root.appendingPathComponent(audioName))
      var chunker = try STTChunker(maximumSeconds: 60)
      var boundaries: [Boundary] = []
      while let pcm = try reader.readMono16k() {
        try Task.checkCancellation()
        chunker.append(pcm)
        chunker.appendSpeech(try await vad.analyze(pcm, final: false))
        while let chunk = chunker.next() {
          boundaries.append(.init(start: chunk.startSample, count: chunk.pcm.count))
        }
      }
      chunker.appendSpeech(try await vad.analyze(try STTMono16kPCM(samples: []), final: true))
      while let chunk = chunker.next(final: true) {
        boundaries.append(.init(start: chunk.startSample, count: chunk.pcm.count))
      }
      guard chunker.consumedSamples == file.length else {
        throw STTError.invalidBundle("VAD planning omitted audio")
      }
      await vad.unload()
      times["vad_plan"] = ProcessInfo.processInfo.systemUptime - begin
      try await checkpoint("Two-pass: \(boundaries.count) chunks planned")

      begin = ProcessInfo.processInfo.systemUptime
      try await runtime.prepare(stage: .acoustic)
      times["acoustic_load"] = ProcessInfo.processInfo.systemUptime - begin
      try await checkpoint("Two-pass: acoustic stage prepared")
      if let warmup = option("--warmup") {
        begin = ProcessInfo.processInfo.systemUptime
        let short = try AVAudioFile(forReading: root.appendingPathComponent(warmup))
        let encoded = try await runtime.encodeChunk(
          pcm: try STTMono16kPCM(samples: read(short, start: 0, count: Int(short.length))))
        warmRecord = try spool.append(encoded, startSample: 0, index: Int.max)
        warmupSeconds += ProcessInfo.processInfo.systemUptime - begin
        try await checkpoint("Two-pass: acoustic warmup complete")
      }
      begin = ProcessInfo.processInfo.systemUptime
      for (index, boundary) in boundaries.enumerated() {
        try Task.checkCancellation()
        let encoded = try await runtime.encodeChunk(
          pcm: try STTMono16kPCM(samples: read(file, start: boundary.start, count: boundary.count)))
        records.append(try spool.append(encoded, startSample: boundary.start, index: index))
        try await checkpoint("Two-pass: encoded \(index + 1)/\(boundaries.count)")
      }
      times["acoustic_pass"] = ProcessInfo.processInfo.systemUptime - begin

      begin = ProcessInfo.processInfo.systemUptime
      await runtime.unload()
      try await checkpoint("Two-pass: acoustic stage released")
      try await runtime.prepare(stage: .editor)
      times["stage_switch_and_editor_load"] = ProcessInfo.processInfo.systemUptime - begin
      try await checkpoint("Two-pass: editor prepared")
      if let warmRecord {
        begin = ProcessInfo.processInfo.systemUptime
        _ = try await runtime.editChunk(spool.read(warmRecord))
        warmupSeconds += ProcessInfo.processInfo.systemUptime - begin
        try await checkpoint("Two-pass: editor warmup complete")
      }
      begin = ProcessInfo.processInfo.systemUptime
      for record in records {
        try Task.checkCancellation()
        let transcript = try await runtime.editChunk(spool.read(record))
        segments.append(
          .init(
            transcript: transcript, start: record.startSample,
            end: record.startSample + Int64(record.sampleCount)))
        try await checkpoint("Two-pass: edited \(record.index + 1)/\(records.count)")
      }
      times["editor_pass"] = ProcessInfo.processInfo.systemUptime - begin
      begin = ProcessInfo.processInfo.systemUptime
      await runtime.unload()
      times["final_unload"] = ProcessInfo.processInfo.systemUptime - begin
      try await checkpoint("Two-pass: complete, model released")
    } catch {
      await runtime.unload()
      await vad.unload()
      throw error
    }
    let end = ProcessInfo.processInfo.systemUptime
    times["warmup"] = warmupSeconds
    times["session_excluding_warmup"] = end - start - warmupSeconds
    times["transcription_and_vad"] =
      times["vad_plan", default: 0] + times["acoustic_pass", default: 0]
      + times["editor_pass", default: 0]
    let memory = state.withLock {
      ["peak_client_footprint_bytes": $0.peak, "minimum_available_app_bytes": $0.minimumAvailable]
    }
    let text = segments.map { $0.transcript.text.trimmingCharacters(in: .whitespacesAndNewlines) }
      .joined(separator: " ")
    let run: [String: Any] = [
      "seconds": times["session_excluding_warmup"]!, "times": times,
      "segments": segments.map(\.json), "consumed_samples": file.length, "text": text,
      "memory": memory, "memory_at_end": memorySnapshot(), "checkpoints": checkpoints,
      "lifecycle": lifecycleReport(from: start, to: end), "thermal_start": thermalStart,
      "thermal_end": ProcessInfo.processInfo.thermalState.rawValue,
      "spool_bytes": records.reduce(0) { $0 + $1.byteCount },
    ]
    try write(
      [
        "complete": true, "mode": "two-pass", "runs": [run], "model": option("--model")!,
        "shape_residency": runtime.retainAllShapes ? "all" : "selected", "audio": audioName,
        "audio_seconds": Double(file.length) / 16000, "revision": GraniteNARModelBundle.revision,
        "weight_precision": bundle.weightPrecision,
        "activation_precision": bundle.activationPrecision,
        "os": ProcessInfo.processInfo.operatingSystemVersionString,
        "device_architecture": AIModel.deviceArchitectureName,
        "low_power_mode": ProcessInfo.processInfo.isLowPowerModeEnabled,
        "scope":
          "One full recording using upfront CPU Silero and the same internal two-pass stage APIs/spool as the Mac benchmark. Public Apple runtime APIs only. Session includes stage preparation and progress/checkpoint overhead; explicit per-stage warmups excluded. Per-stage timings identify preparation separately. Process footprint sampled every 50 ms and at checkpoints, with task lifetime peak also reported. iOS neural footprint is included in app footprint. No independent memory cutoff.",
      ], to: output)
    return
      "Two-pass complete. \(String(format: "%.2f", times["session_excluding_warmup"]!)) s; peak app footprint \(memory["peak_client_footprint_bytes", default: 0] / 1_000_000) MB.\n\n\(text)"
  }

  static func footprint() -> UInt64 {
    vmInfo()?.phys_footprint ?? 0
  }
  static func memorySnapshot() -> [String: UInt64] {
    guard let info = vmInfo() else { return ["task_info_failed": 1] }
    return [
      "client_footprint_bytes": info.phys_footprint,
      "client_peak_bytes": UInt64(max(0, info.ledger_phys_footprint_peak)),
      "neural_footprint_bytes": UInt64(max(0, info.ledger_tag_neural_footprint)),
      "neural_footprint_compressed_bytes": UInt64(
        max(0, info.ledger_tag_neural_footprint_compressed)),
      "neural_nofootprint_bytes": UInt64(max(0, info.ledger_tag_neural_nofootprint)),
      "neural_nofootprint_total_bytes": UInt64(max(0, info.ledger_tag_neural_nofootprint_total)),
      "neural_nofootprint_peak_bytes": UInt64(max(0, info.ledger_tag_neural_nofootprint_peak)),
      "available_app_bytes": UInt64(os_proc_available_memory()),
    ]
  }
  static func vmInfo() -> task_vm_info_data_t? {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(
      MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
    let result = withUnsafeMutablePointer(to: &info) { pointer in
      pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
        task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
      }
    }
    return result == KERN_SUCCESS ? info : nil
  }
}

// Explicit deployment aid: replaces one validated Nemotron English directory.
// It cannot receive a destination path or replace the App Group root.
extension DeviceBenchmark {
  static func installNemotronPreview(source name: String) throws -> String {
    guard !name.isEmpty, !name.contains("/"), name != ".", name != "..",
      let group = FileManager.default.containerURL(
        forSecurityApplicationGroupIdentifier: "group.zeropascals.Models")
    else {
      throw STTError.invalidBundle("Invalid preview installation source or unavailable group")
    }
    let source = URL.documentsDirectory.appendingPathComponent(name)
    let bundle = try NemotronModelBundle(directory: source)
    guard bundle.repository == "nvidia/nemotron-speech-streaming-en-0.6b",
      bundle.supportsLowLatencyPreview, bundle.usesANEDecoder
    else {
      throw STTError.invalidBundle("Expected qualified dual-mode English bundle")
    }
    let client = SHA256.hash(data: Data("zeropascals.Lexeme".utf8)).map {
      String(format: "%02x", $0)
    }.joined()
    let parent = group.appendingPathComponent(
      "Library/Application Support/SharedModels/v1/Clients/\(client)/SpeechModels/NemotronCoreAI")
    let target = parent.appendingPathComponent("nemotronEnglish")
    let staging = parent.appendingPathComponent(".nemotron-preview-\(UUID().uuidString)")
    let manager = FileManager.default
    try manager.createDirectory(at: parent, withIntermediateDirectories: true)
    defer { try? manager.removeItem(at: staging) }
    try manager.copyItem(at: source, to: staging)
    _ = try NemotronModelBundle(directory: staging)
    func hashes(_ original: URL) throws -> [String: String] {
      let directory = original.resolvingSymlinksInPath().standardizedFileURL
      guard
        let files = manager.enumerator(
          at: directory, includingPropertiesForKeys: [.isRegularFileKey])
      else {
        throw STTError.invalidBundle("Cannot enumerate staged bundle")
      }
      var result: [String: String] = [:]
      for case let file as URL in files {
        guard try file.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true else {
          continue
        }
        let handle = try FileHandle(forReadingFrom: file)
        defer { try? handle.close() }
        var hash = SHA256()
        while true {
          let data = try autoreleasepool { try handle.read(upToCount: 1_048_576) ?? Data() }
          if data.isEmpty { break }
          hash.update(data: data)
        }
        result[
          String(
            file.resolvingSymlinksInPath().standardizedFileURL.path.dropFirst(
              directory.path.count + 1))] = hash.finalize().map { String(format: "%02x", $0) }
          .joined()
      }
      return result
    }
    let verified = try hashes(source)
    let copied = try hashes(staging)
    guard !verified.isEmpty, copied == verified else {
      try write(
        ["source": verified, "staged": copied],
        to: URL.documentsDirectory.appendingPathComponent("preview-install-mismatch.json"))
      throw STTError.invalidBundle("Staged model hash mismatch; existing weights preserved")
    }
    if manager.fileExists(atPath: target.path) {
      _ = try manager.replaceItemAt(target, withItemAt: staging)
    } else {
      try manager.moveItem(at: staging, to: target)
    }
    try write(
      [
        "complete": true, "installed_relative_path": "NemotronCoreAI/nemotronEnglish",
        "verified_files": verified,
        "scope": "Only the Nemotron English model directory was replaced.",
      ],
      to: URL.documentsDirectory.appendingPathComponent(
        option("--output") ?? "preview-install.json"))
    print("Installed verified dual-mode Nemotron English; other models preserved.")
    return "Nemotron English updated. Other models preserved."
  }
}

#if os(watchOS)
  /// Developer-only installation into a dedicated namespace. No existing app's
  /// models or specialization caches are deleted.
  private enum WatchModelSeeder {
    static func installPolicies(source name: String, ultra: String?) throws -> [String: Any] {
      func component(_ value: String) throws {
        guard !value.isEmpty, value != ".", value != "..", !value.contains("/"),
          !value.contains("\\")
        else {
          throw STTError.invalidBundle("Invalid developer bundle name")
        }
      }
      try component(name)
      guard
        let group = FileManager.default.containerURL(
          forSecurityApplicationGroupIdentifier: "group.zeropascals.Models")
      else {
        throw CocoaError(.fileWriteNoPermission)
      }
      let manager = FileManager.default
      let root = group.appendingPathComponent("CoreMLWatch/Models", isDirectory: true)
      let source = URL.documentsDirectory.appendingPathComponent(name, isDirectory: true)
      if let ultra {
        try component(ultra)
        let target = root.appendingPathComponent("parakeet-ultra-watch", isDirectory: true)
        if !manager.fileExists(atPath: target.path) {
          let candidate = URL.documentsDirectory.appendingPathComponent(ultra, isDirectory: true)
          let metadata = try object(candidate.appendingPathComponent("metadata.json"))
          guard metadata["repository"] as? String == "moondream/parakeet-ultra" else {
            throw STTError.invalidBundle("Expected qualified Ultra source")
          }
          let staging = root.appendingPathComponent(".ultra-install-" + UUID().uuidString)
          defer { try? manager.removeItem(at: staging) }
          try manager.copyItem(at: candidate, to: staging)
          try manager.moveItem(at: staging, to: target)
        }
      }
      let backup = URL.documentsDirectory.appendingPathComponent(
        "watch-policy-backup-" + UUID().uuidString)
      try manager.createDirectory(at: backup, withIntermediateDirectories: true)
      var before: [String: Any] = [:]
      var after: [String: Any] = [:]
      var models = ["nemotron-streaming-watch", "diarization-fast32-watch"]
      if manager.fileExists(atPath: root.appendingPathComponent("parakeet-ultra-watch").path) {
        models.append("parakeet-ultra-watch")
      }
      for model in models {
        let target = root.appendingPathComponent(model)
        let incoming = source.appendingPathComponent(model)
        let runtime = try object(incoming.appendingPathComponent("runtime.json"))
        let loading = try object(incoming.appendingPathComponent("loading.json"))
        let original = try object(target.appendingPathComponent("runtime.json"))
        var expected = original
        expected["specialization_strategy"] = "default"
        guard NSDictionary(dictionary: expected).isEqual(to: runtime),
          loading["specialization_strategy"] as? String == "default",
          let seconds = loading["cold_load_seconds"] as? [String: Double],
          seconds.values.allSatisfy({ $0.isFinite && $0 > 0 }),
          let graphs = try object(target.appendingPathComponent("metadata.json"))["graphs"]
            as? [String],
          graphs.allSatisfy({
            seconds[URL(fileURLWithPath: $0).deletingPathExtension().lastPathComponent] != nil
          })
        else {
          throw STTError.invalidBundle(
            "Policy update changes more than the qualified specialization strategy")
        }
        before[model] = original
        for file in ["runtime.json", "loading.json"] {
          let old = target.appendingPathComponent(file)
          if manager.fileExists(atPath: old.path) {
            try manager.copyItem(at: old, to: backup.appendingPathComponent(model + "-" + file))
          }
          try Data(contentsOf: incoming.appendingPathComponent(file)).write(
            to: old, options: .atomic)
        }
        after[model] = runtime
      }
      return [
        "before": before, "after": after, "backup": backup.lastPathComponent,
        "changed_files_only": ["runtime.json", "loading.json"],
      ]
    }

    private static func object(_ url: URL) throws -> [String: Any] {
      guard
        let value = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any]
      else {
        throw STTError.invalidBundle("Invalid policy metadata")
      }
      return value
    }

    static func seed(onProgress: @escaping @Sendable (String) async -> Void) async throws {
      guard
        let group = FileManager.default.containerURL(
          forSecurityApplicationGroupIdentifier: "group.zeropascals.Models")
      else {
        throw CocoaError(.fileWriteNoPermission)
      }
      let destination = group.appendingPathComponent("CoreMLWatch/Models", isDirectory: true)
      try FileManager.default.createDirectory(at: destination, withIntermediateDirectories: true)
      let models = [
        ("watch-nemotron-streaming-20261005", "nemotron-streaming-watch"),
        ("watch-diarization-20261005", "diarization-fast32-watch"),
        ("watch-parakeet-v2-20261005", "parakeet-v2-watch"),
      ]
      for (sourceName, name) in models {
        await onProgress("Installing \(name)")
        let source = URL.documentsDirectory.appendingPathComponent(sourceName, isDirectory: true)
        let target = destination.appendingPathComponent(name, isDirectory: true)
        guard
          FileManager.default.fileExists(
            atPath: source.appendingPathComponent("metadata.json").path)
        else {
          throw CocoaError(.fileReadNoSuchFile)
        }
        // This task only seeds new directories. An existing installation
        // needs an explicit model update rather than broad cache removal.
        if FileManager.default.fileExists(atPath: target.path) { continue }
        let staging = destination.appendingPathComponent(
          ".install-" + UUID().uuidString, isDirectory: true)
        do {
          try FileManager.default.copyItem(at: source, to: staging)
          try FileManager.default.moveItem(at: staging, to: target)
        } catch {
          try? FileManager.default.removeItem(at: staging)
          throw error
        }
      }
    }
  }
#endif

extension DeviceBenchmark {
  /// Developer fixture installation only. Never replaces or clears an
  /// existing model directory, or touches another model's cache.
  static func installMFA(source name: String) throws -> String {
    guard !name.isEmpty, !name.contains("/"), !name.contains("\\"), name != ".", name != "..",
      let group = FileManager.default.containerURL(
        forSecurityApplicationGroupIdentifier: "group.zeropascals.Models")
    else {
      throw STTError.invalidBundle("Invalid MFA installation source or unavailable group")
    }
    let source = URL.documentsDirectory.appendingPathComponent(name, isDirectory: true)
    _ = try MFAForcedAlignerBundle(directory: source)
    #if os(watchOS)
      let target = group.appendingPathComponent(
        "CoreMLWatch/Models/mfa-english-watch", isDirectory: true)
    #else
      let client = SHA256.hash(data: Data("zeropascals.Lexeme".utf8)).map {
        String(format: "%02x", $0)
      }.joined()
      let target = group.appendingPathComponent(
        "Library/Application Support/SharedModels/v1/Clients/\(client)/SpeechModels/MFAEnglish",
        isDirectory: true)
    #endif
    let manager = FileManager.default
    if manager.fileExists(atPath: target.path) {
      _ = try MFAForcedAlignerBundle(directory: target)
      return "English MFA already installed. Existing models preserved."
    }
    let parent = target.deletingLastPathComponent()
    try manager.createDirectory(at: parent, withIntermediateDirectories: true)
    let staging = parent.appendingPathComponent(
      ".mfa-install-\(UUID().uuidString)", isDirectory: true)
    defer { try? manager.removeItem(at: staging) }
    try manager.copyItem(at: source, to: staging)
    _ = try MFAForcedAlignerBundle(directory: staging)
    try manager.moveItem(at: staging, to: target)
    return "English MFA installed. Other models preserved."
  }

  private struct MFAInput: Decodable {
    struct Word: Decodable {
      let text: String
      let start: Double
      let end: Double
    }
    let id: String
    let audio: String
    let text: String
    let gold: [Word]?
  }

  static func runMFA(progress: @escaping @Sendable (String) async -> Void) async throws -> String {
    guard let model = option("--mfa-model"), let corpus = option("--mfa-corpus") else {
      throw STTError.invalidBundle("MFA benchmark needs --mfa-model DIR --mfa-corpus JSON")
    }
    let directory = URL.documentsDirectory.appendingPathComponent(model)
    let inputs = try JSONDecoder().decode(
      [MFAInput].self,
      from: Data(contentsOf: URL.documentsDirectory.appendingPathComponent(corpus)))
    let output = URL.documentsDirectory.appendingPathComponent(option("--output") ?? "mfa.json")
    let memory = Mutex<[String: UInt64]>([:])
    let sampler = Task.detached {
      while !Task.isCancelled {
        let snapshot = memorySnapshot()
        memory.withLock { peak in
          for (key, value) in snapshot where key != "available_app_bytes" {
            peak[key] = max(peak[key, default: 0], value)
          }
        }
        try? await Task.sleep(for: .milliseconds(20))
      }
    }
    defer { sampler.cancel() }
    let begin = ProcessInfo.processInfo.systemUptime
    let thermalStart = ProcessInfo.processInfo.thermalState.rawValue
    let bundle = try MFAForcedAlignerBundle(directory: directory)
    let aligner = MFAForcedAligner(bundle: bundle)
    await progress("Loading MFA acoustic model and dictionary")
    let loadStart = ProcessInfo.processInfo.systemUptime
    try await aligner.prepare()
    let load = ProcessInfo.processInfo.systemUptime - loadStart
    let loadMemory = memorySnapshot()
    if arguments.contains("--mfa-watch-live") {
      guard
        let group = FileManager.default.containerURL(
          forSecurityApplicationGroupIdentifier: "group.zeropascals.Models")
      else {
        throw STTError.invalidBundle("Watch speech shared storage is unavailable")
      }
      let root = group.appendingPathComponent("CoreMLWatch/Models")
      let streaming = try CoreMLNemotronStreamingTranscriber(
        directory: root.appendingPathComponent("nemotron-streaming-watch"), wordTimings: .requested)
      let diarizer = try CoreMLNemotronDiarizer(
        directory: root.appendingPathComponent("diarization-fast32-watch"))
      await progress("Loading live speech and speaker models")
      try await streaming.prepare()
      try await diarizer.prepare()
      var rows: [[String: Any]] = []
      for input in inputs {
        try await streaming.reset()
        try await diarizer.reset()
        let liveAligner = try STTLiveWordAligner(aligner: aligner)
        let reader = try STTAudioFileReader(
          url: URL.documentsDirectory.appendingPathComponent(input.audio))
        var pcm: [Float] = []
        while let part = try reader.read() { pcm += part }
        var offset = 0
        var native: [STTWordTiming] = []
        var words: [STTWordTiming] = []
        var asrTimes: [Double] = []
        var alignmentTimes: [Double] = []
        var diarizationTimes: [Double] = []
        while offset < pcm.count {
          let end = min(pcm.count, offset + 17920)
          let part = try STTMono16kPCM(samples: Array(pcm[offset..<end]))
          try await liveAligner.append(pcm: part)
          let start = ProcessInfo.processInfo.systemUptime
          let update = try await streaming.process(pcm: part)
          asrTimes.append(ProcessInfo.processInfo.systemUptime - start)
          native = update.wordTimings ?? []
          let alignmentStart = ProcessInfo.processInfo.systemUptime
          words = try await liveAligner.align(words: native)
          alignmentTimes.append(ProcessInfo.processInfo.systemUptime - alignmentStart)
          let diarizationStart = ProcessInfo.processInfo.systemUptime
          _ = try await diarizer.process(pcm: part)
          diarizationTimes.append(ProcessInfo.processInfo.systemUptime - diarizationStart)
          offset = end
        }
        native = try await streaming.finish().wordTimings ?? []
        words = try await liveAligner.align(words: native)
        rows.append([
          "id": input.id, "audio_seconds": Double(pcm.count) / 16000,
          "asr_seconds": asrTimes, "alignment_seconds": alignmentTimes,
          "diarization_seconds": diarizationTimes,
          "native": native.map {
            ["text": $0.text, "start": $0.startSeconds, "end": $0.endSeconds]
          },
          "words": words.map { ["text": $0.text, "start": $0.startSeconds, "end": $0.endSeconds] },
        ])
        await progress("Live alignment: " + input.id)
      }
      try await streaming.unload()
      try await diarizer.unload()
      await aligner.unload()
      let report: [String: Any] = [
        "complete": true, "live": rows, "load_seconds": load,
        "peak_memory": memory.withLock { $0 },
        "lifecycle": lifecycleReport(from: begin, to: ProcessInfo.processInfo.systemUptime),
      ]
      try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
        .write(to: output, options: .atomic)
      return "Live MFA complete"
    }
    let runs = Int(option("--runs") ?? "3") ?? 3
    guard (1...10).contains(runs) else { throw STTError.invalidBundle("Invalid MFA run count") }
    var rows: [[String: Any]] = []
    var live: [[String: Any]] = []
    for input in inputs {
      let reader = try STTAudioFileReader(
        url: URL.documentsDirectory.appendingPathComponent(input.audio))
      var pcm: [Float] = []
      while let part = try reader.read() { pcm += part }
      let duration = Double(pcm.count) / 16000
      await progress("Aligning " + input.id)
      var times: [Double] = []
      var words: [STTWordTiming] = []
      for _ in 0..<runs {
        let start = ProcessInfo.processInfo.systemUptime
        words = try await aligner.wordTimings(pcm: try STTMono16kPCM(samples: pcm), transcript: input.text)
        times.append(ProcessInfo.processInfo.systemUptime - start)
      }
      rows.append([
        "id": input.id, "audio_seconds": duration, "seconds": times,
        "words": words.map { ["text": $0.text, "start": $0.startSeconds, "end": $0.endSeconds] },
      ])
      if arguments.contains("--mfa-live-control"), let gold = input.gold {
        var cutoff = 1.12
        while cutoff < duration {
          let selected = gold.filter { $0.end <= cutoff - 0.1 && $0.start >= max(0, cutoff - 8) }
          if let first = selected.first {
            let startSample = max(0, Int((first.start - 0.25) * 16000))
            let endSample = min(pcm.count, Int(cutoff * 16000))
            let start = ProcessInfo.processInfo.systemUptime
            let aligned = try await aligner.wordTimings(
              pcm: try STTMono16kPCM(samples: Array(pcm[startSample..<endSample])),
              transcript: selected.map(\.text).joined(separator: " "))
            live.append([
              "id": input.id, "cutoff": cutoff,
              "seconds": ProcessInfo.processInfo.systemUptime - start,
              "window_seconds": Double(endSample - startSample) / 16000,
              "words": aligned.map {
                [
                  "text": $0.text, "start": Double(startSample) / 16000 + $0.startSeconds,
                  "end": Double(startSample) / 16000 + $0.endSeconds,
                ]
              },
            ])
          }
          cutoff += 1.12
        }
      }
    }
    await aligner.unload()
    let end = ProcessInfo.processInfo.systemUptime
    let report: [String: Any] = [
      "complete": true, "backend": "MFA native CPU/Accelerate",
      "model_version": bundle.version, "load_seconds": load, "load_memory": loadMemory,
      "peak_memory": memory.withLock { $0 }, "lifecycle": lifecycleReport(from: begin, to: end),
      "thermal_start": thermalStart, "thermal_end": ProcessInfo.processInfo.thermalState.rawValue,
      "clips": rows, "live_controls": live,
    ]
    try write(report, to: output)
    return "MFA alignment benchmark complete."
  }
}
