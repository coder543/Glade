import AVFoundation
import Darwin
import Foundation
import Glade
import GladeMOSS
import MLX
import Synchronization

@main struct Benchmark {
  private static func memory() -> [String: UInt64] {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(
      MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
    let status = withUnsafeMutablePointer(to: &info) { pointer in
      pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
        task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
      }
    }
    guard status == KERN_SUCCESS else { return [:] }
    let neural = UInt64(max(0, info.ledger_tag_neural_nofootprint_total))
    return [
      "resident_bytes": info.resident_size, "physical_footprint_bytes": info.phys_footprint,
      "neural_nofootprint_bytes": neural, "accounted_footprint_bytes": info.phys_footprint + neural,
      "mlx_active_bytes": UInt64(Memory.activeMemory),
      "mlx_cached_bytes": UInt64(Memory.cacheMemory),
    ]
  }
  private actor AudioCollector {
    var pcm: [Float] = [], packets: [Double] = []
    func append(_ audio: TTSAudio) throws {
      guard audio.sampleRate == 48000, audio.channels == 2,
        audio.pcm.count.isMultiple(of: 2), audio.pcm.allSatisfy(\.isFinite)
      else {
        throw TTSError.invalidRequest("Invalid Local stereo packet")
      }
      pcm += audio.pcm
      packets.append(audio.audioSeconds)
    }
    var audio: TTSAudio { get throws { try TTSAudio(pcm: pcm, sampleRate: 48000, channels: 2) } }
  }
  static func main() async throws {
    do {
      try await run()
      await GladeDiagnostics.flushLogs()
    } catch {
      await GladeDiagnostics.flushLogs()
      throw error
    }
  }
  static func run() async throws {
    let arguments = Array(CommandLine.arguments.dropFirst())
    func option(_ name: String) -> String? {
      guard let index = arguments.firstIndex(of: name), index + 1 < arguments.count else {
        return nil
      }
      return arguments[index + 1]
    }
    guard let root = option("--model"), let destination = option("--output") else {
      throw TTSError.invalidRequest(
        "Usage: moss-local-bench --model BUNDLE --output DIRECTORY [--text TEXT] [--fixture DIRECTORY] [--codes FILE]"
      )
    }
    let directory = URL(filePath: root)
    let output = URL(filePath: destination)
    try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
    Memory.cacheLimit = 128 * 1024 * 1024
    let peaks = Mutex<[String: UInt64]>([:])
    let sampler = Task.detached {
      while !Task.isCancelled {
        peaks.withLock { result in
          for (key, value) in memory() { result[key] = max(result[key, default: 0], value) }
        }
        try? await Task.sleep(for: .milliseconds(20))
      }
    }
    defer { sampler.cancel() }
    let compute: MOSSCodecComputePolicy?
    if let raw = option("--codec-device") {
      guard let selected = MOSSCodecComputePolicy(rawValue: raw) else {
        throw TTSError.invalidRequest("Codec device must be ane, gpu or cpu")
      }
      compute = selected
    } else {
      compute = nil
    }
    if let fixture = option("--voice-fixture"), let encoder = option("--voice-encoder") {
      let report = try MOSSLocalDiagnostics.checkVoice(
        encoder: URL(filePath: encoder), codec: directory.appending(path: "codec"),
        fixture: URL(filePath: fixture))
      try JSONEncoder().encode(report).write(to: output.appending(path: "voice-numerics.json"))
      print(report)
      return
    }
    if let fixture = option("--fixture") {
      let report = try MOSSLocalDiagnostics.check(
        directory: directory, fixture: URL(filePath: fixture))
      try JSONEncoder().encode(report).write(to: output.appending(path: "numerics.json"))
      print(report)
      return
    }
    let audio: TTSAudio
    let prep: Double
    let elapsed: Double
    var extra: [String: Any] = [:]
    var placements: [[String: String]] = []
    func currentPlacements() -> [[String: String]] {
      STTModelCache.loadedPlacements(in: directory).map {
        [
          "asset": $0.asset.lastPathComponent, "status": $0.placement.status.rawValue,
          "detail": $0.placement.detail,
        ]
      }
    }
    func waitForCapture() async throws {
      if let path = option("--ready-file") { try Data().write(to: URL(filePath: path)) }
      if let path = option("--run-gate") {
        while !FileManager.default.fileExists(atPath: path) {
          try Task.checkCancellation()
          try await Task.sleep(for: .milliseconds(50))
        }
      }
    }
    if let file = option("--codes") {
      let arrays = try loadArrays(url: URL(filePath: file))
      let codes = arrays["codes"]!.transposed(1, 2, 0).asType(.int32).asArray(Int32.self)
      let capture = option("--diagnostics").map { URL(filePath: $0) }
      if let capture {
        try FileManager.default.createDirectory(at: capture, withIntermediateDirectories: true)
      }
      let observer: (@Sendable (String, [Float]) throws -> Void)?
      if let capture {
        observer = { name, values in
          try values.withUnsafeBytes {
            try Data($0).write(to: capture.appending(path: name + ".f32"))
          }
        }
      } else {
        observer = nil
      }
      let decoder = try MOSSAudioDecoder(
        directory: directory.appending(path: "codec"), residency: .resident, computePolicy: compute,
        diagnosticOutput: observer)
      var start = ProcessInfo.processInfo.systemUptime
      try await decoder.prepare()
      prep = ProcessInfo.processInfo.systemUptime - start
      print("Prepared codec", prep)
      fflush(stdout)
      try await waitForCapture()
      guard let runs = Int(option("--runs") ?? "1"), (1...10).contains(runs) else {
        throw TTSError.invalidRequest("Runs must be between 1 and 10")
      }
      if arguments.contains("--warmup") { _ = try await decoder.decode(codes: codes) }
      var samples: [(seconds: Double, audio: TTSAudio)] = []
      for _ in 0..<runs {
        start = ProcessInfo.processInfo.systemUptime
        let output = try TTSAudio(
          pcm: try await decoder.decode(codes: codes), sampleRate: 48000, channels: 2)
        samples.append((ProcessInfo.processInfo.systemUptime - start, output))
      }
      let selected = samples.sorted { $0.seconds < $1.seconds }[runs / 2]
      audio = selected.audio
      elapsed = selected.seconds
      extra["run_seconds"] = samples.map(\.seconds)
      placements = currentPlacements()
      try await decoder.unload()
    } else {
      let texts =
        try option("--texts-json").map {
          try JSONDecoder().decode([String].self, from: Data(contentsOf: URL(filePath: $0)))
        }
        ?? [
          option("--text")
            ?? "Sunlight pours through the trees. A gentle breeze moves across the clearing. Welcome to Glade."
        ]
      let resident = arguments.contains("--resident")
      let synthesizer = try MOSSLocalSynthesizer(
        bundle: MOSSLocalModelBundle(
          languageDirectory: directory.appending(path: "language"),
          codecDirectory: directory.appending(path: "codec")),
        maximumBatchSize: Int(option("--batch-size") ?? "1") ?? 1,
        weightResidency: resident ? .resident : .releaseForCodec, codecComputePolicy: compute)
      let collector = AudioCollector()
      let session = TTSSynthesisSession(synthesizer)
      var start = ProcessInfo.processInfo.systemUptime
      try await synthesizer.prepare()
      prep = ProcessInfo.processInfo.systemUptime - start
      print("Prepared", prep)
      fflush(stdout)
      try await waitForCapture()
      start = ProcessInfo.processInfo.systemUptime
      let requests = texts.map { TTSRequest(.text($0), language: option("--language").flatMap(GladeLanguage.init(identifier:))) }
      let execution: TTSExecutionPolicy =
        resident
        ? .overlapped
        : .phased(minimumAudioSeconds: Double(option("--phase-seconds") ?? "10.24") ?? 10.24)
      if arguments.contains("--warmup") {
        _ = try await session.offline(requests, execution: execution) { _ in }
        start = ProcessInfo.processInfo.systemUptime
      }
      let metrics: TTSRunMetrics
      if arguments.contains("--online") {
        let buffer = try TTSPlaybackBuffer(lowWaterSeconds: 3600, highWaterSeconds: 7200)
        metrics = try await session.online(
          requests, buffer: buffer, execution: execution,
          options: TTSOnlineOptions(
            retainedAudioSeconds: Double(option("--retained-seconds") ?? "8") ?? 8)
        ) {
          try await collector.append($0)
        }
      } else {
        metrics = try await session.offline(requests, execution: execution) {
          try await collector.append($0.audio)
        }
      }
      audio = try await collector.audio
      elapsed = ProcessInfo.processInfo.systemUptime - start
      extra = [
        "first_audio_seconds": metrics.firstAudioSeconds as Any? ?? NSNull(),
        "maximum_batch_size": await synthesizer.lastMaximumBatchSize,
        "maximum_kv_cache_bytes": await synthesizer.lastMaximumKVCacheBytes,
        "stage_seconds": await synthesizer.lastStageSeconds,
        "packet_audio_seconds": await collector.packets,
        "mlx_peak_active_bytes": Memory.peakMemory, "residency": resident ? "resident" : "phased",
        "mode": arguments.contains("--online") ? "online" : "offline",
      ]
      placements = currentPlacements()
      try await synthesizer.unload()
    }
    let format = AVAudioFormat(standardFormatWithSampleRate: 48000, channels: 2)!
    var settings = format.settings
    settings[AVLinearPCMIsNonInterleaved] = false
    let file = try AVAudioFile(forWriting: output.appending(path: "audio.wav"), settings: settings)
    let buffer = AVAudioPCMBuffer(
      pcmFormat: format, frameCapacity: AVAudioFrameCount(audio.frameCount))!
    buffer.frameLength = buffer.frameCapacity
    for channel in 0..<2 {
      for frame in 0..<audio.frameCount {
        buffer.floatChannelData![channel][frame] = audio.pcm[frame * 2 + channel]
      }
    }
    try file.write(from: buffer)
    let report: [String: Any] = extra.merging([
      "preparation_seconds": prep, "generation_seconds": elapsed,
      "audio_seconds": audio.audioSeconds, "rtfx": audio.audioSeconds / elapsed,
      "codec_compute_policy": compute?.rawValue ?? "metadata",
    ]) { _, last in last }
    try JSONSerialization.data(withJSONObject: placements, options: [.prettyPrinted, .sortedKeys])
      .write(to: output.appending(path: "placements.json"))
    let measured = report.merging(["memory_peaks": peaks.withLock { $0 }]) { _, last in last }
    try JSONSerialization.data(withJSONObject: measured, options: [.prettyPrinted, .sortedKeys])
      .write(to: output.appending(path: "result.json"))
    print(measured)
  }
}
