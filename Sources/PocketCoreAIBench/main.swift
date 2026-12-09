import AVFoundation
import Darwin
import Foundation
import Glade
import Synchronization

@main struct PocketBenchmark {
  static func main() async {
    await run()
    await GladeDiagnostics.flushLogs()
  }
  static func run() async {
    setbuf(stdout, nil)
    do {
      let args = CommandLine.arguments
      func option(_ key: String) -> String? {
        guard let i = args.firstIndex(of: key), i + 1 < args.count else { return nil }
        return args[i + 1]
      }
      guard let path = option("--model"), let output = option("--output") else {
        throw PocketError.invalidBundle(
          "pocket-coreai-bench --model DIR --output JSON [--text TEXT | --text-file FILE] [--device automatic|gpu|cpu]"
        )
      }
      let text =
        try option("--text-file").map { try String(contentsOf: URL(filePath: $0), encoding: .utf8) }
        ?? option("--text")
        ?? "Hello, this is a test of speech synthesis on the Apple Neural Engine."
      guard
        let policy = KokoroSynthesizer.ComputePolicy(rawValue: option("--device") ?? "automatic")
      else { throw PocketError.invalidBundle("unknown compute policy") }
      if args.contains("--clear-cache") { try STTModelCache.deleteEntries(in: URL(filePath: path)) }
      if args.contains("--verify-graphs") {
        try await PocketGraphProbe.run(
          directory: URL(filePath: path),
          referenceDirectory: URL(filePath: option("--reference-dir") ?? path),
          output: URL(filePath: output), policy: policy)
        return
      }
      let timings = Mutex<[String: [Double]]>([:])
      let peaks = Mutex((active: true, values: [String: UInt64]()))
      let sampler = Task.detached {
        while !Task.isCancelled {
          peaks.withLock { state in
            guard state.active else { return }
            for (key, value) in memory() {
              state.values[key] = max(state.values[key, default: 0], value)
            }
          }
          try? await Task.sleep(for: .milliseconds(20))
        }
      }
      defer { sampler.cancel() }
      let bundle = try PocketModelBundle(directory: URL(filePath: path))
      let begin = ProcessInfo.processInfo.systemUptime
      let referenceVoice = try option("--voice-reference").map {
        try TTSVoiceReference(audioURL: URL(filePath: $0))
      }
      let runtime = try PocketSynthesizer(
        bundle: bundle, computePolicy: policy,
        codecBatchSize: Int(option("--codec-batch") ?? "8") ?? 8, language: option("--language").flatMap(GladeLanguage.init(identifier:)),
        voice: option("--voice"),
        referenceVoice: referenceVoice,
        stageTiming: { name, time in timings.withLock { $0[name, default: []].append(time) } })
      try await runtime.prepare()
      let preparation = ProcessInfo.processInfo.systemUptime - begin
      let preparationMemory = peaks.withLock { $0.values }
      let selectedBundle = await runtime.bundle
      let metadata =
        try JSONSerialization.jsonObject(
          with: Data(contentsOf: selectedBundle.directory.appending(path: "metadata.json")))
        as! [String: Any]
      print("Prepared Pocket in \(preparation)s")
      _ = try await runtime.synthesize(text: "Hello world.")
      if let ready = option("--ready-file") { try Data().write(to: URL(filePath: ready)) }
      if let release = option("--release-file") {
        while !FileManager.default.fileExists(atPath: release) {
          try await Task.sleep(for: .milliseconds(50))
        }
      }
      timings.withLock { $0.removeAll() }
      var seconds = [Double]()
      var runs = [[String: Any]]()
      var inferenceMemory = [String: UInt64]()
      for index in 0..<max(1, Int(option("--runs") ?? "1") ?? 1) {
        peaks.withLock { state in
          state.values = memory()
          state.active = true
        }
        let cpuStart = cpuSeconds()
        let start = ProcessInfo.processInfo.systemUptime
        let result = try await runtime.synthesize(
          text: text, language: option("--language").flatMap(GladeLanguage.init(identifier:)), voice: option("--voice"))
        let elapsed = ProcessInfo.processInfo.systemUptime - start
        let cpuEnd = cpuSeconds()
        let runMemory = peaks.withLock { state in
          for (key, value) in memory() {
            state.values[key] = max(state.values[key, default: 0], value)
          }
          state.active = false
          return state.values
        }
        for (key, value) in runMemory {
          inferenceMemory[key] = max(inferenceMemory[key, default: 0], value)
        }
        seconds.append(elapsed)
        let waveform = output + ".run\(index + 1).wav"
        var row: [String: Any] = [
          "seconds": elapsed, "audio_seconds": result.audioSeconds,
          "rtfx": result.audioSeconds / elapsed, "latent_frames": result.latentFrames,
          "sampled_peak_memory": runMemory, "waveform": waveform,
        ]
        if let cpuStart, let cpuEnd {
          row["process_cpu_seconds"] = max(0, cpuEnd - cpuStart)
          row["mean_busy_cpu_cores"] = max(0, cpuEnd - cpuStart) / elapsed
        }
        try writeWaveform(result.pcm, to: URL(filePath: waveform))
        runs.append(row)
      }
      sampler.cancel()
      let medianIndex = seconds.indices.sorted { seconds[$0] < seconds[$1] }[seconds.count / 2]
      let median = seconds[medianIndex]
      let medianRun = runs[medianIndex]
      var report: [String: Any] = [
        "runtime": "Glade", "harness": "pocket-coreai-bench", "device_preference": policy.rawValue,
        "runs": runs, "model_metadata": metadata,
        "voice": referenceVoice?.name ?? option("--voice") ?? selectedBundle.defaultVoice,
        "language": selectedBundle.language, "seed": 42,
        "timing_scope": "warm_text_to_audio",
        "os_version": ProcessInfo.processInfo.operatingSystemVersionString,
        "text": text, "preparation_seconds": preparation, "seconds": seconds,
        "median_seconds": median,
        "audio_seconds": medianRun["audio_seconds"]!, "rtfx": medianRun["rtfx"]!,
        "latent_frames": medianRun["latent_frames"]!, "summary_run_index": medianIndex,
        "waveform_run_index": medianIndex, "waveform_audio_seconds": medianRun["audio_seconds"]!,
        "stages_seconds": timings.withLock { $0.mapValues { $0.reduce(0, +) } },
        "stage_calls": timings.withLock { $0.mapValues(\.count) },
        "sampled_peak_memory": inferenceMemory, "preparation_peak_memory": preparationMemory,
        "memory_scope":
          "Timed synthesis only; preparation measured separately; excludes WAV writing",
        "waveform": medianRun["waveform"]!,
      ]
      report["compiler_placement"] = STTModelCache.loadedPlacements(in: selectedBundle.directory)
        .map {
          loaded in
          [
            "asset": loaded.asset.lastPathComponent, "status": loaded.placement.status.rawValue,
            "detail": loaded.placement.detail, "functions": loaded.placement.functions,
          ] as [String: Any]
        }
      if let referenceVoice {
        report["reference_audio_sha256"] = try referenceVoice.audioFingerprint()
      }
      try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
        .write(to: URL(filePath: output), options: .atomic)
      print("\(medianRun["audio_seconds"]!)s audio in \(median)s: \(medianRun["rtfx"]!)x")
      if let measured = option("--measurement-finished-file") {
        try Data().write(to: URL(filePath: measured), options: .atomic)
      }
      if let finished = option("--trace-finished-file") {
        let deadline = ProcessInfo.processInfo.systemUptime + 300
        while !FileManager.default.fileExists(atPath: finished) {
          try Task.checkCancellation()
          guard ProcessInfo.processInfo.systemUptime < deadline else {
            throw PocketError.invalidBundle("Trace driver did not release the benchmark")
          }
          try await Task.sleep(for: .milliseconds(50))
        }
      }
      try await runtime.unload()
    } catch {
      await GladeDiagnostics.flushLogs()
      FileHandle.standardError.write(Data("\(error)\n".utf8))
      exit(1)
    }
  }
  static func writeWaveform(_ pcm: [Float], to url: URL) throws {
    let format = AVAudioFormat(standardFormatWithSampleRate: 24000, channels: 1)!
    let file = try AVAudioFile(forWriting: url, settings: format.settings)
    let buffer = AVAudioPCMBuffer(
      pcmFormat: format, frameCapacity: AVAudioFrameCount(pcm.count))!
    buffer.frameLength = buffer.frameCapacity
    pcm.withUnsafeBufferPointer {
      guard let samples = $0.baseAddress else { return }
      buffer.floatChannelData![0].update(from: samples, count: $0.count)
    }
    try file.write(from: buffer)
  }
  static func cpuSeconds() -> Double? {
    var usage = rusage()
    guard getrusage(RUSAGE_SELF, &usage) == 0 else { return nil }
    return Double(usage.ru_utime.tv_sec + usage.ru_stime.tv_sec)
      + Double(usage.ru_utime.tv_usec + usage.ru_stime.tv_usec) / 1_000_000
  }
  static func memory() -> [String: UInt64] {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(
      MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
    let status = withUnsafeMutablePointer(to: &info) {
      $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
        task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
      }
    }
    guard status == KERN_SUCCESS else { return [:] }
    let neural = UInt64(max(0, info.ledger_tag_neural_nofootprint_total))
    return [
      "phys_footprint_bytes": info.phys_footprint, "neural_nofootprint_bytes": neural,
      "phys_footprint_plus_neural_bytes": info.phys_footprint + neural,
    ]
  }
}
