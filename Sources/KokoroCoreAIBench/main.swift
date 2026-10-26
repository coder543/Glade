import AVFoundation
import Darwin
import Foundation
import Glade
import Synchronization

@main struct KokoroBenchmark {
  static func main() async {
    await run()
    await GladeDiagnostics.flushLogs()
  }
  static func run() async {
    do {
      let args = CommandLine.arguments
      func option(_ key: String) -> String? {
        guard let index = args.firstIndex(of: key), index + 1 < args.count else { return nil }
        return args[index + 1]
      }
      guard let path = option("--model"), let outputPath = option("--output") else {
        throw KokoroError.invalidBundle(
          "kokoro-coreai-bench --model DIR --output JSON [--phonemes IPA] [--runs 5] [--device automatic|gpu|cpu] [--fixture]"
        )
      }
      let directory = URL(filePath: path)
      let reference: [String: Any]?
      if option("--phonemes") == nil || args.contains("--fixture") {
        reference =
          try JSONSerialization.jsonObject(
            with: Data(contentsOf: directory.appendingPathComponent("reference.json")))
          as? [String: Any]
      } else {
        reference = nil
      }
      guard let phonemes = option("--phonemes") ?? reference?["phonemes"] as? String else {
        throw KokoroError.invalidBundle("provide phonemes or a reference fixture")
      }
      let voice = option("--voice") ?? "af_heart"
      let speed = Float(option("--speed") ?? "1") ?? 1
      let runs = max(1, Int(option("--runs") ?? "5") ?? 5)
      let cpuTimings = Mutex<[String: [Double]]>([:])
      let diagnostics = Mutex<[String: [Float]]>([:])
      let policyName = option("--device") ?? "automatic"
      guard let policy = KokoroSynthesizer.ComputePolicy(rawValue: policyName) else {
        throw KokoroError.invalidBundle("unknown compute policy \(policyName)")
      }
      var diagnosticCallback: (@Sendable (String, [Float]) throws -> Void)?
      if args.contains("--fixture") || option("--save-diagnostics") != nil {
        diagnosticCallback = { name, values in diagnostics.withLock { $0[name] = values } }
      }
      let peakMemory = Mutex<[String: UInt64]>([:])
      let sampler = Task.detached {
        while !Task.isCancelled {
          let sample = memory()
          peakMemory.withLock { peaks in
            for (key, value) in sample { peaks[key] = max(peaks[key, default: 0], value) }
          }
          try? await Task.sleep(for: .milliseconds(20))
        }
      }
      defer { sampler.cancel() }
      let metadata =
        try JSONSerialization.jsonObject(
          with: Data(contentsOf: directory.appendingPathComponent("metadata.json")))
        as? [String: Any]
      let isParadee = metadata?["model_family"] as? String == "paradee"
      if args.contains("--clear-caches") { try STTModelCache.deleteEntries(in: directory) }
      let begin = ProcessInfo.processInfo.systemUptime
      let verbose = args.contains("--verbose-stages")
      let stageTiming: @Sendable (String, Double) -> Void = { name, seconds in
        cpuTimings.withLock { $0[name, default: []].append(seconds) }
        if verbose { FileHandle.standardOutput.write(Data("Finished \(name): \(seconds)s\n".utf8)) }
      }
      let synth: TTSRuntime
      let stagePreferences: [String: String]
      let batchSize: Int
      if isParadee {
        let bundle = try ParadeeModelBundle(directory: directory)
        synth = .paradee(
          try ParadeeSynthesizer(
            bundle: bundle, computePolicy: policy, stageTiming: stageTiming,
            diagnosticOutput: diagnosticCallback))
        stagePreferences = bundle.computeUnits
        batchSize = 1
      } else {
        let bundle = try KokoroModelBundle(directory: directory)
        synth = .kokoro(
          try KokoroSynthesizer(
            bundle: bundle, computePolicy: policy, stageTiming: stageTiming,
            diagnosticOutput: diagnosticCallback))
        stagePreferences = bundle.computeUnits
        batchSize = bundle.vocoderBatchCapacity
      }
      try await synth.prepare()
      let prepare = ProcessInfo.processInfo.systemUptime - begin
      let preparationStages = cpuTimings.withLock {
        $0.filter { $0.key.hasPrefix("prepare_") }.mapValues { median($0) }
      }
      print("Prepared \(synth.name) in \(prepare) seconds")
      if let plan = option("--chunks") {
        try await KokoroLongForm.run(
          synth: synth, planURL: URL(filePath: plan), output: URL(filePath: outputPath),
          preparation: prepare, batchSize: batchSize, chunkSet: option("--chunk-set") ?? "chunks",
          beginMeasurement: { cpuTimings.withLock { $0.removeAll() } },
          stageTimings: { cpuTimings.withLock { $0.mapValues { $0.reduce(0, +) } } },
          memory: { peakMemory.withLock { $0 } })
        try await synth.unload()
        return
      }
      let gaussian =
        args.contains("--fixture")
        ? try floats(directory.appendingPathComponent("fixture/gaussian.f32")) : nil
      let teacherDurations =
        args.contains("--fixture")
        ? try Data(contentsOf: directory.appendingPathComponent("fixture/durations.i32"))
          .withUnsafeBytes { $0.bindMemory(to: Int32.self).map(Int.init) } : nil
      var result = try await synth.synthesize(
        phonemes: phonemes, voice: voice, speed: speed, gaussianNoise: gaussian,
        tokenDurations: teacherDurations)
      if let ready = option("--ready-file") { try Data().write(to: URL(filePath: ready)) }
      if let release = option("--release-file") {
        while !FileManager.default.fileExists(atPath: release) {
          try await Task.sleep(for: .milliseconds(50))
        }
      }
      cpuTimings.withLock { $0.removeAll() }
      var times: [Double] = []
      for _ in 0..<runs {
        let start = ProcessInfo.processInfo.systemUptime
        result = try await synth.synthesize(
          phonemes: phonemes, voice: voice, speed: speed, gaussianNoise: gaussian,
          tokenDurations: teacherDurations)
        times.append(ProcessInfo.processInfo.systemUptime - start)
      }
      let stages = cpuTimings.withLock { $0.mapValues { median($0) } }
      var errors: [String: Double] = [:]
      if args.contains("--fixture") {
        for (name, value) in diagnostics.withLock({ $0 }) {
          let file = !isParadee && name == "text_lstm" ? "text" : name
          var expected = try floats(directory.appendingPathComponent("fixture/\(file).f32"))
          if ["bert", "text_lstm", "cnn", "asr_tokens"].contains(name)
            && !(isParadee && name == "text_lstm")
          {
            let channels = isParadee ? (name == "asr_tokens" ? 512 : 192) : 512
            let count = expected.count / channels
            var transposed = [Float](repeating: 0, count: expected.count)
            for c in 0..<channels {
              for t in 0..<count { transposed[t * channels + c] = expected[c * count + t] }
            }
            expected = transposed
          }
          if value.count == expected.count {
            errors[name] = relative(value, expected)
          }
        }
      }
      if let path = option("--save-diagnostics") {
        let target = URL(filePath: path)
        try FileManager.default.createDirectory(at: target, withIntermediateDirectories: true)
        for (name, values) in diagnostics.withLock({ $0 }) {
          try values.withUnsafeBytes {
            try Data($0).write(to: target.appendingPathComponent(name + ".f32"))
          }
        }
      }
      let waveformURL = URL(filePath: option("--wav") ?? outputPath + ".wav")
      try writeWave(result.pcm, to: waveformURL)
      let report: [String: Any] = [
        "preparation_seconds": prepare, "seconds": times,
        "preparation_stages": preparationStages,
        "public_cache_cleared": args.contains("--clear-caches"),
        "median_seconds": median(times), "audio_seconds": result.audioSeconds,
        "rtfx": result.audioSeconds / median(times),
        "voice": voice, "phonemes": phonemes, "token_durations": result.tokenDurations,
        "stages": stages,
        "relative_rms": errors, "memory": memory(),
        "sampled_peak_memory": peakMemory.withLock { $0 },
        "waveform": waveformURL.path, "teacher_durations": teacherDurations != nil,
        "device_preference": option("--device") ?? "automatic",
        "stage_preferences": stagePreferences, "model_family": isParadee ? "paradee" : "kokoro",
      ]
      try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
        .write(to: URL(filePath: outputPath), options: .atomic)
      print(
        "\(result.audioSeconds) s audio in \(median(times)) s: \(result.audioSeconds/median(times))×"
      )
      print("Stages: \(stages)")
      print("Errors: \(errors)")
      if let measured = option("--measurement-finished-file") {
        try Data().write(to: URL(filePath: measured), options: .atomic)
      }
      if let finished = option("--trace-finished-file") {
        let deadline = ProcessInfo.processInfo.systemUptime + 300
        while !FileManager.default.fileExists(atPath: finished) {
          try Task.checkCancellation()
          guard ProcessInfo.processInfo.systemUptime < deadline else {
            throw KokoroError.invalidBundle("Trace driver did not release the benchmark")
          }
          try await Task.sleep(for: .milliseconds(50))
        }
      }
      try await synth.unload()
    } catch {
      await GladeDiagnostics.flushLogs()
      FileHandle.standardError.write(Data("\(error)\n".utf8))
      exit(1)
    }
  }
  static func floats(_ url: URL) throws -> [Float] {
    let data = try Data(contentsOf: url)
    return data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
  }
  static func median(_ values: [Double]) -> Double { values.sorted()[values.count / 2] }
  static func relative(_ a: [Float], _ b: [Float]) -> Double {
    let error = zip(a, b).reduce(0.0) { $0 + pow(Double($1.0) - Double($1.1), 2) }
    let power = b.reduce(0.0) { $0 + Double($1) * Double($1) }
    return sqrt(error / max(power, 1e-20))
  }
  static func writeWave(_ pcm: [Float], to url: URL) throws {
    let format = AVAudioFormat(standardFormatWithSampleRate: 24000, channels: 1)!
    let file = try AVAudioFile(forWriting: url, settings: format.settings)
    try writeBuffer(pcm, to: file, format: format)
  }
  static func writeBuffer(_ pcm: [Float], to file: AVAudioFile, format: AVAudioFormat) throws {
    let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(pcm.count))!
    buffer.frameLength = buffer.frameCapacity
    pcm.withUnsafeBufferPointer {
      buffer.floatChannelData![0].update(from: $0.baseAddress!, count: pcm.count)
    }
    try file.write(from: buffer)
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
    return [
      "phys_footprint_bytes": info.phys_footprint, "resident_bytes": info.resident_size,
      "neural_nofootprint_bytes": UInt64(max(0, info.ledger_tag_neural_nofootprint_total)),
      "phys_footprint_plus_neural_bytes": info.phys_footprint
        + UInt64(max(0, info.ledger_tag_neural_nofootprint_total)),
    ]
  }
}
