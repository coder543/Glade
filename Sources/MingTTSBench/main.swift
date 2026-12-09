import AVFoundation
import Darwin
import Foundation
import Glade
import Synchronization

@main struct MingBenchmark {
  private struct Input: Codable {
    let text: String
    let voice, language: String?
    let seed: UInt64
    var request: TTSRequest {
      TTSRequest(.text(text), voice: voice, language: language.flatMap(GladeLanguage.init(identifier:)), seed: seed)
    }
  }
  static func main() async {
    await run()
    await GladeDiagnostics.flushLogs()
  }
  static func run() async {
    setbuf(stdout, nil)
    do {
      let args = CommandLine.arguments
      func option(_ key: String) -> String? {
        guard let index = args.firstIndex(of: key), index + 1 < args.count else { return nil }
        return args[index + 1]
      }
      guard let model = option("--model"), let output = option("--output") else {
        throw TTSError.invalidRequest(
          "ming-tts-bench --model DIR --output JSON [--text TEXT | --text-file FILE] [--language en] [--voice US_Emma] [--device ane|gpu|cpu] [--runs 3] [--verify-frontend REFERENCE_JSON] [--verify-numerics]"
        )
      }
      let directory = URL(filePath: model)
      if let reference = option("--verify-frontend") {
        let count = try MingTTSDiagnostics.verifyFrontend(
          directory: directory, reference: URL(filePath: reference))
        try write(["frontend_cases": count, "all_match": true], to: output)
        print("Ming final frontend and prompt IDs: \(count) cases passed")
        return
      }
      let text =
        try option("--text-file").map { try String(contentsOfFile: $0, encoding: .utf8) }
        ?? option("--text")
        ?? "Sunlight pours through the trees. A gentle breeze moves across the clearing. Welcome to Glade."
      guard let compute = MOSSCodecComputePolicy(rawValue: option("--device") ?? "ane"),
        let runs = Int(option("--runs") ?? "3"), (1...100).contains(runs),
        let requestCount = Int(option("--requests") ?? "1"), (1...64).contains(requestCount),
        let seed = UInt64(option("--seed") ?? "1895")
      else {
        throw TTSError.invalidRequest("Invalid Ming benchmark configuration")
      }
      let timings = Mutex<[String: Double]>([:])
      let stageCalls = Mutex<[String: Int]>([:])
      let peaks = Mutex<[String: UInt64]>([:])
      let sampler = Task.detached {
        while !Task.isCancelled {
          peaks.withLock { p in
            for (name, value) in memory() { p[name] = max(p[name, default: 0], value) }
          }
          try? await Task.sleep(for: .milliseconds(20))
        }
      }
      defer { sampler.cancel() }
      let prepareStart = ProcessInfo.processInfo.systemUptime
      let bundle = try MingTTSModelBundle(directory: directory)
      let batchSize = Int(option("--batch") ?? "\(bundle.batchSizes.last!)") ?? 0
      let inputs =
        try option("--input-manifest").map {
          try JSONDecoder().decode([Input].self, from: Data(contentsOf: URL(filePath: $0)))
        }
        ?? Array(
          repeating: Input(
            text: text, voice: option("--voice"),
            language: option("--language"), seed: seed), count: requestCount)
      guard !inputs.isEmpty, inputs.count <= 64 else {
        throw TTSError.invalidRequest("Invalid Ming input manifest")
      }
      let sourceWords: Int? =
        inputs.allSatisfy({ ["en", "English"].contains($0.language ?? "") })
        ? inputs.reduce(0) { total, input in
          total
            + input.text.split(whereSeparator: \.isWhitespace).filter {
              $0.unicodeScalars.contains(where: CharacterSet.alphanumerics.contains)
            }.count
        } : nil
      let runtime = try MingTTSSynthesizer(
        bundle: bundle, speaker: args.contains("--zero-speaker") ? .zero : nil,
        computePolicy: compute, maximumBatchSize: batchSize,
        timing: { name, seconds in
          if name.hasPrefix("prepare/") { print(name, seconds) }
          timings.withLock { $0[name, default: 0] += seconds }
          stageCalls.withLock { $0[name, default: 0] += 1 }
        })
      if let reference = option("--verify-voice") {
        let rms = try await runtime.verifyVoiceEncoder(referenceDirectory: URL(filePath: reference))
        try write(["voice_latent_relative_rms": rms], to: output)
        print("Ming acoustic reference relative RMS \(rms)")
        return
      }
      if let reference = option("--verify-codec") {
        let rms = try await runtime.verifyCodec(referenceDirectory: URL(filePath: reference))
        try write(["codec_waveform_relative_rms": rms], to: output)
        print("Ming full codec relative RMS \(rms)")
        return
      }
      if let reference = option("--verify-language") {
        let metrics = try await runtime.verifyLanguage(referenceDirectory: URL(filePath: reference))
        try write(metrics.mapValues { $0 as Any }, to: output)
        print(metrics)
        return
      }
      if args.contains("--verify-numerics") {
        let fft = try MingTTSDiagnostics.verifySpectrum(directory: directory)
        let flow = try await runtime.verifySampler()
        try write(["istft_relative_rms": fft, "flow_sampler_relative_rms": flow], to: output)
        print("Ming ISTFT relative RMS \(fft); flow sampler relative RMS \(flow)")
        return
      }
      if let voice = option("--voice-file") {
        guard let transcript = option("--voice-transcript") else {
          throw TTSError.invalidRequest("Ming reference audio needs --voice-transcript")
        }
        let reference = try await runtime.encodeVoice(
          TTSVoiceReference(audioURL: URL(filePath: voice)),
          transcript: transcript, seed: seed)
        try await runtime.setVoiceConditioning(reference)
      }
      try await runtime.prepare()
      let preparation = ProcessInfo.processInfo.systemUptime - prepareStart
      let preparationMemory = peaks.withLock { $0 }
      print("Ming prepared in \(preparation)s")
      let warmStart = ProcessInfo.processInfo.systemUptime
      for start in stride(from: 0, to: inputs.count, by: batchSize) {
        _ = try await runtime.synthesize(
          inputs[start..<min(inputs.count, start + batchSize)].map(\.request))
      }
      let warmup = ProcessInfo.processInfo.systemUptime - warmStart
      if let ready = option("--ready-file") { try Data().write(to: URL(filePath: ready)) }
      if let release = option("--release-file") {
        while !FileManager.default.fileExists(atPath: release) {
          try Task.checkCancellation()
          try await Task.sleep(for: .milliseconds(50))
        }
      }
      var measurements: [[String: Any]] = []
      for index in 0..<runs {
        try Task.checkCancellation()
        timings.withLock { $0.removeAll() }
        stageCalls.withLock { $0.removeAll() }
        peaks.withLock { $0.removeAll() }
        let cpuStart = cpuSeconds()
        let thermalStart = ProcessInfo.processInfo.thermalState.rawValue
        let started = ProcessInfo.processInfo.systemUptime
        var audio: [TTSAudio] = []
        for start in stride(from: 0, to: inputs.count, by: batchSize) {
          audio += try await runtime.synthesize(
            inputs[start..<min(inputs.count, start + batchSize)].map(\.request))
        }
        let seconds = ProcessInfo.processInfo.systemUptime - started
        let thermalEnd = ProcessInfo.processInfo.thermalState.rawValue
        let cpuEnd = cpuSeconds()
        peaks.withLock { p in
          for (name, value) in memory() { p[name] = max(p[name, default: 0], value) }
        }
        let inferenceMemory = peaks.withLock { $0 }
        var waveforms: [String] = []
        for (item, wave) in audio.enumerated() {
          let waveform =
            output + ".run-\(index)" + (inputs.count == 1 ? "" : ".item-\(item)") + ".wav"
          let format = AVAudioFormat(
            standardFormatWithSampleRate: Double(wave.sampleRate), channels: 1)!
          let file = try AVAudioFile(forWriting: URL(filePath: waveform), settings: format.settings)
          let pcm = AVAudioPCMBuffer(
            pcmFormat: format, frameCapacity: AVAudioFrameCount(wave.pcm.count))!
          pcm.frameLength = pcm.frameCapacity
          wave.pcm.withUnsafeBufferPointer {
            pcm.floatChannelData![0].update(from: $0.baseAddress!, count: $0.count)
          }
          try file.write(from: pcm)
          waveforms.append(waveform)
        }
        let duration = audio.reduce(0) { $0 + $1.audioSeconds }
        var row: [String: Any] = [
          "seconds": seconds, "audio_seconds": duration,
          "rtfx": duration / seconds, "request_audio_seconds": audio.map(\.audioSeconds),
          "wpm": sourceWords.map { Double($0) * 60 / seconds } as Any? ?? NSNull(),
          "stage_seconds": timings.withLock { $0 }, "memory": inferenceMemory,
          "waveform": waveforms[0], "waveforms": waveforms,
          "thermal_start": thermalStart, "thermal_end": thermalEnd,
          "stage_calls": stageCalls.withLock { $0 },
        ]
        if let cpuStart, let cpuEnd {
          row["process_cpu_seconds"] = max(0, cpuEnd - cpuStart)
        }
        measurements.append(row)
        print(
          "Run \(index + 1): \(duration)s audio / \(seconds)s = \(duration / seconds)x"
        )
      }
      let metadata = try JSONSerialization.jsonObject(
        with: Data(contentsOf: directory.appending(path: "metadata.json")))
      var report: [String: Any] = [
        "runtime": "Glade", "harness": "ming-tts-bench", "model_metadata": metadata,
        "text": text, "language": option("--language") ?? "en",
        "input_requests": try JSONSerialization.jsonObject(with: JSONEncoder().encode(inputs)),
        "batch_size": batchSize, "request_count": inputs.count,
        "source_words": sourceWords as Any? ?? NSNull(),
        "word_count_method":
          "Whitespace-delimited English source tokens containing letters or digits",
        "voice": option("--voice")
          ?? (option("--voice-file") == nil ? "unconditioned" : "reference-conditioned"),
        "reference_audio": option("--voice-file") as Any? ?? NSNull(),
        "reference_audio_sha256": try option("--voice-file").map {
          try TTSVoiceReference(audioURL: URL(filePath: $0)).audioFingerprint()
        } as Any? ?? NSNull(),
        "reference_transcript": option("--voice-transcript") as Any? ?? NSNull(),
        "seed": seed, "device_preference": compute.rawValue, "timing_scope": "warm_text_to_audio",
        "zero_speaker_slot": args.contains("--zero-speaker")
          || (option("--voice") != nil && option("--voice-file") == nil),
        "zero_speaker_explicit": args.contains("--zero-speaker"),
        "os_version": ProcessInfo.processInfo.operatingSystemVersionString,
        "preparation_seconds": preparation, "preparation_memory": preparationMemory,
        "warmup_seconds": warmup, "runs": measurements,
        "request_zero_speaker_slots": inputs.map {
          args.contains("--zero-speaker") || ($0.voice != nil && option("--voice-file") == nil)
        },
        "compiler_placement": STTModelCache.loadedPlacements(in: bundle.directory).map {
          loaded in
          [
            "asset": loaded.asset.lastPathComponent, "status": loaded.placement.status.rawValue,
            "detail": loaded.placement.detail, "functions": loaded.placement.functions,
          ] as [String: Any]
        },
      ]
      if option("--input-manifest") != nil {
        for key in ["text", "language", "voice", "seed", "zero_speaker_slot"] {
          report.removeValue(forKey: key)
        }
      }
      try write(report, to: output)
      if let measured = option("--measurement-finished-file") {
        try Data().write(to: URL(filePath: measured), options: .atomic)
      }
      if let finished = option("--trace-finished-file") {
        let deadline = ProcessInfo.processInfo.systemUptime + 300
        while !FileManager.default.fileExists(atPath: finished) {
          try Task.checkCancellation()
          guard ProcessInfo.processInfo.systemUptime < deadline else {
            throw TTSError.invalidRequest("Trace driver did not release the benchmark")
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
  private static func write(_ value: [String: Any], to path: String) throws {
    try JSONSerialization.data(withJSONObject: value, options: [.prettyPrinted, .sortedKeys])
      .write(to: URL(filePath: path), options: .atomic)
  }
  private static func cpuSeconds() -> Double? {
    var usage = rusage()
    guard getrusage(RUSAGE_SELF, &usage) == 0 else { return nil }
    return Double(usage.ru_utime.tv_sec + usage.ru_stime.tv_sec)
      + Double(usage.ru_utime.tv_usec + usage.ru_stime.tv_usec) / 1_000_000
  }
  private static func memory() -> [String: UInt64] {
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
