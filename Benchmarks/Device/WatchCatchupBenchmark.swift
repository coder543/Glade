#if os(watchOS)
  import CryptoKit
  import Foundation
  import Glade
  import Synchronization

  /// Controlled resident-model replay. The second pass rereads the original file;
  /// neither mode changes model inputs, cadence, caches, precision or word timing.
  enum WatchCatchupBenchmark {
    static func run(progress: @escaping @Sendable (String) async -> Void) async throws -> String {
      guard let audio = DeviceBenchmark.option("--audio"),
        let group = FileManager.default.containerURL(
          forSecurityApplicationGroupIdentifier: "group.zeropascals.Models")
      else {
        throw GraniteError.invalidBundle("Watch catch-up comparison needs audio and shared models")
      }
      let seconds = Double(DeviceBenchmark.option("--max-audio-seconds") ?? "120") ?? 120
      let runs = Int(DeviceBenchmark.option("--runs") ?? "3") ?? 3
      guard (20...300).contains(seconds), (1...5).contains(runs) else {
        throw GraniteError.invalidBundle("Invalid catch-up comparison length or run count")
      }
      let root = group.appendingPathComponent("CoreMLWatch/Models")
      let streaming = try CoreMLNemotronStreamingTranscriber(
        directory: root.appendingPathComponent("nemotron-streaming-watch"), wordTimings: .requested,
        preparationProgress: { value in await progress("ASR \(value.asset): \(value.phase)") })
      let diarizer = try CoreMLNemotronDiarizer(
        directory: root.appendingPathComponent("diarization-fast32-watch"),
        preparationProgress: { value in await progress("Speakers \(value.asset): \(value.phase)") })
      let bundle = try MFAForcedAlignerBundle(
        directory: root.appendingPathComponent("mfa-english-watch"))
      let aligner = MFAForcedAligner(bundle: bundle)
      let loadStart = ProcessInfo.processInfo.systemUptime
      try await streaming.prepare()
      try await diarizer.prepare()
      try await aligner.prepare()
      let load = ProcessInfo.processInfo.systemUptime - loadStart
      let url = URL.documentsDirectory.appendingPathComponent(audio)
      var rows: [[String: Any]] = []
      var expected: (String, String)?
      do {
        for mode in ["interleaved", "diarization_second_pass"] {
          await progress("Warmup: " + mode)
          _ = try await replay(
            mode: mode, seconds: 20, audio: url, streaming: streaming, diarizer: diarizer,
            aligner: aligner)
        }
        for index in 0..<runs {
          let modes =
            index % 2 == 0
            ? ["interleaved", "diarization_second_pass"]
            : ["diarization_second_pass", "interleaved"]
          for mode in modes {
            await progress("Run \(index+1)/\(runs): \(mode)")
            let row = try await replay(
              mode: mode, seconds: seconds, audio: url, streaming: streaming, diarizer: diarizer,
              aligner: aligner)
            let hashes = (
              row["word_timing_sha256"] as! String, row["diarization_sha256"] as! String
            )
            if let expected, expected != hashes {
              throw GraniteError.invalidBundle(
                "Scheduling changed words/timings or diarization probabilities")
            }
            expected = hashes
            rows.append(row)
            try DeviceBenchmark.write(
              ["complete": false, "load_seconds": load, "runs": rows],
              to: URL.documentsDirectory.appendingPathComponent("catchup-progress.json"))
          }
        }
        try await streaming.unload()
        try await diarizer.unload()
        await aligner.unload()
      } catch {
        try? await streaming.unload()
        try? await diarizer.unload()
        await aligner.unload()
        throw error
      }
      try DeviceBenchmark.write(
        [
          "complete": true, "load_seconds": load, "runs": rows,
          "same_outputs": true, "models_remain_loaded_between_phases": true,
          "scope":
            "Resident 1.12-second replay with CPU MFA; audio reads and result delivery included, preparation and final flushing excluded.",
        ],
        to: URL.documentsDirectory.appendingPathComponent(
          DeviceBenchmark.option("--output") ?? "watch-catchup.json"))
      return "Watch catch-up comparison complete; outputs agree."
    }

    private static func replay(
      mode: String, seconds: Double, audio: URL,
      streaming: CoreMLNemotronStreamingTranscriber, diarizer: CoreMLNemotronDiarizer,
      aligner: MFAForcedAligner
    ) async throws -> [String: Any] {
      try await streaming.reset()
      try await diarizer.reset()
      let liveAlignment = try STTLiveWordAligner(aligner: aligner)
      let memory = Mutex<[String: UInt64]>([:])
      let sampler = Task.detached {
        while !Task.isCancelled {
          let snapshot = DeviceBenchmark.memorySnapshot()
          memory.withLock { peak in
            for (key, value) in snapshot where key != "available_app_bytes" {
              peak[key] = max(peak[key, default: 0], value)
            }
          }
          try? await Task.sleep(for: .milliseconds(50))
        }
      }
      defer { sampler.cancel() }
      var native: [STTWordTiming] = []
      var words: [STTWordTiming] = []
      var probabilities: [Float] = []
      var asrTime = 0.0
      var alignmentTime = 0.0
      var diarTime = 0.0
      var delivered = 0
      var firstText: Double?
      let thermal = ProcessInfo.processInfo.thermalState.rawValue
      let start = ProcessInfo.processInfo.systemUptime
      let reader = try STTAudioFileReader(url: audio)
      let maximum = Int(seconds * 16000)
      while delivered < maximum, let chunk = try reader.read(seconds: 1.12) {
        guard DeviceBenchmark.isActive else {
          throw GraniteError.invalidBundle("Catch-up comparison lost foreground")
        }
        let pcm = Array(chunk.prefix(maximum - delivered))
        try await liveAlignment.append(pcm: pcm)
        let asrStart = ProcessInfo.processInfo.systemUptime
        let result = try await streaming.process(pcm: pcm)
        asrTime += ProcessInfo.processInfo.systemUptime - asrStart
        native = result.wordTimings ?? []
        if mode == "interleaved" {
          let diarStart = ProcessInfo.processInfo.systemUptime
          for update in try await diarizer.process(pcm: pcm) {
            probabilities += update.probabilities
          }
          diarTime += ProcessInfo.processInfo.systemUptime - diarStart
        }
        let alignmentStart = ProcessInfo.processInfo.systemUptime
        words = try await liveAlignment.align(words: native)
        alignmentTime += ProcessInfo.processInfo.systemUptime - alignmentStart
        if !words.isEmpty, firstText == nil {
          firstText = ProcessInfo.processInfo.systemUptime - start
        }
        delivered += pcm.count
      }
      let textComplete = ProcessInfo.processInfo.systemUptime - start
      if mode == "diarization_second_pass" {
        let replay = try STTAudioFileReader(url: audio)
        var cursor = 0
        while cursor < delivered, let chunk = try replay.read(seconds: 1.12) {
          guard DeviceBenchmark.isActive else {
            throw GraniteError.invalidBundle("Catch-up comparison lost foreground")
          }
          let pcm = Array(chunk.prefix(delivered - cursor))
          let diarStart = ProcessInfo.processInfo.systemUptime
          for update in try await diarizer.process(pcm: pcm) {
            probabilities += update.probabilities
          }
          diarTime += ProcessInfo.processInfo.systemUptime - diarStart
          cursor += pcm.count
        }
        guard cursor == delivered else {
          throw GraniteError.invalidBundle("Diarization replay omitted audio")
        }
      }
      let end = ProcessInfo.processInfo.systemUptime
      guard DeviceBenchmark.isActive else {
        throw GraniteError.invalidBundle("Catch-up comparison lost foreground")
      }
      let encoder = JSONEncoder()
      encoder.outputFormatting = .sortedKeys
      let wordHash = SHA256.hash(data: try encoder.encode(words)).map { String(format: "%02x", $0) }
        .joined()
      let probabilityHash = probabilities.withUnsafeBytes {
        SHA256.hash(data: Data($0)).map { String(format: "%02x", $0) }.joined()
      }
      return [
        "mode": mode, "audio_seconds": Double(delivered) / 16000, "seconds": end - start,
        "rtfx": Double(delivered) / 16000 / (end - start), "text_complete_seconds": textComplete,
        "first_text_seconds": firstText ?? 0, "asr_seconds": asrTime, "mfa_seconds": alignmentTime,
        "diarization_seconds": diarTime,
        "word_timing_sha256": wordHash, "diarization_sha256": probabilityHash,
        "word_count": words.count,
        "diarization_frame_count": probabilities.count / 8, "peak_memory": memory.withLock { $0 },
        "thermal_start": thermal, "thermal_end": ProcessInfo.processInfo.thermalState.rawValue,
        "lifecycle": DeviceBenchmark.lifecycleReport(from: start, to: end),
      ]
    }
  }
#endif
