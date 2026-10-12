#if os(iOS)
  @preconcurrency import AVFoundation
  import CryptoKit
  import Darwin
  import Foundation
  import Glade
  import GladeMOSS
  import MLX
  import os
  import Synchronization

  /// Explicit, opt-in TTS qualification. Inputs and results stay in this disposable
  /// harness's Documents, and installed shared models/caches are never altered.
  enum TTSDeviceBenchmark {
    private actor AudioCollector {
      var pcm: [Float] = []
      var rate: Int?
      var channels: Int?
      var chunks = 0
      func append(_ audio: TTSAudio) throws {
        if rate == nil {
          rate = audio.sampleRate
          channels = audio.channels
        }
        guard audio.sampleRate == rate, audio.channels == channels,
          audio.channels > 0, audio.pcm.count.isMultiple(of: audio.channels),
          pcm.count + audio.pcm.count <= audio.sampleRate * audio.channels * 3600
        else {
          throw TTSError.invalidRequest(
            "Benchmark output exceeds its one-hour bound or changes sample rate")
        }
        pcm.append(contentsOf: audio.pcm)
        chunks += 1
      }
      func audio() -> TTSAudio {
        TTSAudio(pcm: pcm, sampleRate: rate ?? 24000, channels: channels ?? 1)
      }
      func chunkCount() -> Int { chunks }
    }
    private enum Backend: Sendable {
      case kokoro(KokoroSynthesizer), paradee(ParadeeSynthesizer), pocket(PocketSynthesizer), moss(
        MOSSSynthesizer), mossLocal(MOSSLocalSynthesizer), mossNano(MOSSNanoSynthesizer)
      var synthesizer: any TTSSynthesizing {
        switch self {
        case .kokoro(let x): x
        case .paradee(let x): x
        case .pocket(let x): x
        case .moss(let x): x
        case .mossLocal(let x): x
        case .mossNano(let x): x
        }
      }
    }
    private struct Voice: Decodable {
      let schemaVersion: Int
      let audioFingerprint, codecRevision: String
      let audioSeconds: Double
      let codes: [Int32]
    }
    static func run(progress: @escaping @Sendable (String) async -> Void) async throws -> String {
      guard let family = DeviceBenchmark.option("--tts-family"),
        let name = DeviceBenchmark.option("--model"),
        let inputName = DeviceBenchmark.option("--tts-input")
      else {
        throw TTSError.invalidRequest(
          "TTS needs --tts-family, --model and --tts-input relative to Documents")
      }
      let documents = URL.documentsDirectory
      func path(_ relative: String) throws -> URL {
        guard !relative.hasPrefix("/"), !relative.split(separator: "/").contains("..") else {
          throw TTSError.invalidRequest("Benchmark paths must remain inside Documents")
        }
        return documents.appending(path: relative)
      }
      if let marker = DeviceBenchmark.option("--tts-transfer-ready") {
        let ready = try path(marker)
        let waiting = ProcessInfo.processInfo.systemUptime
        var lastUpdate = -10.0
        while !FileManager.default.fileExists(atPath: ready.path) || !DeviceBenchmark.isActive {
          try Task.checkCancellation()
          let elapsed = ProcessInfo.processInfo.systemUptime - waiting
          guard elapsed < 1800 else {
            throw TTSError.invalidRequest("Model transfer did not finish in thirty minutes")
          }
          if elapsed - lastUpdate >= 5 {
            lastUpdate = elapsed
            let message = "Receiving synthesis weights · \(Int(elapsed)) s elapsed"
            print(message)
            await progress(message)
          }
          try await Task.sleep(for: .milliseconds(250))
        }
      }
      let directory = try path(name)
      let inputURL = try path(inputName)
      let inputData = try Data(contentsOf: inputURL)
      let strings: [String]
      if inputURL.pathExtension == "json" {
        strings = try JSONDecoder().decode([String].self, from: inputData)
      } else {
        strings = [String(data: inputData, encoding: .utf8) ?? ""]
      }
      guard !strings.isEmpty,
        strings.allSatisfy({ !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty })
      else {
        throw TTSError.invalidRequest("Empty synthesis benchmark input")
      }
      let args = ProcessInfo.processInfo.arguments
      let voice = DeviceBenchmark.option("--tts-voice")
      let language = DeviceBenchmark.option("--tts-language")
      let phonemes = args.contains("--tts-phonemes")
      let streaming = args.contains("--tts-streaming")
      // The default accepts original text and times the common session's
      // frontend, planning and audio delivery. Direct native calls are an
      // explicitly separate diagnostic, never a headline TTS measurement.
      let native = args.contains("--tts-backend-only")
      guard !phonemes || ["kokoro", "paradee"].contains(family) else {
        throw TTSError.invalidRequest("Phoneme inputs are only valid for Kokoro and Paradee")
      }
      guard !native || (!streaming && !["moss", "mossLocal", "mossNano"].contains(family)) else {
        throw TTSError.invalidRequest(
          "Backend-only measurements require a non-streaming native backend")
      }
      guard !native || !["kokoro", "paradee"].contains(family) || phonemes else {
        throw TTSError.invalidRequest(
          "Kokoro and Paradee backend-only measurements require explicit phonemes")
      }
      let scope = native ? "backend-only" : phonemes ? "phonemes-to-audio" : "text-to-audio"
      let memory = DeviceBenchmark.option("--tts-memory") ?? "resident"
      guard ["phased", "resident"].contains(memory) else {
        throw TTSError.invalidRequest("Unknown TTS memory policy")
      }
      let execution: TTSExecutionPolicy = memory == "phased" ? .phased() : .overlapped
      let batch = Int(DeviceBenchmark.option("--tts-batch") ?? "1") ?? 0
      let repetitions = Int(DeviceBenchmark.option("--runs") ?? "3") ?? 0
      guard (1...64).contains(batch), (1...20).contains(repetitions) else {
        throw TTSError.invalidRequest("Invalid TTS batch/repetition count")
      }
      let output = try path(DeviceBenchmark.option("--output") ?? "tts-result.json")
      let started = ProcessInfo.processInfo.systemUptime
      let phases = Mutex<[String: [String: UInt64]]>([:])
      let phase = Mutex("Preparing TTS model")
      let timings = Mutex<[String: [Double]]>([:])
      let mappedWeights = directory.appending(path: "language/weights.bin")
      let sampler = Task.detached {
        var heartbeat = 0.0
        while !Task.isCancelled {
          let snapshot = DeviceBenchmark.memorySnapshot()
          let current = phase.withLock { $0 }
          phases.withLock { values in
            var peak = values[current, default: [:]]
            for (key, value) in snapshot where key != "available_app_bytes" {
              peak[key] = max(peak[key, default: 0], value)
            }
            peak["minimum_available_app_bytes"] = min(
              peak["minimum_available_app_bytes", default: UInt64.max],
              snapshot["available_app_bytes", default: 0])
            values[current] = peak
          }
          let elapsed = ProcessInfo.processInfo.systemUptime - started
          if elapsed - heartbeat >= 5 {
            heartbeat = elapsed
            if family == "moss", let resident = try? fileResidentBytes(mappedWeights) {
              phases.withLock {
                $0[current, default: [:]]["mapped_file_cached_bytes"] = max(
                  $0[current, default: [:]]["mapped_file_cached_bytes", default: 0], resident)
              }
            }
            let message =
              "\(current) — \(Int(elapsed)) s elapsed; footprint \(snapshot["client_footprint_bytes",default:0]/1_000_000) MB; app headroom \(snapshot["available_app_bytes",default:0]/1_000_000) MB"
            print(message)
            try? DeviceBenchmark.write(
              ["phase": current, "elapsed_seconds": elapsed, "memory": snapshot],
              to: output.appendingPathExtension("progress.json"))
            if current == "Preparing TTS model" { await progress(message) }
          }
          try? await Task.sleep(for: .milliseconds(50))
        }
      }
      defer { sampler.cancel() }
      let stage: @Sendable (String, Double) -> Void = { label, seconds in
        timings.withLock { $0[label, default: []].append(seconds) }
        if label.hasPrefix("prepare_") { print("Prepared", label, "in", seconds, "seconds") }
      }
      let preparationStart = ProcessInfo.processInfo.systemUptime
      let backend: Backend
      switch family {
      case "kokoro":
        backend = .kokoro(
          try KokoroSynthesizer(
            bundle: KokoroModelBundle(directory: directory), maximumBatchSize: batch,
            stageTiming: stage))
      case "paradee":
        guard batch == 1 else { throw TTSError.invalidRequest("Paradee is single-lane") }
        backend = .paradee(
          try ParadeeSynthesizer(
            bundle: ParadeeModelBundle(directory: directory), stageTiming: stage))
      case "pocket":
        guard batch == 1 else { throw TTSError.invalidRequest("Pocket is single-lane") }
        backend = .pocket(
          try PocketSynthesizer(
            bundle: PocketModelBundle(directory: directory),
            language: language, voice: voice, stageTiming: stage))
      case "moss":
        guard !phonemes else { throw TTSError.invalidRequest("MOSS takes text") }
        let codec = directory.appending(path: "codec")
        var conditioning: MOSSVoiceConditioning?
        if let audioName = DeviceBenchmark.option("--tts-voice-audio"),
          let codeName = DeviceBenchmark.option("--tts-voice-codes")
        {
          let reference = try TTSVoiceReference(audioURL: path(audioName))
          let codes = try JSONDecoder().decode(Voice.self, from: Data(contentsOf: path(codeName)))
          let metadata =
            try JSONSerialization.jsonObject(
              with: Data(contentsOf: codec.appending(path: "metadata.json"))) as? [String: Any]
          guard codes.schemaVersion == 1,
            codes.audioFingerprint == (try reference.audioFingerprint()),
            codes.codecRevision == metadata?["revision"] as? String
          else {
            throw TTSError.invalidRequest(
              "Voice conditioning does not match the reference or codec")
          }
          conditioning = try MOSSVoiceConditioning(
            voice: reference, audioCodes: codes.codes, codecRevision: codes.codecRevision,
            audioSeconds: codes.audioSeconds)
        }
        Memory.cacheLimit = 128 * 1024 * 1024
        backend = .moss(
          try MOSSSynthesizer(
            bundle: MOSSModelBundle(
              languageDirectory: directory.appending(path: "language"), codecDirectory: codec),
            maximumBatchSize: batch,
            maximumKVCacheBytes: (Int(DeviceBenchmark.option("--tts-kv-mib") ?? "256") ?? 256)
              * 1024 * 1024,
            voice: conditioning, codecResidency: .resident,
            weightResidency: memory == "phased" ? .releaseForCodec : .resident,
            renderingPolicy: memory == "phased" ? .serial : .overlap,
            prefillChunkSize: Int(DeviceBenchmark.option("--tts-prefill") ?? "128") ?? 128))
      case "mossLocal", "mossNano":
        guard batch == 1, !phonemes else {
          throw TTSError.invalidRequest("This qualification requires single-lane text synthesis")
        }
        var referenceCodes: [Int32] = []
        if let codeName = DeviceBenchmark.option("--tts-voice-codes") {
          referenceCodes = try JSONDecoder().decode(
            [Int32].self, from: Data(contentsOf: path(codeName)))
        }
        if family == "mossNano" {
          backend = .mossNano(
            try MOSSNanoSynthesizer(
              bundle: MOSSNanoModelBundle(directory: directory), referenceCodes: referenceCodes,
              timing: stage))
        } else {
          Memory.cacheLimit = 64 * 1024 * 1024
          backend = .mossLocal(
            try MOSSLocalSynthesizer(
              bundle: MOSSLocalModelBundle(
                languageDirectory: directory.appending(path: "language"),
                codecDirectory: directory.appending(path: "codec")),
              maximumBatchSize: batch,
              maximumKVCacheBytes: (Int(DeviceBenchmark.option("--tts-kv-mib") ?? "256") ?? 256)
                * 1024 * 1024,
              referenceCodes: referenceCodes,
              weightResidency: memory == "phased" ? .releaseForCodec : .resident))
        }
      default: throw TTSError.invalidRequest("Unknown TTS family")
      }
      let synth = backend.synthesizer
      try await synth.prepare()
      let preparationSeconds = ProcessInfo.processInfo.systemUptime - preparationStart
      let preparationMemory = phases.withLock { $0["Preparing TTS model", default: [:]] }
      print("TTS preparation complete in", preparationSeconds, "seconds")
      var report: [String: Any] = [
        "complete": true, "family": family,
        "host_build_configuration": DeviceBenchmark.hostBuildConfiguration,
        "model": name,
        "input_sha256": SHA256.hash(data: inputData).map { String(format: "%02x", $0) }.joined(),
        "input_count": strings.count,
        "input_kind": phonemes ? "phonemes" : "text", "native_control": native,
        "streaming": streaming, "memory_policy": native ? "resident" : memory,
        "benchmark_scope": scope, "includes_text_frontend": !native && !phonemes,
        "includes_chunk_planning": !native,
        "timing_scope": native
          ? "Native synthesis calls only; external phonemization/planning and collector callbacks excluded"
          : "Complete common synthesis session including text frontend when applicable, chunk planning, neural/native work and collector callbacks; model preparation and WAV writing excluded",
        "codec_residency": family == "moss" ? "resident during codec phase" : "model-native",
        "prefill_chunk_size": Int(DeviceBenchmark.option("--tts-prefill") ?? "128") ?? 128,
        "batch_size": batch, "preparation_seconds": preparationSeconds,
        "preparation_memory": preparationMemory,
        "system": ProcessInfo.processInfo.operatingSystemVersionString,
        "preparation_stage_seconds": timings.withLock {
          $0.filter { $0.key.hasPrefix("prepare_") }.mapValues { $0.reduce(0, +) }
        },
        "memory_scope":
          "50 ms sampled task physical footprint and neural no-footprint ledgers. GPU allocations are included in task accounting. Clean mapped language weight pages can be resident without appearing in physical footprint. Compiler/service allocations are excluded.",
      ]
      report["memory_after_preparation"] = DeviceBenchmark.memorySnapshot()
      if let language { report["requested_language"] = language }
      if let voice { report["requested_voice"] = voice }
      if case .pocket(let runtime) = backend {
        let selected = await runtime.bundle
        let selectedVoice = voice ?? selected.defaultVoice
        report["selected_language"] = selected.language
        report["selected_voice"] = selectedVoice
        report["voice_prefix_positions"] = selected.voicePrefixes[selectedVoice]
        report["available_languages"] = selected.languages.map(\.id)
        report["available_voices"] = selected.availableVoices
        report["expected_compute_units"] = selected.computeUnits
      }
      if case .moss = backend {
        report["mlx_after_preparation"] = [
          "active_bytes": Memory.activeMemory, "cache_bytes": Memory.cacheMemory,
          "peak_bytes": Memory.peakMemory,
        ]
      }
      report["complete"] = args.contains("--prepare-only")
      try DeviceBenchmark.write(report, to: output)
      if args.contains("--prepare-only") {
        try await synth.unload()
        report["prepare_only"] = true
        try DeviceBenchmark.write(report, to: output)
        return "TTS preparation complete."
      }
      if let settle = Double(DeviceBenchmark.option("--settle") ?? "0"), settle > 0 {
        phase.withLock { $0 = "Cooling before measurement" }
        await progress("Cooling before measurement…")
        try await Task.sleep(for: .seconds(settle))
      }
      let session = TTSSynthesisSession(synth)
      let requests = strings.map { text in
        TTSRequest(
          phonemes ? .phonemes(text) : .text(text), voice: voice, language: language, seed: 42)
      }
      phase.withLock { $0 = "Warmup" }
      await progress("Warming synthesis model…")
      // Use a bounded native-language excerpt for Pocket qualification.
      // Other long-form controls keep a short warmup.
      let warmupText =
        family == "pocket" && language != nil ? String(strings[0].prefix(160)) : "Hello world."
      let warmup = TTSRequest(
        phonemes ? .phonemes(strings[0]) : .text(warmupText), voice: voice, language: language)
      let warmupCheckpoint = Task.detached {
        while !Task.isCancelled {
          try? DeviceBenchmark.write(
            [
              "phase": "Warmup", "memory": DeviceBenchmark.memorySnapshot(),
              "mlx": [
                "active_bytes": Memory.activeMemory, "cache_bytes": Memory.cacheMemory,
                "peak_bytes": Memory.peakMemory,
              ],
            ],
            to: output.appendingPathExtension("warmup.json"))
          try? await Task.sleep(for: .milliseconds(250))
        }
      }
      defer { warmupCheckpoint.cancel() }
      let warmupBegin = ProcessInfo.processInfo.systemUptime
      if native {
        _ = try await synth.synthesize(warmup)
      } else {
        _ = try await session.offline([warmup]) { _ in }
      }
      report["warmup_seconds"] = ProcessInfo.processInfo.systemUptime - warmupBegin
      try DeviceBenchmark.write(report, to: output)
      warmupCheckpoint.cancel()
      let traceState = Mutex(DeviceBenchmark.SampleState())
      try await DeviceBenchmark.waitForTrace(state: traceState)
      var rows: [[String: Any]] = []
      for index in 0..<repetitions {
        try await synth.prepare()  // Cached pre-session load is separate; in-session phased reloads stay timed.
        timings.withLock { $0.removeAll() }
        await progress("Generating speech · run \(index+1) of \(repetitions)")
        // Finish the one UI update before the hardware measurement scope.
        try await Task.sleep(for: .milliseconds(100))
        phase.withLock { $0 = "Run \(index+1)" }
        let collector = AudioCollector()
        let begin = ProcessInfo.processInfo.systemUptime
        let thermal = ProcessInfo.processInfo.thermalState.rawValue
        let signpost = DeviceBenchmark.signposter.beginInterval(
          "TTS recording", id: DeviceBenchmark.signposter.makeSignpostID())
        let first: Double?
        let elapsed: Double
        if native {
          var inference = 0.0
          for (i, text) in strings.enumerated() {
            let before = ProcessInfo.processInfo.systemUptime
            let audio: TTSAudio
            switch backend {
            case .kokoro(let runtime):
              guard batch == 1 else {
                throw TTSError.invalidRequest(
                  "Backend-only Kokoro control requires batch 1; omit --tts-backend-only for batching"
                )
              }
              let result = try await runtime.synthesize(
                phonemes: text, voice: voice ?? "af_heart", seed: 42 &+ UInt64(i))
              audio = TTSAudio(pcm: result.pcm, sampleRate: 24000)
            case .paradee(let runtime):
              let result = try await runtime.synthesize(phonemes: text, seed: 42 &+ UInt64(i))
              audio = TTSAudio(pcm: result.pcm, sampleRate: 24000)
            case .pocket(let runtime):
              let result = try await runtime.synthesize(
                text: text, language: language, voice: voice, seed: 42)
              audio = TTSAudio(pcm: result.pcm, sampleRate: 24000)
            case .moss, .mossLocal, .mossNano: fatalError("MOSS is always session-based")
            }
            inference += ProcessInfo.processInfo.systemUptime - before
            try await collector.append(audio)
          }
          elapsed = inference
          first = nil
        } else if streaming {
          let buffer = try TTSPlaybackBuffer(lowWaterSeconds: 5, highWaterSeconds: 30)
          let measured = try await session.online(requests, buffer: buffer, execution: execution) {
            audio in
            try await collector.append(audio)
            let collected = await collector.audio()
            try await buffer.updatePlaybackPosition(seconds: collected.audioSeconds)
          }
          elapsed = measured.wallSeconds
          first = measured.firstAudioSeconds
        } else {
          let measured = try await session.offline(requests, execution: execution) { chunk in
            try await collector.append(chunk.audio)
          }
          elapsed = measured.wallSeconds
          first = measured.firstAudioSeconds
        }
        DeviceBenchmark.signposter.endInterval("TTS recording", signpost)
        let end = ProcessInfo.processInfo.systemUptime
        phase.withLock { $0 = "Checking output" }
        let audio = await collector.audio()
        guard !audio.pcm.isEmpty, audio.pcm.allSatisfy(\.isFinite) else {
          throw TTSError.invalidRequest("Invalid synthesized output")
        }
        let hash = audio.pcm.withUnsafeBytes {
          SHA256.hash(data: $0).map { String(format: "%02x", $0) }.joined()
        }
        var row: [String: Any] = [
          "seconds": elapsed, "recording_scope_seconds": end - begin,
          "audio_seconds": audio.audioSeconds, "rtfx": audio.audioSeconds / elapsed,
          "samples": audio.pcm.count, "sample_rate": audio.sampleRate, "channels": audio.channels,
          "output_chunks": await collector.chunkCount(),
          "pcm_sha256": hash, "memory": phases.withLock { $0["Run \(index+1)", default: [:]] },
          "memory_at_end": DeviceBenchmark.memorySnapshot(),
          "lifecycle": DeviceBenchmark.lifecycleReport(from: begin, to: end),
          "thermal_start": thermal, "thermal_end": ProcessInfo.processInfo.thermalState.rawValue,
          "stage_seconds": timings.withLock { $0.mapValues { $0.reduce(0, +) } },
          "stage_calls": timings.withLock { $0.mapValues(\.count) },
        ]
        if let first { row["first_audio_seconds"] = first }
        if case .moss(let moss) = backend {
          let stats = await moss.lastSessionStatistics
          row["actual_maximum_lanes"] = stats.flatMap(\.batches).map(\.lanes).max() ?? 0
          row["kv_upper_bound_bytes"] =
            stats.flatMap(\.batches).map(\.cacheUpperBoundBytes).max() ?? 0
          row["decode"] = try JSONSerialization.jsonObject(
            with: JSONEncoder().encode(stats.flatMap(\.decode)))
          row["phases"] = try JSONSerialization.jsonObject(
            with: JSONEncoder().encode(stats.flatMap(\.phases)))
          row["mlx_memory"] = [
            "active_bytes": Memory.activeMemory, "cache_bytes": Memory.cacheMemory,
            "peak_bytes": Memory.peakMemory,
          ]
          row["mapped_weight_file_bytes"] = try mappedWeights.resourceValues(forKeys: [.fileSizeKey]
          ).fileSize
          row["mapped_file_cached_bytes_at_end"] = try? fileResidentBytes(mappedWeights)
        }
        if case .mossLocal(let local) = backend {
          row["actual_maximum_lanes"] = await local.lastMaximumBatchSize
          row["kv_upper_bound_bytes"] = await local.lastMaximumKVCacheBytes
          row["stage_seconds"] = await local.lastStageSeconds
          row["mlx_memory"] = [
            "active_bytes": Memory.activeMemory,
            "cache_bytes": Memory.cacheMemory, "peak_bytes": Memory.peakMemory,
          ]
        }
        if index == 0 { try writeWAV(audio, to: output.appendingPathExtension("wav")) }
        rows.append(row)
        report["runs"] = rows
        try DeviceBenchmark.write(report, to: output)
        print(
          "TTS run", index + 1, "complete:", audio.audioSeconds, "seconds audio in", elapsed,
          "seconds;", audio.audioSeconds / elapsed, "RTFx")
      }
      try await synth.unload()
      report["complete"] = true
      report["memory_after_unload"] = DeviceBenchmark.memorySnapshot()
      report["runs"] = rows
      try DeviceBenchmark.write(report, to: output)
      return "TTS benchmark complete."
    }
    /// File-cache residency is separate from task footprint; do not add logical
    /// MLX size or this count to the footprint as if all pages were independent.
    private static func fileResidentBytes(_ url: URL) throws -> UInt64 {
      let fd = open(url.path, O_RDONLY)
      guard fd >= 0 else { throw CocoaError(.fileReadNoSuchFile) }
      defer { close(fd) }
      var status = stat()
      guard fstat(fd, &status) == 0, let length = Int(exactly: status.st_size), length > 0 else {
        throw CocoaError(.fileReadCorruptFile)
      }
      guard let pointer = mmap(nil, length, PROT_READ, MAP_PRIVATE, fd, 0), pointer != MAP_FAILED
      else { throw CocoaError(.fileReadUnknown) }
      defer { munmap(pointer, length) }
      let page = Int(sysconf(_SC_PAGESIZE))
      var flags = [Int8](repeating: 0, count: (length + page - 1) / page)
      guard mincore(pointer, length, &flags) == 0 else { throw CocoaError(.fileReadUnknown) }
      return UInt64(flags.reduce(0) { $0 + (($1 & 1) != 0 ? page : 0) })
    }
    private static func writeWAV(_ audio: TTSAudio, to url: URL) throws {
      let format = AVAudioFormat(
        standardFormatWithSampleRate: Double(audio.sampleRate),
        channels: AVAudioChannelCount(audio.channels))!
      var settings = format.settings
      settings.removeValue(forKey: AVLinearPCMIsNonInterleaved)
      let file = try AVAudioFile(
        forWriting: url, settings: settings, commonFormat: .pcmFormatFloat32, interleaved: false)
      for first in stride(from: 0, to: audio.frameCount, by: 65536) {
        let count = min(65536, audio.frameCount - first)
        let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count))!
        buffer.frameLength = buffer.frameCapacity
        for channel in 0..<audio.channels {
          for frame in 0..<count {
            buffer.floatChannelData![channel][frame] =
              audio.pcm[(first + frame) * audio.channels + channel]
          }
        }
        try file.write(from: buffer)
      }
    }
  }
#endif
