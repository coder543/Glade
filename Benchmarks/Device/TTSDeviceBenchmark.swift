#if os(iOS)
  @preconcurrency import AVFoundation
  import CryptoKit
  import CoreAI
  import Darwin
  import Foundation
  import Glade
  import GladeMOSS
  import GladeMingTiny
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
      func audio() throws -> TTSAudio {
        try TTSAudio(pcm: pcm, sampleRate: rate ?? 24000, channels: channels ?? 1)
      }
      func chunkCount() -> Int { chunks }
    }
    private enum Backend: Sendable {
      case kokoro(KokoroSynthesizer), paradee(ParadeeSynthesizer), pocket(PocketSynthesizer), moss(
        MOSSSynthesizer), mossLocal(MOSSLocalSynthesizer), mossNano(MOSSNanoSynthesizer), ming(
          MingTTSSynthesizer), mingTiny(MingTinySynthesizer)
      var synthesizer: any TTSSynthesizing {
        switch self {
        case .kokoro(let x): x
        case .paradee(let x): x
        case .pocket(let x): x
        case .moss(let x): x
        case .mossLocal(let x): x
        case .mossNano(let x): x
        case .ming(let x): x
        case .mingTiny(let x): x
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
      let previousCacheLimit = Memory.cacheLimit
      Memory.peakMemory = 0
      defer {
        Memory.cacheLimit = previousCacheLimit
        Memory.clearCache()
      }
      let documents = URL.documentsDirectory
      func path(_ relative: String) throws -> URL {
        try DeviceBenchmark.requireRelativeBenchmarkPath(relative)
        let url = documents.appending(path: relative)
        guard
          url.resolvingSymlinksInPath().standardizedFileURL.path.hasPrefix(
            documents.resolvingSymlinksInPath().standardizedFileURL.path + "/")
        else {
          throw TTSError.invalidRequest("Benchmark paths must remain inside Documents")
        }
        return url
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
      let verifiedFiles =
        DeviceBenchmark.arguments.contains("--verify-bundle")
        ? try DeviceBenchmark.verify(directory) : 0
      guard
        let compute = KokoroSynthesizer.ComputePolicy(
          rawValue: DeviceBenchmark.option("--tts-compute") ?? "automatic")
      else { throw TTSError.invalidRequest("Unknown TTS compute policy") }
      let codecCompute: MOSSCodecComputePolicy? =
        compute == .gpu ? .gpu : compute == .cpu ? .cpu : nil
      if family == "moss", compute != .automatic {
        throw TTSError.invalidRequest("MOSS uses its native GPU/ANE scheduling")
      }
      if ["mossLocal", "mingTiny"].contains(family), compute == .cpu {
        throw TTSError.invalidRequest("This language backend requires GPU execution")
      }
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
      let args = DeviceBenchmark.arguments
      guard let seed = UInt64(DeviceBenchmark.option("--tts-seed") ?? "42") else {
        throw TTSError.invalidRequest("Invalid synthesis seed")
      }
      let voice = DeviceBenchmark.option("--tts-voice")
      let language = DeviceBenchmark.option("--tts-language").flatMap(GladeLanguage.init(identifier:))
      let sourceWords: Int? =
        !args.contains("--tts-phonemes") && language?.code == "en"
        ? strings.reduce(0) { count, text in
          count
            + text.split(whereSeparator: \.isWhitespace).filter {
              $0.unicodeScalars.contains(where: CharacterSet.alphanumerics.contains)
            }.count
        } : nil
      if family == "mingTiny", language != nil {
        throw TTSError.invalidRequest("Ming Tiny language is determined by its built-in voice")
      }
      if DeviceBenchmark.option("--tts-voice-audio") != nil
        || DeviceBenchmark.option("--tts-voice-codes") != nil
      {
        guard ["moss", "mossLocal", "mossNano"].contains(family) else {
          throw TTSError.invalidRequest("Reference files are unsupported for this benchmark family")
        }
      }
      let hasReferenceAudio = DeviceBenchmark.option("--tts-voice-audio") != nil
      let hasReferenceCodes = DeviceBenchmark.option("--tts-voice-codes") != nil
      if family == "moss", hasReferenceAudio != hasReferenceCodes {
        throw TTSError.invalidRequest(
          "MOSS reference conditioning requires audio and codes together")
      }
      if ["mossLocal", "mossNano"].contains(family), hasReferenceAudio {
        throw TTSError.invalidRequest("This benchmark family accepts encoded reference codes only")
      }
      let phonemes = args.contains("--tts-phonemes")
      let streaming = args.contains("--tts-streaming")
      // The default accepts original text and times the common session's
      // frontend, planning and audio delivery. Direct native calls are an
      // explicitly separate diagnostic, never a headline TTS measurement.
      let native = args.contains("--tts-backend-only")
      guard !phonemes || ["kokoro", "paradee"].contains(family) else {
        throw TTSError.invalidRequest("Phoneme inputs are only valid for Kokoro and Paradee")
      }
      guard
        !native
          || (!streaming
            && !["moss", "mossLocal", "mossNano", "mingTTS", "mingTiny"].contains(family))
      else {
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
        let bundle = try KokoroModelBundle(directory: directory)
        let frontendLanguage: MisakiLanguage
        if let language {
          frontendLanguage = try MisakiLanguage(gladeLanguage: language)
        } else {
          guard let selected = bundle.voiceLanguages[voice ?? bundle.defaultVoice] else {
            throw TTSError.invalidRequest("Unknown Kokoro voice")
          }
          frontendLanguage = selected
        }
        backend = .kokoro(
          try KokoroSynthesizer(
            bundle: bundle, computePolicy: compute, frontendLanguage: frontendLanguage,
            maximumBatchSize: batch, stageTiming: stage))
      case "paradee":
        guard batch == 1 else { throw TTSError.invalidRequest("Paradee is single-lane") }
        backend = .paradee(
          try ParadeeSynthesizer(
            bundle: ParadeeModelBundle(directory: directory), computePolicy: compute,
            stageTiming: stage))
      case "pocket":
        guard batch == 1 else { throw TTSError.invalidRequest("Pocket is single-lane") }
        backend = .pocket(
          try PocketSynthesizer(
            bundle: PocketModelBundle(directory: directory), computePolicy: compute,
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
              bundle: MOSSNanoModelBundle(directory: directory),
              voiceConditioning: try MOSSNanoVoiceConditioning(codes: referenceCodes),
              computePolicy: codecCompute,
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
              voiceConditioning: try MOSSLocalVoiceConditioning(codes: referenceCodes),
              weightResidency: memory == "phased" ? .releaseForCodec : .resident,
              codecComputePolicy: codecCompute))
        }
      case "mingTTS":
        guard !phonemes else {
          throw TTSError.invalidRequest("Ming requires text synthesis")
        }
        backend = .ming(
          try MingTTSSynthesizer(
            bundle: MingTTSModelBundle(directory: directory), computePolicy: codecCompute,
            maximumBatchSize: batch,
            timing: stage))
      case "mingTiny":
        guard batch == 1, !phonemes, let voice else {
          throw TTSError.invalidRequest(
            "Ming Tiny qualification needs a built-in voice and one lane")
        }
        backend = .mingTiny(
          try MingTinySynthesizer(
            bundle: MingTinyModelBundle(directory: directory), task: .voice(voice),
            audioComputePolicy: codecCompute,
            executionPolicy: execution, timing: stage))
      default: throw TTSError.invalidRequest("Unknown TTS family")
      }
      let synth = backend.synthesizer
      do {
        try await synth.prepare()
        let preparationSeconds = ProcessInfo.processInfo.systemUptime - preparationStart
        let preparationMemory = phases.withLock { $0["Preparing TTS model", default: [:]] }
        print("TTS preparation complete in", preparationSeconds, "seconds")
        var report: [String: Any] = [
          "complete": true, "family": family,
          "verified_model_files": verifiedFiles, "requested_compute": compute.rawValue,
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
          "batch_size": batch, "seed": seed, "preparation_seconds": preparationSeconds,
          "preparation_memory": preparationMemory,
          "system": ProcessInfo.processInfo.operatingSystemVersionString,
          "device_architecture": AIModel.deviceArchitectureName,
          "physical_memory_bytes": ProcessInfo.processInfo.physicalMemory,
          "low_power_mode": ProcessInfo.processInfo.isLowPowerModeEnabled,
          "mlx_cache_limit_bytes": Memory.cacheLimit,
          "preparation_stage_seconds": timings.withLock {
            $0.filter { $0.key.hasPrefix("prepare_") }.mapValues { $0.reduce(0, +) }
          },
          "memory_scope":
            "50 ms sampled task physical footprint and neural no-footprint ledgers. GPU allocations are included in task accounting. Clean mapped language weight pages can be resident without appearing in physical footprint. Compiler/service allocations are excluded.",
        ]
        report["memory_after_preparation"] = DeviceBenchmark.memorySnapshot()
        if let language { report["requested_language"] = language.identifier }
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
            phonemes ? .phonemes(text) : .text(text), voice: family == "mingTiny" ? nil : voice,
            language: family == "mingTiny" ? nil : language, seed: seed)
        }
        phase.withLock { $0 = "Warmup" }
        await progress("Warming synthesis model…")
        // Use a bounded native-language excerpt for Pocket qualification.
        // Other long-form controls keep a short warmup.
        let warmupText =
          strings[0].count <= 512
          ? strings[0]
          : family == "pocket" && language != nil ? String(strings[0].prefix(160)) : "Hello world."
        let warmup = TTSRequest(
          phonemes ? .phonemes(strings[0]) : .text(warmupText),
          voice: family == "mingTiny" ? nil : voice,
          language: family == "mingTiny" ? nil : language,
          seed: seed
        )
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
          _ = try await session.offline(
            family == "mingTTS" ? requests : [warmup], execution: execution
          ) { _ in }
        }
        report["warmup_seconds"] = ProcessInfo.processInfo.systemUptime - warmupBegin
        try DeviceBenchmark.write(report, to: output)
        warmupCheckpoint.cancel()
        let traceState = Mutex(DeviceBenchmark.SampleState())
        try await DeviceBenchmark.waitForTrace(state: traceState)
        var rows: [[String: Any]] = []
        for index in 0..<repetitions {
          try await synth.prepare()  // Cached pre-session load is separate; in-session phased reloads stay timed.
          Memory.peakMemory = 0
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
                  phonemes: text, voice: voice ?? "af_heart", seed: seed &+ UInt64(i))
                audio = try TTSAudio(pcm: result.pcm, sampleRate: 24000)
              case .paradee(let runtime):
                let result = try await runtime.synthesize(phonemes: text, seed: seed &+ UInt64(i))
                audio = try TTSAudio(pcm: result.pcm, sampleRate: 24000)
              case .pocket(let runtime):
                let result = try await runtime.synthesize(
                  text: text, language: language, voice: voice, seed: seed)
                audio = try TTSAudio(pcm: result.pcm, sampleRate: 24000)
              case .moss, .mossLocal, .mossNano, .ming, .mingTiny:
                throw TTSError.invalidRequest("This model requires the common synthesis session")
              }
              inference += ProcessInfo.processInfo.systemUptime - before
              try await collector.append(audio)
            }
            elapsed = inference
            first = nil
          } else if streaming {
            let buffer = try TTSPlaybackBuffer(lowWaterSeconds: 5, highWaterSeconds: 30)
            let measured = try await session.online(requests, buffer: buffer, execution: execution)
            {
              audio in
              try await collector.append(audio)
              let collected = try await collector.audio()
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
          let audio = try await collector.audio()
          guard !audio.pcm.isEmpty, audio.pcm.allSatisfy(\.isFinite) else {
            throw TTSError.invalidRequest("Invalid synthesized output")
          }
          let hash = audio.pcm.withUnsafeBytes {
            SHA256.hash(data: $0).map { String(format: "%02x", $0) }.joined()
          }
          var row: [String: Any] = [
            "seconds": elapsed, "recording_scope_seconds": end - begin,
            "audio_seconds": audio.audioSeconds, "rtfx": audio.audioSeconds / elapsed,
            "source_words": sourceWords as Any? ?? NSNull(),
            "word_count_method":
              "Whitespace-delimited English source tokens containing letters or digits",
            "wpm": sourceWords.map { Double($0) * 60 / elapsed } as Any? ?? NSNull(),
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
            row["mapped_weight_file_bytes"] = try mappedWeights.resourceValues(forKeys: [
              .fileSizeKey
            ]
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
      } catch {
        try? await synth.unload()
        throw error
      }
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
