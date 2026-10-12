#if os(watchOS)
  import Foundation
  @testable import Glade
  import SwiftLlamaCPP
  import Synchronization

  /// Explicit CPU Watch experiment; no model inference is enabled in unit tests.
  enum WatchLlamaBenchmark {
    private struct Collected {
      var text = ""
      var title: String?
      var argumentsJSON: String?
      var calls: [LlamaSession.ToolCall] = []
      var runtime: ModelRuntimeState?
      var phases: [String: [String: Any]] = [:]
    }

    static func run(progress: @escaping @Sendable (String) async -> Void) async throws -> String {
      guard let name = DeviceBenchmark.option("--llm-model"), !name.contains("/"),
        !name.contains("..")
      else {
        throw GraniteError.invalidBundle("Supply --llm-model with an installed GGUF filename")
      }
      let shared = FileManager.default.containerURL(
        forSecurityApplicationGroupIdentifier: "group.zeropascals.Models")?
        .appendingPathComponent("CoreMLWatch/Models", isDirectory: true)
      let useShared = ProcessInfo.processInfo.arguments.contains("--llm-shared-watch-models")
      if useShared, shared == nil {
        throw GraniteError.invalidBundle("Shared Watch model storage unavailable")
      }
      let model =
        useShared
        ? shared!.appendingPathComponent("lfm-350m-watch", isDirectory: true)
          .appendingPathComponent(name)
        : URL.documentsDirectory.appendingPathComponent(name)
      let output = URL.documentsDirectory.appendingPathComponent(
        DeviceBenchmark.option("--output") ?? "watch-llama.json")
      let thermalStart = ProcessInfo.processInfo.thermalState.rawValue
      let memory = Mutex<[String: UInt64]>([:])
      let sampler = Task.detached {
        while !Task.isCancelled {
          let snapshot = DeviceBenchmark.memorySnapshot()
          memory.withLock { values in
            for (key, value) in snapshot { values[key] = max(values[key, default: 0], value) }
          }
          try? await Task.sleep(for: .milliseconds(50))
        }
      }
      defer { sampler.cancel() }
      // Explicit client-memory stress, separate from measured model resources.
      // Keeps unloaded speech wrappers alive to test the handoff contract.
      let reserveMiB = Int(DeviceBenchmark.option("--llm-client-reserve-mib") ?? "0") ?? -1
      guard (0...64).contains(reserveMiB) else {
        throw GraniteError.invalidBundle("Invalid client reserve")
      }
      let clientReserve = [UInt8](repeating: 0xa5, count: reserveMiB * 1024 * 1024)
      var releaseControl: [String: Any] = [:]
      var speechWrappers: (CoreMLNemotronStreamingTranscriber, CoreMLParakeetTDTTranscriber)?
      if ProcessInfo.processInfo.arguments.contains("--llm-speech-release-control") {
        guard let shared else {
          throw GraniteError.invalidBundle("Shared Watch speech weights unavailable")
        }
        releaseControl["before"] = DeviceBenchmark.memorySnapshot()
        let streaming = try CoreMLNemotronStreamingTranscriber(
          directory: shared.appendingPathComponent("nemotron-streaming-watch"))
        let final = try CoreMLParakeetTDTTranscriber(
          directory: shared.appendingPathComponent("parakeet-v2-watch"))
        releaseControl["loaded_cpu_decoders"] = DeviceBenchmark.memorySnapshot()
        try await streaming.unload()
        await final.unload()
        guard await !streaming.hasLoadedCPUDecoder, await !final.hasLoadedCPUDecoder else {
          throw GraniteError.invalidBundle("Speech unload retained CPU decoder weights")
        }
        releaseControl["after_unload"] = DeviceBenchmark.memorySnapshot()
        speechWrappers = (streaming, final)
      }
      defer {
        withExtendedLifetime(clientReserve) {}
        withExtendedLifetime(speechWrappers) {}
      }
      let benchmark = LlamaBenchmark()
      let context = Int(DeviceBenchmark.option("--llm-context") ?? "2048") ?? 2048
      guard [1024, 2048].contains(context) else {
        throw GraniteError.invalidBundle("LLM context must be 1024 or 2048")
      }
      let compactTitles = context == 1024
      let start = ProcessInfo.processInfo.systemUptime
      try await benchmark.load(modelURL: model, contextLength: context)
      let load = ProcessInfo.processInfo.systemUptime - start
      await progress("Loaded small LLM in \(String(format: "%.2f", load))s")
      var runs: [[String: Any]] = []
      do {
        for tokens in [128, 512, min(1024, context - 64)] {
          _ = try await benchmark.run(prefillTokens: tokens, decodeTokens: 0)
          for repeatIndex in 0..<3 {
            try Task.checkCancellation()
            guard DeviceBenchmark.isActive else {
              throw GraniteError.invalidBundle("LLM benchmark lost foreground")
            }
            let measurements = try await benchmark.run(prefillTokens: tokens, decodeTokens: 0)
            for result in measurements {
              guard result.tokenCount == tokens, result.duration > 0,
                result.tokensPerSecond.isFinite
              else {
                throw GraniteError.invalidBundle("Invalid LLM prefill timing")
              }
              runs.append([
                "phase": "prefill", "tokens": result.tokenCount, "seconds": result.duration,
                "tokens_per_second": result.tokensPerSecond, "iteration": repeatIndex,
              ])
              await progress("Prefill \(tokens): \(Int(result.tokensPerSecond)) tok/s")
            }
          }
        }
        for tokens in [10, 64] {
          _ = try await benchmark.run(prefillTokens: 1, decodeTokens: tokens)
          for repeatIndex in 0..<3 {
            guard DeviceBenchmark.isActive else {
              throw GraniteError.invalidBundle("LLM benchmark lost foreground")
            }
            for result in try await benchmark.run(prefillTokens: 1, decodeTokens: tokens)
            where !result.isPrefill {
              guard result.tokenCount == tokens, result.duration > 0,
                result.tokensPerSecond.isFinite
              else {
                throw GraniteError.invalidBundle("Invalid LLM decode timing")
              }
              runs.append([
                "phase": "decode", "tokens": result.tokenCount, "seconds": result.duration,
                "tokens_per_second": result.tokensPerSecond, "iteration": repeatIndex,
              ])
              await progress(
                "Decode \(tokens): \(String(format: "%.1f", result.tokensPerSecond)) tok/s")
            }
          }
        }
      } catch {
        await benchmark.unload()
        throw error
      }
      await benchmark.unload()
      try DeviceBenchmark.write(
        [
          "complete": false, "backend": "SwiftLlamaCPP, CPU + Accelerate, no Metal backend built",
          "load_seconds": load, "runs": runs, "peak_memory": memory.withLock { $0 },
        ], to: output)

      let session = LlamaSession()
      let configuration = LocalRuntimeConfiguration(
        contextLength: context, kvCachePrecision: .f16f16,
        speculativeDecodingMode: .disabled, fitTargetBytes: 0)
      var prompts = [
        "We reviewed the release schedule. The interface is ready, but the download retry handling still needs a test. We will finish that tomorrow and ship on Friday.",
        "The plan is to visit Kyoto in April. We should book a small hotel near the station and spend one day hiking. The train tickets are already arranged.",
        "We choose to go to the Moon in this decade and do the other things, not because they are easy, but because they are hard. That goal will organize and measure the best of our energies and skills.",
      ]
      if compactTitles {
        guard let filename = DeviceBenchmark.option("--llm-title-transcript"),
          !filename.contains("/"), !filename.contains("..")
        else {
          throw GraniteError.invalidBundle(
            "Compact title qualification needs --llm-title-transcript")
        }
        prompts.append(
          try String(
            contentsOf: URL.documentsDirectory.appendingPathComponent(filename), encoding: .utf8))
      }
      let instructions =
        compactTitles
        ? "You create concise titles for notes. Call set_note_title with a short noun phrase describing the main topic."
        : "Call set_note_title with a brief, specific title for the note. Do not write a textual response or add a prefix to the title."
      let tools: [LlamaSession.ToolDefinition] = [
        .init(
          name: "set_note_title",
          description: compactTitles
            ? "Set a short note title." : "Set the note's short descriptive title.",
          parametersJSON: compactTitles
            ? #"{"type":"object","properties":{"title":{"type":"string","description":"A brief title, at most six words."}},"required":["title"],"additionalProperties":false}"#
            : #"{"type":"object","properties":{"title":{"type":"string","minLength":1,"maxLength":80}},"required":["title"],"additionalProperties":false}"#
        )
      ]
      var titles: [[String: Any]] = []
      for (index, transcript) in prompts.enumerated() {
        guard DeviceBenchmark.isActive else {
          await session.unloadModel()
          throw GraniteError.invalidBundle("Title experiment lost foreground")
        }
        await session.reset()
        let collected = Mutex(Collected())
        let begin = ProcessInfo.processInfo.systemUptime
        do {
          let prepared = try await prepareTitle(
            transcript: transcript, model: model, instructions: instructions, tools: tools,
            compact: compactTitles, context: context)
          try await session.stream(
            question: prepared.question,
            modelURL: model, enableThinking: false, configuration: configuration,
            systemContext: instructions,
            options: .init(
              maximumTokens: 64, temperature: 0.1, toolChoice: .required, topK: 50,
              repetitionPenalty: 1.05),
            tools: tools,
            executeTools: { calls in
              collected.withLock { $0.calls = calls }
              guard calls.count == 1, let call = calls.first, call.name == "set_note_title" else {
                throw GraniteError.invalidBundle(
                  "Expected one set_note_title call; received \(calls.count)")
              }
              guard
                let object = try JSONSerialization.jsonObject(with: Data(call.argumentsJSON.utf8))
                  as? [String: Any],
                Set(object.keys) == ["title"], let title = object["title"] as? String
              else {
                throw GraniteError.invalidBundle(
                  "set_note_title arguments must contain only a string title")
              }
              guard !title.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                title.count <= 80
              else {
                throw GraniteError.invalidBundle(
                  "Title has \(title.count) characters; expected 1–80")
              }
              collected.withLock { value in
                value.title = title
                value.argumentsJSON = call.argumentsJSON
              }
              // No textual follow-up is needed once the title setter has executed.
              return []
            }
          ) { delta in
            collected.withLock { value in
              switch delta {
              case .content(let text): value.text += text
              case .runtimeState(let state): value.runtime = state
              case .performance(let update):
                if update.isFinished {
                  let key = update.phase == .promptProcessing ? "prefill" : "decode"
                  value.phases[key] = [
                    "tokens": update.tokenCount, "seconds": update.duration,
                    "tokens_per_second": update.tokensPerSecond ?? 0,
                  ]
                }
              default: break
              }
            }
          }
          let result = collected.withLock { $0 }
          let resources = await session.runtimeMemoryState
          guard let title = result.title,
            result.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
            result.phases["prefill"]?["tokens"] as? Int == prepared.promptTokens
          else {
            throw GraniteError.invalidBundle(
              "Title request did not return a completed tool call with the expected prompt budget"
            )
          }
          titles.append([
            "fixture": index, "title": title, "validated": true,
            "note_tokens": prepared.noteTokens, "prompt_tokens": prepared.promptTokens,
            "tool_name": "set_note_title", "arguments_json": result.argumentsJSON ?? "",
            "seconds": ProcessInfo.processInfo.systemUptime - begin,
            "backend": result.runtime?.accelerationStatus == .cpu ? "CPU" : "unexpected",
            "phases": result.phases,
            "runtime_memory": [
              "model_bytes": resources.modelBackendBytes,
              "context_bytes": resources.contextBackendBytes,
              "compute_bytes": resources.computeBackendBytes,
              "batch_size": resources.batchSize ?? 0,
              "microbatch_size": resources.microBatchSize ?? 0,
            ],
          ])
          await progress("Title \(index+1): \(title)")
        } catch {
          try Task.checkCancellation()
          let result = collected.withLock { $0 }
          titles.append([
            "fixture": index, "validated": false, "error": String(describing: error),
            "calls": result.calls.map { ["name": $0.name, "arguments_json": $0.argumentsJSON] },
            "content": result.text,
            "seconds": ProcessInfo.processInfo.systemUptime - begin,
            "phases": result.phases,
          ])
          await session.unloadModel()
          await progress("Title \(index+1): validation failed; details saved")
        }
      }
      await session.unloadModel()
      let lifecycle = DeviceBenchmark.lifecycleReport(
        from: start, to: ProcessInfo.processInfo.systemUptime)
      guard lifecycle["uninterrupted_foreground"] as? Bool == true else {
        throw GraniteError.invalidBundle("LLM benchmark was interrupted outside the foreground")
      }
      try DeviceBenchmark.write(
        [
          "complete": true, "model": name,
          "client_reserve_mib": reserveMiB, "speech_release_control": releaseControl,
          "backend": "SwiftLlamaCPP, CPU + Accelerate, no Metal backend built",
          "context_tokens": context,
          "cpu_threads": min(8, max(1, ProcessInfo.processInfo.activeProcessorCount)),
          "load_seconds": load, "runs": runs, "title_call_output_reserve": 64,
          "title_tool_choice": "required",
          "title_grammar": "native eager required tool-call grammar",
          "title_sampling": ["temperature": 0.1, "top_k": 50, "repetition_penalty": 1.05],
          "titles": titles,
          "lifecycle": lifecycle,
          "peak_memory": memory.withLock { $0 }, "thermal_start": thermalStart,
          "thermal_end": ProcessInfo.processInfo.thermalState.rawValue,
        ], to: output)
      let passedTitles = titles.filter { $0["validated"] as? Bool == true }.count
      return
        "LLM benchmark complete; \(runs.count) timings; \(passedTitles)/\(titles.count) title checks passed."
    }

    /// Vocabulary-only budgeting ends before the session loads weights. The
    /// compact experiment mirrors the Watch app's 900-token / 1024-context cap.
    private static func prepareTitle(
      transcript: String, model: URL, instructions: String,
      tools: [LlamaSession.ToolDefinition], compact: Bool, context: Int
    ) async throws -> (question: String, noteTokens: Int, promptTokens: Int) {
      let tokenizer = try LlamaTokenizer(modelURL: model)
      let words = transcript.split(whereSeparator: \.isWhitespace)
      var lower = 1
      var upper = words.count
      var best: (question: String, noteTokens: Int, promptTokens: Int)?
      while lower <= upper {
        let length = lower + (upper - lower) / 2
        let text = words.prefix(length).joined(separator: " ")
        let noteTokens = try await tokenizer.tokenCount(for: text)
        if compact, noteTokens > 900 {
          upper = length - 1
          continue
        }
        let question =
          (compact ? "Note:\n" : "Name this note with a short title of 3 to 6 words.\n\n") + text
        let promptTokens = try await tokenizer.promptTokenCount(
          question: question, systemContext: instructions, tools: tools, toolChoice: .required)
        // Leave room for the complete call and the native context sentinel.
        if promptTokens + 64 + 1 <= context {
          best = (question, noteTokens, promptTokens)
          lower = length + 1
        } else {
          upper = length - 1
        }
      }
      if let best { return best }
      throw GraniteError.invalidBundle("Title prompt did not fit context")
    }
  }
#endif
