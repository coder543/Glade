import Foundation
import Glade
import GladeMOSS

/// One measured pass, retained in execution order alongside the displayed median.
public struct BenchmarkSample: Codable, Sendable {
  public let audioSeconds, seconds: Double
  public let firstAudioSeconds: Double?
  public let actualBatchSize, cacheUpperBoundBytes: Int?
  public let generationStatistics: TTSGenerationStatistics?

  public init(
    audioSeconds: Double, seconds: Double, firstAudioSeconds: Double? = nil,
    actualBatchSize: Int? = nil, cacheUpperBoundBytes: Int? = nil,
    generationStatistics: TTSGenerationStatistics? = nil
  ) {
    self.audioSeconds = audioSeconds
    self.seconds = seconds
    self.firstAudioSeconds = firstAudioSeconds
    self.actualBatchSize = actualBatchSize
    self.cacheUpperBoundBytes = cacheUpperBoundBytes
    self.generationStatistics = generationStatistics
  }
}

public struct BenchmarkMeasurement: Identifiable, Codable, Sendable {
  public var id = UUID()
  public let model, mode: String
  public let batchSize, repetitions: Int
  public let preparationSeconds, audioSeconds, seconds: Double
  public let firstAudioSeconds: Double?
  public let actualBatchSize: Int?
  public let cacheUpperBoundBytes: Int?
  public let generationStatistics: TTSGenerationStatistics?
  public let date: Date
  public let samples: [BenchmarkSample]?
  public var rtfx: Double { seconds > 0 ? audioSeconds / seconds : 0 }
  public init(
    model: String, mode: String, batchSize: Int = 1, repetitions: Int, preparationSeconds: Double,
    audioSeconds: Double, seconds: Double, firstAudioSeconds: Double? = nil,
    actualBatchSize: Int? = nil, cacheUpperBoundBytes: Int? = nil,
    samples: [BenchmarkSample]? = nil, generationStatistics: TTSGenerationStatistics? = nil
  ) {
    self.model = model
    self.mode = mode
    self.batchSize = batchSize
    self.repetitions = repetitions
    self.preparationSeconds = preparationSeconds
    self.audioSeconds = audioSeconds
    self.seconds = seconds
    self.firstAudioSeconds = firstAudioSeconds
    date = Date()
    self.actualBatchSize = actualBatchSize
    self.cacheUpperBoundBytes = cacheUpperBoundBytes
    self.samples = samples
    self.generationStatistics = generationStatistics
  }
}
public enum BenchmarkSelection {
  public static func median<T>(_ values: [T], duration: (T) -> Double) throws -> T {
    guard !values.isEmpty, values.allSatisfy({ duration($0).isFinite && duration($0) > 0 }) else {
      throw GladeCatalogError.invalid("A benchmark needs successful, finite timing samples")
    }
    let sorted = values.enumerated().sorted {
      duration($0.element) == duration($1.element)
        ? $0.offset < $1.offset : duration($0.element) < duration($1.element)
    }
    return sorted[sorted.count / 2].element
  }
  public static func batches(_ requested: [Int], capacity: Int) throws -> [Int] {
    guard !requested.isEmpty, capacity > 0, requested.allSatisfy({ (1...capacity).contains($0) })
    else {
      throw GladeCatalogError.invalid("A requested batch size exceeds the model's capacity")
    }
    return Array(Set(requested)).sorted()
  }
}
public enum BenchmarkSynthesisMode: String, Codable, CaseIterable, Sendable {
  case complete, streaming
}
private actor ConsumedAudio {
  var seconds = 0.0
  func consume(_ audio: TTSAudio) -> Double {
    seconds += audio.audioSeconds
    return seconds
  }
}
public enum GladeBenchmarks {
  public static func asr(
    model: String, directory: URL, file: URL, options: ASROptions = .init(), repetitions: Int = 3,
    progress: @escaping @Sendable (String) async -> Void = { _ in }
  ) async throws -> BenchmarkMeasurement {
    guard (1...20).contains(repetitions) else { throw GladeCatalogError.invalid("Choose 1–20 repetitions") }
    await progress("Warmup")
    _ = try await ASRRuntime.transcribe(directory: directory, file: file, options: options)
    var samples: [ASRResult] = []
    for index in 0..<repetitions {
      try Task.checkCancellation()
      await progress("ASR pass \(index+1) of \(repetitions)")
      samples.append(
        try await ASRRuntime.transcribe(directory: directory, file: file, options: options))
    }
    let median = try BenchmarkSelection.median(samples, duration: \.inferenceSeconds)
    return BenchmarkMeasurement(
      model: model, mode: "ASR", repetitions: repetitions,
      preparationSeconds: median.preparationSeconds, audioSeconds: median.audioSeconds,
      seconds: median.inferenceSeconds,
      samples: samples.map {
        BenchmarkSample(audioSeconds: $0.audioSeconds, seconds: $0.inferenceSeconds)
      })
  }
  public static func tts(
    model: String, directory: URL, texts: [String], options: SynthesisOptions = .init(),
    batches: [Int]? = nil, policies: [SynthesisMemory] = [.overlapped, .phased],
    modes: [BenchmarkSynthesisMode] = [.complete, .streaming], repetitions: Int = 3,
    progress: @escaping @Sendable (String) async -> Void = { _ in },
    receive: @escaping @Sendable (BenchmarkMeasurement) async -> Void = { _ in }
  ) async throws -> [BenchmarkMeasurement] {
    guard !texts.isEmpty, (1...20).contains(repetitions), !policies.isEmpty, !modes.isEmpty else {
      throw GladeCatalogError.invalid(
        "Supply benchmark text, delivery/memory policies and 1–20 repetitions")
    }
    let family = try TTSRuntime.family(at: directory)
    let mingBatches =
      family == .mingTTS ? try MingTTSModelBundle(directory: directory).batchSizes : nil
    let actualCapacity =
      switch family {
      case .moss: 64
      case .mossLocal: 16
      case .mingTTS: mingBatches!.last!
      case .kokoro: try KokoroModelBundle(directory: directory).vocoderBatchCapacity
      default: 1
      }
    let automatic = [1, 2, 4].filter { $0 <= actualCapacity && (mingBatches?.contains($0) ?? true) }
    let sizes = try BenchmarkSelection.batches(batches ?? automatic, capacity: actualCapacity)
    if let mingBatches, !sizes.allSatisfy(mingBatches.contains) {
      throw GladeCatalogError.invalid("This Ming bundle supports batch sizes \(mingBatches)")
    }
    var results: [BenchmarkMeasurement] = []
    // Identical text/voice/seed/request count for every configuration. The
    // factory sets the real lane cap; requested batch size is not a label.
    for mode in modes {
      for memory in policies {
        for size in sizes {
          var configuration = options
          configuration.benchmarkBatchSize = size
          configuration.memory = memory
          await progress("Warmup · \(mode.rawValue) · \(memory.rawValue) · batch \(size)")
          let started = ProcessInfo.processInfo.systemUptime
          let backend = try await TTSRuntime.makeSynthesizer(
            directory: directory, options: configuration)
          do {
            try await backend.prepare()
            let preparation = ProcessInfo.processInfo.systemUptime - started
            let session = TTSSynthesisSession(backend)
            let requests = TTSRuntime.requests(texts, options: configuration, family: family)
            _ = try await measure(session, requests: requests, memory: memory, mode: mode)
            struct Sample {
              let metrics: TTSRunMetrics
              let lanes, cache: Int?
            }
            var samples: [Sample] = []
            for index in 0..<repetitions {
              try Task.checkCancellation()
              await progress(
                "\(mode.rawValue.capitalized) · \(memory.rawValue) · batch \(size) · pass \(index+1) of \(repetitions)"
              )
              try await backend.prepare()
              let metrics = try await measure(
                session, requests: requests, memory: memory, mode: mode)
              let statistics = await (backend as? MOSSSynthesizer)?.lastSessionStatistics ?? []
              let localLanes = await (backend as? MOSSLocalSynthesizer)?.lastMaximumBatchSize
              let mingLanes = await (backend as? MingTTSSynthesizer)?.lastMaximumBatchSize
              let localCache = await (backend as? MOSSLocalSynthesizer)?.lastMaximumKVCacheBytes
              samples.append(
                Sample(
                  metrics: metrics,
                  lanes: localLanes ?? statistics.flatMap(\.batches).map(\.lanes).max()
                    ?? mingLanes,
                  cache: localCache
                    ?? statistics.flatMap(\.batches).map(\.cacheUpperBoundBytes)
                    .max()))
            }
            let selected = try BenchmarkSelection.median(
              samples, duration: { $0.metrics.wallSeconds })
            let median = selected.metrics
            try await backend.unload()
            let scope = options.phonemes ? "phonemes-to-audio" : "text-to-audio"
            let result = BenchmarkMeasurement(
              model: model, mode: "\(scope) · \(mode.rawValue) · \(memory.rawValue)",
              batchSize: size,
              repetitions: repetitions, preparationSeconds: preparation,
              audioSeconds: median.audioSeconds,
              seconds: median.wallSeconds, firstAudioSeconds: median.firstAudioSeconds,
              actualBatchSize: selected.lanes,
              cacheUpperBoundBytes: selected.cache.flatMap { $0 > 0 ? $0 : nil },
              samples: samples.map {
                BenchmarkSample(
                  audioSeconds: $0.metrics.audioSeconds, seconds: $0.metrics.wallSeconds,
                  firstAudioSeconds: $0.metrics.firstAudioSeconds, actualBatchSize: $0.lanes,
                  cacheUpperBoundBytes: $0.cache.flatMap { $0 > 0 ? $0 : nil },
                  generationStatistics: $0.metrics.generationStatistics)
              }, generationStatistics: median.generationStatistics)
            results.append(result)
            await receive(result)
          } catch {
            try? await backend.unload()
            throw error
          }
        }
      }
    }
    return results
  }
  private static func measure(
    _ session: TTSSynthesisSession, requests: [TTSRequest], memory: SynthesisMemory,
    mode: BenchmarkSynthesisMode
  ) async throws -> TTSRunMetrics {
    if mode == .complete {
      return try await session.offline(requests, execution: memory.execution) { _ in }
    }
    let buffer = try TTSPlaybackBuffer(lowWaterSeconds: 5, highWaterSeconds: 30)
    let consumed = ConsumedAudio()
    return try await session.online(requests, buffer: buffer, execution: memory.execution) {
      audio in
      // Benchmark demand consumes PCM immediately, without playback waits.
      try await buffer.updatePlaybackPosition(seconds: await consumed.consume(audio))
    }
  }
}
