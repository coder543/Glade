import AVFoundation
import Foundation
import Glade
import GladeMOSS
import MLX
import Synchronization

/// Explicit real-model qualification of the common session contract. No model
/// inference is enabled by the unit-test targets.
@main struct TTSSessionBenchmark {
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
      guard let family = option("--family"), let model = option("--model"),
        let output = option("--output")
      else {
        throw TTSError.invalidRequest(
          "tts-session-bench --family kokoro|paradee|pocket|moss --model DIR --output DIR [--online] [--phased]"
        )
      }
      let root = URL(filePath: output)
      let directory = URL(filePath: model)
      try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
      let texts: [String]
      if let path = option("--texts-json") {
        texts = try JSONDecoder().decode([String].self, from: Data(contentsOf: URL(filePath: path)))
      } else {
        let text =
          try option("--text-file").map { try String(contentsOfFile: $0, encoding: .utf8) }
          ?? option("--text") ?? "Hello, this is a test of speech synthesis."
        texts = Array(repeating: text, count: Int(option("--copies") ?? "1") ?? 1)
      }
      let backend: any TTSSynthesizing
      switch family {
      case "replay": backend = ReplaySynthesizer(file: directory)
      case "kokoro":
        backend = try KokoroSynthesizer(bundle: KokoroModelBundle(directory: directory))
      case "paradee":
        backend = try ParadeeSynthesizer(bundle: ParadeeModelBundle(directory: directory))
      case "pocket":
        backend = try PocketSynthesizer(bundle: PocketModelBundle(directory: directory))
      case "moss":
        guard let codec = option("--codec") else {
          throw TTSError.invalidRequest("MOSS requires --codec")
        }
        Memory.cacheLimit = 128 * 1024 * 1024
        var voice: MOSSVoiceConditioning?
        if let file = option("--voice-file"), let encoder = option("--voice-encoder") {
          voice = try await MOSSVoiceEncoder(
            encoderDirectory: URL(filePath: encoder), codecDirectory: URL(filePath: codec)
          )
          .prepare(
            TTSVoiceReference(audioURL: URL(filePath: file)),
            cacheDirectory: option("--voice-cache").map { URL(filePath: $0) })
        }
        let recovery = try option("--mfa").map {
          try MFATTSPrefixRecovery(bundle: MFAForcedAlignerBundle(directory: URL(filePath: $0)))
        }
        let moss = try MOSSSynthesizer(
          bundle: MOSSModelBundle(
            languageDirectory: directory, codecDirectory: URL(filePath: codec)),
          maximumBatchSize: Int(option("--batch-size") ?? "2") ?? 2, voice: voice,
          recovery: recovery,
          weightResidency: args.contains("--phased") ? .releaseForCodec : .resident,
          renderingPolicy: args.contains("--phased") ? .serial : .overlap)
        if let limit = option("--test-first-generation-limit").flatMap(Int.init) {
          try await moss.limitFirstGenerationForRecoveryTest(to: limit)
        }
        try await moss.captureGenerations { id, unit, codes, positions, finished in
          try codes.withUnsafeBytes {
            try Data($0).write(to: root.appending(path: "generation-\(id).i32"))
          }
          try json(
            ["order": unit.order, "text": unit.text, "positions": positions, "finished": finished],
            root.appending(path: "generation-\(id).json"))
        }
        backend = moss
      default: throw TTSError.invalidRequest("Unknown synthesis backend")
      }
      let online = args.contains("--online")
      let phased = args.contains("--phased")
      let execution: TTSExecutionPolicy = phased ? .phased() : .overlapped
      let prepareStart = ProcessInfo.processInfo.systemUptime
      if args.contains("--prepare-first") { try await backend.prepare() }
      let preparation = ProcessInfo.processInfo.systemUptime - prepareStart
      let session = TTSSynthesisSession(backend)
      let start = ProcessInfo.processInfo.systemUptime
      let events = Mutex<[[String: Double]]>([])
      let statuses = Mutex<[[String: Any]]>([])
      let timingUpdates = Mutex<[TTSWordTimingUpdate]>([])
      let alignment = try option("--word-timings").map { path in
        try TTSWordAlignment(mfa: MFAForcedAlignerBundle(directory: URL(filePath: path))) {
          update in
          timingUpdates.withLock { $0.append(update) }
        }
      }
      let file = Mutex<AVAudioFile?>(nil)
      let receive: @Sendable (TTSAudio) async throws -> Void = { audio in
        events.withLock {
          $0.append([
            "seconds": ProcessInfo.processInfo.systemUptime - start,
            "audio_seconds": audio.audioSeconds,
          ])
        }
        try file.withLock { file in
          let format = AVAudioFormat(
            standardFormatWithSampleRate: Double(audio.sampleRate), channels: 1)!
          if file == nil {
            file = try AVAudioFile(
              forWriting: root.appending(path: "generated.wav"), settings: format.settings)
          }
          let buffer = AVAudioPCMBuffer(
            pcmFormat: format, frameCapacity: AVAudioFrameCount(audio.pcm.count))!
          buffer.frameLength = buffer.frameCapacity
          audio.pcm.withUnsafeBufferPointer {
            buffer.floatChannelData![0].update(from: $0.baseAddress!, count: $0.count)
          }
          try file!.write(from: buffer)
        }
        print("PCM ready: \(audio.audioSeconds)s")
        fflush(stdout)
      }
      let requests = texts.map {
        TTSRequest(
          ["kokoro", "paradee"].contains(family) ? .phonemes($0) : .text($0),
          spokenText: option("--spoken-text"))
      }
      let metrics: TTSRunMetrics
      if online {
        let buffer = try TTSPlaybackBuffer(lowWaterSeconds: 5, highWaterSeconds: 20)
        let observer = Task {
          for await status in await buffer.updates() {
            statuses.withLock {
              $0.append([
                "seconds": ProcessInfo.processInfo.systemUptime - start,
                "state": String(describing: status.state),
                "buffered": status.bufferedRange.upperBound,
                "completed": status.completedThroughSeconds,
              ])
            }
            if status.state == .waitingForPlayback {
              // Functional demand test, not real-time playback or an energy measurement.
              try await Task.sleep(for: .milliseconds(250))
              try await buffer.updatePlaybackPosition(
                seconds: max(0, status.bufferedRange.upperBound - 5))
            }
          }
        }
        defer { observer.cancel() }
        metrics = try await session.online(
          requests, buffer: buffer, execution: execution, wordAlignment: alignment, receive: receive
        )
        try await observer.value
      } else {
        metrics = try await session.offline(
          requests, execution: execution, wordAlignment: alignment
        ) { chunk in try await receive(chunk.audio) }
      }
      let words = try JSONSerialization.jsonObject(
        with: JSONEncoder().encode(timingUpdates.withLock { $0 }))
      try json(
        [
          "family": family, "online": online, "phased": phased,
          "audio_seconds": metrics.audioSeconds,
          "explicit_preparation_seconds": preparation,
          "prepared_before_session": args.contains("--prepare-first"),
          "word_alignment_seconds": metrics.wordAlignmentSeconds, "word_timing_updates": words,
          "wall_seconds_including_load": metrics.wallSeconds,
          "first_audio_seconds": metrics.firstAudioSeconds ?? 0,
          "rtfx_including_load": metrics.audioSeconds / metrics.wallSeconds,
          "events": events.withLock { $0 }, "buffer_events": statuses.withLock { $0 },
        ], root.appending(path: "result.json"))
      try await backend.unload()
      print("\(metrics.audioSeconds)s audio in \(metrics.wallSeconds)s including loading")
    } catch {
      await GladeDiagnostics.flushLogs()
      FileHandle.standardError.write(Data("\(error)\n".utf8))
      exit(1)
    }
  }
  static func json(_ value: Any, _ url: URL) throws {
    try JSONSerialization.data(withJSONObject: value, options: [.prettyPrinted, .sortedKeys]).write(
      to: url)
  }
}

private actor ReplaySynthesizer: TTSSynthesizing, TTSIncrementalUnitBackend {
  let file: URL
  init(file: URL) { self.file = file }
  func prepare() {}
  func unload() {}
  func synthesize(_ request: TTSRequest) throws -> TTSAudio {
    let reader = try STTAudioFileReader(url: file, sampleRate: 24000)
    var pcm: [Float] = []
    while let part = try reader.read(seconds: 5) { pcm += part }
    return try TTSAudio(pcm: pcm, sampleRate: 24000)
  }
  func streamUnit(
    _ request: TTSRequest, receive: @escaping @Sendable (TTSAudio) async throws -> Void
  ) async throws {
    let reader = try STTAudioFileReader(url: file, sampleRate: 24000)
    while let part = try reader.read(seconds: 1.28) {
      try Task.checkCancellation()
      try await receive(try TTSAudio(pcm: part, sampleRate: 24000))
    }
  }
}
