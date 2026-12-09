import CryptoKit
import Darwin
import Foundation
import Glade
import GladeEarlybird
import MLX

@main struct EarlybirdBench {
  static func main() async {
    do {
      try await run()
      await ModelPreparationLog.flush()
    } catch {
      await ModelPreparationLog.flush()
      FileHandle.standardError.write(Data("\(error)\n".utf8))
      exit(1)
    }
  }
  static func run() async throws {
    func option(_ flag: String) -> String? {
      guard let index = CommandLine.arguments.firstIndex(of: flag),
        index + 1 < CommandLine.arguments.count
      else { return nil }
      return CommandLine.arguments[index + 1]
    }
    guard let model = option("--model"), let audio = option("--audio"),
      let output = option("--output")
    else {
      throw STTError.invalidBundle(
        "Use --model BUNDLE --audio WAV --output JSON [--device gpu|cpu] [--runs 3] [--seconds 5,15,30,60] [--guesses 0|2]"
      )
    }
    guard !FileManager.default.fileExists(atPath: output),
      let device = EarlybirdComputePolicy(rawValue: option("--device") ?? "gpu"),
      let encoder = EarlybirdEncoderPolicy(rawValue: option("--encoder") ?? "mlx"),
      let runs = Int(option("--runs") ?? "3"), (1...10).contains(runs),
      let guesses = Int(option("--guesses") ?? "0"), (0...2).contains(guesses)
    else { throw STTError.invalidBundle("invalid benchmark options or existing output") }
    guard let feedSamples = Int(option("--feed-samples") ?? "1280"), feedSamples > 0,
      feedSamples <= 16000
    else {
      throw STTError.invalidBundle("invalid delivery chunk size")
    }
    func footprint() -> UInt64 {
      var info = task_vm_info_data_t()
      var count = mach_msg_type_number_t(
        MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
      let status = withUnsafeMutablePointer(to: &info) { p in
        p.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
          task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
      }
      return status == KERN_SUCCESS ? info.phys_footprint : 0
    }
    let lengths = try (option("--seconds") ?? "5,15,30,60").split(separator: ",").map {
      value -> Double in
      guard let n = Double(value), n.isFinite, n > 0, n <= 81 else {
        throw STTError.invalidBundle("invalid duration")
      }
      return n
    }
    let mode = option("--mode") ?? "earlybird"
    guard ["earlybird", "earlybird-quality", "nemotron-quality", "nemotron-dual"].contains(mode)
    else {
      throw STTError.invalidBundle("invalid comparison mode")
    }
    let usesEarlybird = mode == "earlybird" || mode == "earlybird-quality"
    let cacheLimitMiB: Int?
    if let value = option("--mlx-cache-mib") {
      guard usesEarlybird, let limit = Int(value), (0...4096).contains(limit) else {
        throw STTError.invalidBundle("invalid MLX cache limit")
      }
      cacheLimitMiB = limit
      Memory.cacheLimit = limit * 1024 * 1024
    } else {
      cacheLimitMiB = nil
    }
    let qualityBundle: NemotronModelBundle?
    if mode != "earlybird" {
      guard let path = option("--quality-model") else {
        throw STTError.invalidBundle("comparison mode requires --quality-model")
      }
      qualityBundle = try NemotronModelBundle(directory: URL(filePath: path))
    } else {
      qualityBundle = nil
    }
    let quality: NemotronStreamingTranscriber? =
      mode == "earlybird-quality" || mode == "nemotron-quality"
      ? try NemotronStreamingTranscriber(bundle: qualityBundle!) : nil
    let dual: NemotronDualPreviewTranscriber? =
      mode == "nemotron-dual"
      ? try NemotronDualPreviewTranscriber(bundle: qualityBundle!) : nil
    let bundle = try EarlybirdModelBundle(directory: URL(filePath: model))
    let reader = try STTAudioFileReader(url: URL(filePath: audio), sampleRate: 16000)
    var samples: [Float] = []
    while samples.count < Int((lengths.max() ?? 0) * 16000), let part = try reader.read(seconds: 1)
    {
      samples.append(contentsOf: part)
    }
    let engine = try EarlybirdStreamingTranscriber(
      bundle: bundle, computePolicy: device, encoderPolicy: encoder, guesses: guesses)
    let started = ProcessInfo.processInfo.systemUptime
    if usesEarlybird { try await engine.prepare() }
    if let quality { try await quality.prepare() }
    if let dual { try await dual.prepare() }
    let preparation = ProcessInfo.processInfo.systemUptime - started
    var measurements: [[String: Any]] = []
    for requestedDuration in lengths {
      let count = Int(requestedDuration * 16000)
      let duration = Double(count) / 16000
      guard count > 0, count <= samples.count else {
        throw STTError.invalidBundle("audio is shorter than requested duration")
      }
      for run in 0...runs {
        if usesEarlybird { try await engine.reset() }
        if let quality { try await quality.reset() }
        if let dual { try await dual.reset() }
        var updates: [EarlybirdStreamingUpdate] = []
        var steps: [[String: Double]] = []
        var peakFootprint = footprint()
        let begin = ProcessInfo.processInfo.systemUptime
        for offset in stride(from: 0, to: count, by: feedSamples) {
          let pcm = Array(samples[offset..<min(offset + feedSamples, count)])
          let step = ProcessInfo.processInfo.systemUptime
          let next = usesEarlybird ? try await engine.process(pcm: try STTMono16kPCM(samples: pcm)) : []
          if let quality { _ = try await quality.process(pcm: try STTMono16kPCM(samples: pcm)) }
          if let dual { _ = try await dual.process(pcm: try STTMono16kPCM(samples: pcm)) }
          peakFootprint = max(peakFootprint, footprint())
          steps.append([
            "audioSeconds": Double(offset + pcm.count) / 16000,
            "seconds": ProcessInfo.processInfo.systemUptime - step,
          ])
          updates.append(contentsOf: next)
        }
        let last = usesEarlybird ? try await engine.finish() : nil
        var refinement: NemotronStreamingUpdate?
        if let quality { refinement = try await quality.finish() }
        if let dual { refinement = try await dual.finish().quality }
        let elapsed = ProcessInfo.processInfo.systemUptime - begin
        peakFootprint = max(peakFootprint, footprint())
        let mlxMemory = usesEarlybird ? Memory.snapshot() : nil
        if let last, updates.last?.audioSeconds != last.audioSeconds { updates.append(last) }
        if run == 0 { continue }
        let encoded = try JSONEncoder().encode(updates)
        measurements.append([
          "audioSeconds": duration, "seconds": elapsed, "rtfx": duration / elapsed,
          "run": run, "sampledProcessFootprintBytes": peakFootprint, "steps": steps,
          "updates": try JSONSerialization.jsonObject(with: encoded),
          "text": refinement?.text ?? last?.text ?? "",
          "qualityTokenIDs": refinement?.tokenIDs ?? [],
          "postRunMLXMemory": mlxMemory.map {
            [
              "activeBytes": $0.activeMemory, "cachedBytes": $0.cacheMemory,
              "peakActiveBytes": $0.peakMemory,
            ]
          } as Any? ?? NSNull(),
        ])
        print(
          String(
            format: "%.0f s · pass %d · %.3f s · %.2f× · %@", duration, run, elapsed,
            duration / elapsed, refinement?.text ?? last?.text ?? ""))
      }
    }
    if usesEarlybird, let snapshot = option("--snapshot") {
      try await engine.writeDiagnosticSnapshot(to: URL(filePath: snapshot))
    }
    try await engine.unload()
    if let quality { try await quality.unload() }
    if let dual { try await dual.unload() }
    let primaryRepository = qualityBundle?.repository ?? "sahilmahendrakar/Earlybird-29M"
    let primaryRevision = qualityBundle?.revision ?? bundle.revision
    var identities: [[String: String]] = []
    if usesEarlybird {
      identities.append([
        "repository": "sahilmahendrakar/Earlybird-29M", "revision": bundle.revision,
        "role": qualityBundle == nil ? "recognizer" : "preview",
      ])
    }
    if let qualityBundle {
      identities.append([
        "repository": qualityBundle.repository, "revision": qualityBundle.revision,
        "role": "authoritative",
      ])
    }
    let timingScope =
      mode == "earlybird"
      ? "Earlybird frontend, incremental encoder, full-prefix check, greedy decode and word confidence"
      : mode == "earlybird-quality"
        ? "Both independent models: Earlybird preview plus Nemotron 1.12s quality, including both frontends and decoders; no displayed-text merging"
        : mode == "nemotron-dual"
          ? "Nemotron 160ms preview plus 1.12s quality, both frontends, encoders, recurrent decoding and quality rebasing"
          : "Nemotron 1.12s quality frontend, encoder and recurrent decoding"
    var report: [String: Any] = [
      "repository": primaryRepository, "revision": primaryRevision, "models": identities,
      "date": ISO8601DateFormatter().string(from: Date()), "runtime": "Glade", "mode": mode,
      "feedSamples": feedSamples,
      "preparationSeconds": preparation,
      "timingScope":
        "Preloaded PCM; " + timingScope
        + "; includes final flush. Preparation, reset, snapshots and JSON writing excluded.",
      "audioSha256": SHA256.hash(
        data: try Data(contentsOf: URL(filePath: audio), options: .mappedIfSafe)
      ).map { String(format: "%02x", $0) }.joined(),
      "executableSha256": SHA256.hash(
        data: try Data(contentsOf: URL(filePath: CommandLine.arguments[0]), options: .mappedIfSafe)
      ).map { String(format: "%02x", $0) }.joined(),
      "measurements": measurements,
    ]
    report["memoryMeasurement"] =
      "Process physical footprint sampled after input updates and final flush; excludes unsampled internal peaks and unattributed accelerator service allocations"
    if usesEarlybird {
      report["earlybirdDevice"] = device.rawValue
      report["earlybirdEncoder"] = encoder.rawValue
      report["guesses"] = guesses
      report["mlxCacheLimitBytes"] = Memory.cacheLimit
      report["mlxCacheLimitOverridden"] = cacheLimitMiB != nil
    }
    try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
      .write(to: URL(filePath: output), options: .atomic)
  }
}
