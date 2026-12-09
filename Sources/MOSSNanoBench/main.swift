import AVFoundation
import Darwin
import Foundation
import Glade
import GladeMOSS
import MLX
import os

@main struct NanoBench {
  static func main() async throws {
    do {
      try await run()
      await GladeDiagnostics.flushLogs()
    } catch {
      await GladeDiagnostics.flushLogs()
      throw error
    }
  }
  static func run() async throws {
    func option(_ name: String) -> String? {
      guard let i = CommandLine.arguments.firstIndex(of: name), i + 1 < CommandLine.arguments.count
      else { return nil }
      return CommandLine.arguments[i + 1]
    }
    guard let model = option("--model"), let output = option("--output") else {
      throw TTSError.invalidRequest(
        "Use --model BUNDLE --output DIRECTORY [--fixture DIRECTORY] [--device ane|gpu|cpu] [--codes]"
      )
    }
    let directory = URL(filePath: model)
    let destination = URL(filePath: output)
    try FileManager.default.createDirectory(at: destination, withIntermediateDirectories: true)
    let policy = option("--device").flatMap(MOSSCodecComputePolicy.init(rawValue:))
    if let fixture = option("--tokens-fixture") {
      let count = try MOSSNanoModelBundle(directory: directory).checkTokenizer(
        fixture: URL(filePath: fixture))
      print("Exact upstream token IDs matched for \(count) multilingual/normalization cases")
      return
    }
    let fixture = option("--fixture").map { URL(filePath: $0) }
    var reference: [Int32] = []
    if let fixture,
      FileManager.default.fileExists(atPath: fixture.appending(path: "voice.safetensors").path)
    {
      let voice = try loadArrays(url: fixture.appending(path: "voice.safetensors"))
      reference = voice["codes"]!.transposed(1, 2, 0).asType(.int32).asArray(Int32.self)
    }
    if let encoder = option("--voice-encoder"), let fixture {
      let voice = try loadArrays(url: fixture.appending(path: "voice.safetensors"))
      let start = ProcessInfo.processInfo.systemUptime
      let result = try await MOSSNanoVoiceEncoder(
        encoderDirectory: URL(filePath: encoder), codecDirectory: directory.appending(path: "codec")
      )
      .check(
        voice["waveform"]!.transposed(0, 2, 1).asArray(Float.self),
        expected: voice["encoder_hidden"]!.asArray(Float.self), codes: reference)
      let bytes = try JSONSerialization.data(
        withJSONObject: ["voice": result, "seconds": ProcessInfo.processInfo.systemUptime - start],
        options: [.prettyPrinted, .sortedKeys])
      try bytes.write(to: destination.appending(path: "result.json"))
      print(String(decoding: bytes, as: UTF8.self))
      return
    }
    let profile = Profile()
    let backend = try MOSSNanoSynthesizer(
      bundle: MOSSNanoModelBundle(directory: directory),
      voiceConditioning: try MOSSNanoVoiceConditioning(codes: reference),
      computePolicy: policy,
      timing: { name, seconds in
        profile.record(name, seconds)
        if name.hasPrefix("prepare/") { print(name, String(format: "%.2f s", seconds)) }
      })
    let start = ProcessInfo.processInfo.systemUptime
    try await backend.prepare()
    var result: [String: Any] = [
      "preparation_seconds": ProcessInfo.processInfo.systemUptime - start,
      "device": policy?.rawValue ?? "metadata",
    ]
    if let fixture {
      let data = try loadArrays(url: fixture.appending(path: "language.safetensors"))
      let spec =
        try JSONSerialization.jsonObject(
          with: Data(contentsOf: fixture.appending(path: "fixture.json"))) as! [String: Any]
      let global = data["global_hidden"]!
      let count = global.dim(1)
      result["language"] = try await backend.checkLanguage(
        text: spec["text"] as! String, rows: data["rows"]!.asType(.int32).asArray(Int32.self),
        globalExpected: global[0..., (count - 1)..<count, 0...].asArray(Float.self),
        localInputs: data["local_inputs"]!.asArray(Float.self),
        localExpected: data["local_hidden"]!.asArray(Float.self))
    }
    if let ready = option("--ready-file") { try Data().write(to: URL(filePath: ready)) }
    if let gate = option("--run-gate") {
      while !FileManager.default.fileExists(atPath: gate) {
        try await Task.sleep(for: .milliseconds(100))
        try Task.checkCancellation()
      }
    }
    if CommandLine.arguments.contains("--codes"), let fixture {
      let decoder = try MOSSAudioDecoder(
        directory: directory.appending(path: "codec"), computePolicy: policy)
      try await decoder.prepare()
      let values = try loadArrays(url: fixture.appending(path: "codes.safetensors"))["codes"]!
      let codes = values.asType(.int32).asArray(Int32.self)
      let began = ProcessInfo.processInfo.systemUptime
      let pcm = try await decoder.decode(codes: codes)
      result["codec_seconds"] = ProcessInfo.processInfo.systemUptime - began
      let expected = try loadArrays(url: fixture.appending(path: "waveform.safetensors"))[
        "waveform"]!.transposed(0, 2, 1).asArray(Float.self)
      guard expected.count == pcm.count else {
        throw TTSError.invalidRequest("Codec waveform shape differs")
      }
      let delta = zip(pcm, expected).reduce(0.0) { $0 + pow(Double($1.0 - $1.1), 2) }
      result["codec_relative_rms"] = sqrt(
        delta / expected.reduce(0.0) { $0 + Double($1) * Double($1) })
      result["audio_seconds"] = Double(pcm.count) / 96000
      try write(pcm, to: destination.appending(path: "codec.wav"))
      try await decoder.unload()
    } else if !CommandLine.arguments.contains("--check-only") {
      let text =
        option("--text")
        ?? "Sunlight pours through the trees. A gentle breeze moves across the clearing. Welcome to Glade."
      let session = TTSSynthesisSession(backend)
      let runs = Int(option("--runs") ?? "3") ?? 0
      guard (1...20).contains(runs) else {
        throw TTSError.invalidRequest("Use 1–20 measurement runs")
      }
      let streaming = CommandLine.arguments.contains("--stream")
      var passes: [(metrics: TTSRunMetrics, pcm: [Float], profile: [String: Double])] = []
      for pass in 0...runs {
        let signposter = OSSignposter(subsystem: "Glade", category: "Nano")
        let interval = signposter.beginInterval("Synthesis")
        defer { signposter.endInterval("Synthesis", interval) }
        profile.reset()
        let collector = AudioCollector()
        let request = TTSRequest(.text(text))
        let metrics: TTSRunMetrics
        if streaming {
          let buffer = try TTSPlaybackBuffer(lowWaterSeconds: 300, highWaterSeconds: 600)
          metrics = try await session.online([request], buffer: buffer) {
            await collector.append($0.pcm)
          }
        } else {
          metrics = try await session.offline([request]) { await collector.append($0.audio.pcm) }
        }
        if pass > 0 { passes.append((metrics, await collector.values, profile.snapshot())) }
      }
      let median = passes.sorted { $0.metrics.wallSeconds < $1.metrics.wallSeconds }[runs / 2]
      result["warm_runs"] = runs
      result["streaming"] = streaming
      result["generation_seconds"] = median.metrics.wallSeconds
      result["audio_seconds"] = median.metrics.audioSeconds
      result["first_audio_seconds"] = median.metrics.firstAudioSeconds
      result["rtfx"] = median.metrics.audioSeconds / median.metrics.wallSeconds
      result["transformer_seconds"] = median.profile
      result["memory_bytes"] = memory()
      result["passes_seconds"] = passes.map { $0.metrics.wallSeconds }
      try write(median.pcm, to: destination.appending(path: "speech.wav"))
    }
    try await backend.unload()
    let bytes = try JSONSerialization.data(
      withJSONObject: result, options: [.prettyPrinted, .sortedKeys])
    try bytes.write(to: destination.appending(path: "result.json"))
    print(String(decoding: bytes, as: UTF8.self))
  }
  static func write(_ pcm: [Float], to url: URL) throws {
    let format = AVAudioFormat(standardFormatWithSampleRate: 48000, channels: 2)!
    var settings = format.settings
    settings.removeValue(forKey: AVLinearPCMIsNonInterleaved)
    let file = try AVAudioFile(forWriting: url, settings: settings)
    let buffer = AVAudioPCMBuffer(
      pcmFormat: format, frameCapacity: AVAudioFrameCount(pcm.count / 2))!
    buffer.frameLength = buffer.frameCapacity
    for frame in 0..<pcm.count / 2 {
      for channel in 0..<2 { buffer.floatChannelData![channel][frame] = pcm[frame * 2 + channel] }
    }
    try file.write(from: buffer)
  }
  static func memory() -> [String: UInt64] {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(
      MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
    let status = withUnsafeMutablePointer(to: &info) { pointer in
      pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
        task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
      }
    }
    guard status == KERN_SUCCESS else { return [:] }
    let neural = UInt64(max(0, info.ledger_tag_neural_nofootprint_total))
    return [
      "resident": info.resident_size, "physical_footprint": info.phys_footprint,
      "neural_nofootprint": neural, "accounted_footprint": info.phys_footprint + neural,
    ]
  }
}

private actor AudioCollector {
  var values: [Float] = []
  func append(_ pcm: [Float]) { values += pcm }
}
private final class Profile: @unchecked Sendable {
  private let lock = NSLock()
  private var seconds: [String: Double] = [:]
  func record(_ name: String, _ value: Double) {
    lock.withLock { seconds[name, default: 0] += value }
  }
  func reset() { lock.withLock { seconds.removeAll() } }
  func snapshot() -> [String: Double] { lock.withLock { seconds } }
}
