import AVFoundation
import CoreML
import FluidAudio
import Foundation
import Synchronization

enum ParadeeControl {
  static func run(args: [String]) async throws {
    func option(_ name: String) -> String? {
      guard let i = args.firstIndex(of: name), i + 1 < args.count else { return nil }
      return args[i + 1]
    }
    guard let root = option("--models"), let reference = option("--reference"),
      let output = option("--output")
    else { throw NSError(domain: "Missing control arguments", code: 1) }
    let fixture =
      try JSONSerialization.jsonObject(with: Data(contentsOf: URL(filePath: reference)))
      as? [String: Any]
    guard let phonemes = fixture?["phonemes"] as? String else {
      throw NSError(domain: "Missing phonemes", code: 1)
    }
    let device = option("--device") ?? "cpu"
    guard ["cpu", "ane"].contains(device) else {
      throw NSError(domain: "Unsupported compute policy", code: 1)
    }
    let units: MLComputeUnits = device == "ane" ? .cpuAndNeuralEngine : .cpuOnly
    let manager = ParadeeManager(directory: URL(filePath: root), computeUnits: units)
    let peaks = Mutex<[String: UInt64]>([:])
    let sampler = Task.detached {
      while !Task.isCancelled {
        peaks.withLock { p in
          for (key, value) in Benchmark.memory() { p[key] = max(p[key, default: 0], value) }
        }
        try? await Task.sleep(for: .milliseconds(20))
      }
    }
    defer { sampler.cancel() }
    let begin = ProcessInfo.processInfo.systemUptime
    try await manager.initialize()
    var pcm = try await manager.synthesize(phonemes: phonemes, speed: 1, noiseSeed: 42)
    let loadAndWarmup = ProcessInfo.processInfo.systemUptime - begin
    var times = [Double]()
    var records = [[String: Any]]()
    var samples = 0
    let format = AVAudioFormat(standardFormatWithSampleRate: 24000, channels: 1)!
    let wave = URL(filePath: output + ".wav")
    let file = try AVAudioFile(forWriting: wave, settings: format.settings)
    func write(_ values: [Float]) throws {
      guard !values.isEmpty, values.allSatisfy({ $0.isFinite }) else {
        throw NSError(domain: "Invalid audio", code: 1)
      }
      let buffer = AVAudioPCMBuffer(
        pcmFormat: format, frameCapacity: AVAudioFrameCount(values.count))!
      buffer.frameLength = buffer.frameCapacity
      values.withUnsafeBufferPointer {
        buffer.floatChannelData![0].update(from: $0.baseAddress!, count: $0.count)
      }
      try file.write(from: buffer)
    }
    let start = ProcessInfo.processInfo.systemUptime
    if let path = option("--chunks") {
      let data =
        try JSONSerialization.jsonObject(with: Data(contentsOf: URL(filePath: path)))
        as? [String: Any]
      guard let chunks = data?["chunks"] as? [[String: Any]] else {
        throw NSError(domain: "Invalid chunk plan", code: 1)
      }
      for (i, chunk) in chunks.enumerated() {
        guard let ps = chunk["phonemes"] as? String else {
          throw NSError(domain: "Missing chunk", code: 1)
        }
        let begin = ProcessInfo.processInfo.systemUptime
        pcm = try await manager.synthesize(phonemes: ps, speed: 1, noiseSeed: UInt64(42 + i))
        times.append(ProcessInfo.processInfo.systemUptime - begin)
        try write(pcm)
        samples += pcm.count
        records.append(["index": i, "phonemes": ps, "samples": pcm.count, "seconds": times.last!])
        if (i + 1).isMultiple(of: 25) || i + 1 == chunks.count {
          FileHandle.standardOutput.write(
            Data(
              "FluidAudio Paradee \(i+1)/\(chunks.count), \(Double(samples)/24000)s audio in \(times.reduce(0,+))s\n"
                .utf8))
        }
      }
    } else {
      for _ in 0..<(Int(option("--runs") ?? "5") ?? 5) {
        let begin = ProcessInfo.processInfo.systemUptime
        pcm = try await manager.synthesize(phonemes: phonemes, speed: 1, noiseSeed: 42)
        times.append(ProcessInfo.processInfo.systemUptime - begin)
      }
      try write(pcm)
      samples = pcm.count
    }
    let elapsed = records.isEmpty ? times.sorted()[times.count / 2] : times.reduce(0, +)
    let report: [String: Any] = [
      "runtime": "FluidAudio Paradee",
      "source_revision": "0c0f113e8db4b862b19a99ce9fd7c9da73324f5f",
      "compute_policy": device, "precision": "int8", "load_and_warmup_seconds": loadAndWarmup,
      "seconds": times, "synthesis_seconds": elapsed, "audio_seconds": Double(samples) / 24000,
      "rtfx": Double(samples) / 24000 / elapsed,
      "wall_seconds_with_wav": ProcessInfo.processInfo.systemUptime - start,
      "chunks": records, "sampled_peak_memory": peaks.withLock { $0 },
    ]
    try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
      .write(to: URL(filePath: output))
    print(
      "FluidAudio Paradee \(Double(samples)/24000)s in \(elapsed)s, \(Double(samples)/24000/elapsed)x"
    )
    await manager.cleanup()
  }
}
