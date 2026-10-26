import CryptoKit
import Foundation
import Glade
import GladeMingTiny

struct SpeakerFixture: Decodable {
  struct Tensor: Decodable {
    let file, sha256: String
    let shape: [Int]
  }
  struct Case: Decodable {
    let name, input, mono, resampled, centered_fbank, embedding: String
    let sample_rate, channels: Int
  }
  let cases: [Case]
  let tensors: [String: Tensor]
  let model_sha256: String

  func values(_ key: String, directory: URL) throws -> [Float] {
    guard let tensor = tensors[key], !tensor.file.contains("/"),
      tensor.shape.allSatisfy({ (1...10_000_000).contains($0) })
    else { throw TTSError.invalidRequest("Invalid speaker fixture tensor") }
    let data = try Data(contentsOf: directory.appending(path: tensor.file))
    let hash = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    guard hash == tensor.sha256, data.count.isMultiple(of: 4),
      Double(data.count / 4) == tensor.shape.reduce(1.0, { $0 * Double($1) })
    else { throw TTSError.invalidRequest("Speaker fixture bytes do not match manifest") }
    return stride(from: 0, to: data.count, by: 4).map { offset in
      data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: offset, as: Float.self) }
    }
  }
}

struct Difference: Codable {
  let count: Int
  let relativeRMS, maximumAbsolute: Double
  init(actual: [Float], expected: [Float]) throws {
    guard actual.count == expected.count, !actual.isEmpty,
      actual.allSatisfy(\.isFinite), expected.allSatisfy(\.isFinite)
    else { throw TTSError.invalidRequest("Invalid numerical comparison") }
    var squared = 0.0
    var energy = 0.0
    var maximum = 0.0
    for (a, b) in zip(actual, expected) {
      let error = Double(a) - Double(b)
      squared += error * error
      energy += Double(b) * Double(b)
      maximum = max(maximum, abs(error))
    }
    count = actual.count
    relativeRMS = sqrt(squared / max(energy, 1e-30))
    maximumAbsolute = maximum
  }
}

func speakerMono(
  sample: SpeakerFixture.Case, fixture: SpeakerFixture, directory: URL
) throws -> [Float] {
  let input = try fixture.values(sample.input, directory: directory)
  guard (1...32).contains(sample.channels), input.count.isMultiple(of: sample.channels) else {
    throw TTSError.invalidRequest("Invalid fixture channels")
  }
  let length = input.count / sample.channels
  return (0..<length).map { i in
    (0..<sample.channels).reduce(Float(0)) { $0 + input[$1 * length + i] }
      / Float(sample.channels)
  }
}

private func speakerFrontend(directory: URL, output: URL) throws {
  let data = try Data(contentsOf: directory.appending(path: "speaker-reference.json"))
  let fixture = try JSONDecoder().decode(SpeakerFixture.self, from: data)
  func values(_ key: String) throws -> [Float] {
    try fixture.values(key, directory: directory)
  }
  struct Row: Codable {
    let name: String
    let mono, resampling, features: Difference
  }
  var rows: [Row] = []
  for sample in fixture.cases {
    let mono = try speakerMono(sample: sample, fixture: fixture, directory: directory)
    let resampled = try MingTinyReferenceAudio.resample(mono, from: sample.sample_rate, to: 16000)
    let features = try MingTinyReferenceAudio.speakerFeatures(resampled)
    rows.append(
      try Row(
        name: sample.name, mono: Difference(actual: mono, expected: values(sample.mono)),
        resampling: Difference(actual: resampled, expected: values(sample.resampled)),
        features: Difference(actual: features.values, expected: values(sample.centered_fbank))))
  }
  let encoder = JSONEncoder()
  encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
  try encoder.encode(rows).write(to: output, options: .atomic)
  print(String(decoding: try encoder.encode(rows), as: UTF8.self))
}

@main
struct MingTinyBench {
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
    let args = Array(CommandLine.arguments.dropFirst())
    if args.first == "--render" {
      try await renderTiny(arguments: Array(args.dropFirst()))
    } else if args.first == "--benchmark" {
      try await benchmarkTiny(arguments: Array(args.dropFirst()))
    } else if args.first == "--model" {
      try await benchmarkTiny(arguments: args)
    } else if args.count == 6,
      ["--speaker-network-reference", "--speaker-pipeline-reference"].contains(args[0]),
      args[2] == "--speaker-bundle", args[4] == "--output"
    {
      try speakerNetwork(
        directory: URL(filePath: args[1]), bundle: URL(filePath: args[3]),
        output: URL(filePath: args[5]), nativeFrontend: args[0] == "--speaker-pipeline-reference")
    } else if args.count == 4, args[0] == "--speaker-frontend-reference", args[2] == "--output" {
      try speakerFrontend(directory: URL(filePath: args[1]), output: URL(filePath: args[3]))
    } else if args.count == 4, args[0] == "--language-primitives-reference", args[2] == "--output" {
      try languagePrimitives(directory: URL(filePath: args[1]), output: URL(filePath: args[3]))
    } else if [6, 8].contains(args.count), args[0] == "--language-reference",
      args[2] == "--language-bundle", args[4] == "--output",
      args.count == 6 || args[6] == "--w4-reference"
    {
      try languageReference(
        directory: URL(filePath: args[1]), bundle: URL(filePath: args[3]),
        output: URL(filePath: args[5]),
        w4Directory: args.count == 8 ? URL(filePath: args[7]) : nil)
    } else if args.count == 6, args[0] == "--audio-reference",
      args[2] == "--bundle", args[4] == "--output"
    {
      try await audioReference(
        directory: URL(filePath: args[1]), bundle: URL(filePath: args[3]),
        output: URL(filePath: args[5]))
    } else if args.count == 6, args[0] == "--verify-reference",
      args[2] == "--bundle", args[4] == "--output"
    {
      try await verifyReference(
        directory: URL(filePath: args[1]), bundle: URL(filePath: args[3]),
        output: URL(filePath: args[5]))
    } else {
      throw TTSError.invalidRequest(
        """
        Usage: ming-tiny-bench --speaker-frontend-reference DIRECTORY --output FILE.json
        or: ming-tiny-bench --speaker-network-reference DIRECTORY --speaker-bundle DIRECTORY --output FILE.json
        or: ming-tiny-bench --speaker-pipeline-reference DIRECTORY --speaker-bundle DIRECTORY --output FILE.json
        or: ming-tiny-bench --language-primitives-reference DIRECTORY --output FILE.json
        or: ming-tiny-bench --language-reference DIRECTORY --language-bundle DIRECTORY --output FILE.json [--w4-reference DIRECTORY]
        or: ming-tiny-bench --audio-reference DIRECTORY --bundle DIRECTORY --output FILE.json
        or: ming-tiny-bench --verify-reference DIRECTORY --bundle DIRECTORY --output FILE.json
        or: ming-tiny-bench --benchmark --model DIRECTORY --output FILE.json [--voice US_James | --voice-file AUDIO --voice-transcript TEXT] [--text TEXT] [--runs 3] [--seed 1234] [--policy phased|overlapped] [--device ane|gpu]
        """)
    }
  }
}
