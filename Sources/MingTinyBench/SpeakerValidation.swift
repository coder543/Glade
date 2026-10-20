import CryptoKit
import Foundation
import Glade
import GladeMingTiny

func speakerNetwork(directory: URL, bundle: URL, output: URL, nativeFrontend: Bool = false) throws {
  let sourceData = try Data(contentsOf: directory.appending(path: "speaker-reference.json"))
  let fixture = try JSONDecoder().decode(SpeakerFixture.self, from: sourceData)
  let manifestData = try Data(contentsOf: bundle.appending(path: "speaker-network.json"))
  let manifest = try JSONDecoder().decode(MingTinySpeaker.Manifest.self, from: manifestData)
  guard manifest.sourceSHA256 == fixture.model_sha256 else {
    throw TTSError.invalidRequest("Speaker reference and converted model do not match")
  }
  let model = try MingTinySpeaker(directory: bundle)
  defer { model.unload() }
  struct Row: Codable {
    let name: String
    let frames: Int
    let difference: Difference
    let passed: Bool
  }
  struct Report: Codable {
    let sourceModelSHA256: String
    let referenceSHA256: String
    let networkManifestSHA256: String
    let weightSHA256: String
    let relativeRMSTolerance: Double
    let inputMode: String
    let rows: [Row]
  }
  let tolerance = 0.001
  var rows: [Row] = []
  for sample in fixture.cases {
    guard let feature = fixture.tensors[sample.centered_fbank],
      feature.shape.count == 2, feature.shape[1] == 80,
      fixture.tensors[sample.embedding]?.shape == [1, 192]
    else { throw TTSError.invalidRequest("Unexpected CAMP+ fixture geometry") }
    let input: [Float]
    if nativeFrontend {
      let mono = try speakerMono(sample: sample, fixture: fixture, directory: directory)
      let resampled = try MingTinyReferenceAudio.resample(mono, from: sample.sample_rate, to: 16000)
      let nativeFeatures = try MingTinyReferenceAudio.speakerFeatures(resampled)
      guard nativeFeatures.frames == feature.shape[0] else {
        throw TTSError.invalidRequest("Native CAMP+ frontend changed the source feature length")
      }
      input = nativeFeatures.values
    } else {
      input = try fixture.values(sample.centered_fbank, directory: directory)
    }
    let actual = try model.embedding(features: input, frames: feature.shape[0])
    let difference = try Difference(
      actual: actual, expected: fixture.values(sample.embedding, directory: directory))
    rows.append(
      Row(
        name: sample.name, frames: feature.shape[0], difference: difference,
        passed: difference.relativeRMS <= tolerance))
  }
  func hash(_ data: Data) -> String {
    SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
  }
  let report = Report(
    sourceModelSHA256: fixture.model_sha256, referenceSHA256: hash(sourceData),
    networkManifestSHA256: hash(manifestData),
    weightSHA256: hash(try Data(contentsOf: bundle.appending(path: manifest.weights))),
    relativeRMSTolerance: tolerance,
    inputMode: nativeFrontend ? "native waveform frontend" : "source centered features", rows: rows)
  let encoder = JSONEncoder()
  encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
  let data = try encoder.encode(report)
  try data.write(to: output, options: .atomic)
  print(String(decoding: data, as: UTF8.self))
  guard !rows.isEmpty, rows.allSatisfy(\.passed) else {
    throw TTSError.invalidRequest("CAMP+ network did not match the original ONNX within tolerance")
  }
}
