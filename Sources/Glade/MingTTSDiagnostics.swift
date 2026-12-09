import Foundation

package enum MingTTSDiagnostics {
  package static func verifyFrontend(directory: URL, reference: URL) throws -> Int {
    struct Reference: Decodable {
      struct Case: Decodable {
        let text, language, task: String
        let controls: [String: String]?
        let fragments: [String]
        let prompt_ids: [[Int]]
      }
      let prepared_text: [Case]
    }
    let fixtures = try JSONDecoder().decode(Reference.self, from: Data(contentsOf: reference))
    let frontend = try MingTTSTextProcessor(directory: directory.appending(path: "frontend"))
    let prompt = try MingTTSPrompt(
      tokenizerData: Data(contentsOf: directory.appending(path: "tokenizer.json")))
    for row in fixtures.prepared_text {
      let task: MingTTSTask
      switch row.task {
      case "TTS": task = .speech
      case "STYLE": task = .voiceDesign(row.controls?["style"] ?? "")
      default: throw TTSError.invalidRequest("Unknown Ming frontend fixture task")
      }
      guard let language = GladeLanguage(identifier: row.language) else {
        throw TTSError.invalidRequest("Invalid fixture language: \(row.language)")
      }
      let fragments = try frontend.fragments(row.text, task: task, language: language)
      guard fragments == row.fragments else {
        throw TTSError.invalidRequest(
          "Ming frontend differs for \(row.language) \(row.text): \(fragments) versus \(row.fragments)"
        )
      }
      let ids = try fragments.map {
        try prompt.input(text: $0, language: language, task: task).ids
      }
      guard ids == row.prompt_ids else {
        throw TTSError.invalidRequest(
          "Ming normalized prompt IDs differ for \(row.language) \(row.text)")
      }
    }
    return fixtures.prepared_text.count
  }
  package static func verifySpectrum(directory: URL) throws -> Double {
    struct Reference: Decodable {
      struct Tensor: Decodable {
        let path: String
        let shape: [Int]
      }
      let fft: [String: Tensor]
    }
    let reference = try JSONDecoder().decode(
      Reference.self, from: Data(contentsOf: directory.appending(path: "reference.json")))
    guard let spectrum = reference.fft["spectrum"], let waveform = reference.fft["waveform"],
      spectrum.shape.count == 3, spectrum.shape[0] == 1, spectrum.shape[1] == 3530
    else {
      throw TTSError.invalidRequest("Invalid Ming spectral fixture")
    }
    let input = try ParakeetFeatures.floats(directory.appending(path: "fixture/" + spectrum.path))
    let expected = try ParakeetFeatures.floats(
      directory.appending(path: "fixture/" + waveform.path))
    let actual = try MingTTSSignal().overlap(spectrum: input, frames: spectrum.shape[2])
    let rms = try relativeRMS(actual, expected)
    guard rms < 2e-6 else {
      throw TTSError.invalidRequest("Ming ISTFT differs from upstream: \(rms)")
    }
    return rms
  }
  static func relativeRMS(_ actual: [Float], _ expected: [Float]) throws -> Double {
    guard !actual.isEmpty, actual.count == expected.count,
      actual.allSatisfy(\.isFinite), expected.allSatisfy(\.isFinite)
    else {
      throw TTSError.invalidRequest("Invalid Ming numerical comparison")
    }
    let error = zip(actual, expected).reduce(0.0) { $0 + pow(Double($1.0 - $1.1), 2) }
    let reference = expected.reduce(0.0) { $0 + Double($1) * Double($1) }
    return sqrt(error / max(1e-30, reference))
  }
}
