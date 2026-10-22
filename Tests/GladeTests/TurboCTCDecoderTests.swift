import Foundation
import Testing

@testable import Glade

private struct TurboDecoderCase: Decodable {
  let name: String
  let ids: [Int]
  let text: String
}

private func turboDecoderFixture() throws -> (tokenizer: Data, cases: [TurboDecoderCase]) {
  let url = try #require(Bundle.module.url(forResource: "TurboCTCDecoder", withExtension: "json"))
  let data = try Data(contentsOf: url)
  struct Reference: Decodable { let cases: [TurboDecoderCase] }
  let root = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
  let tokenizer = try #require(root["tokenizer"])
  return (
    try JSONSerialization.data(withJSONObject: tokenizer),
    try JSONDecoder().decode(Reference.self, from: data).cases
  )
}

@Test func multilingualTurboCTCMatchesOriginalTokenizerAcrossAllSevenLanguages() throws {
  let fixture = try turboDecoderFixture()
  let decoder = try TurboCTCTokenDecoder(data: fixture.tokenizer)
  for reference in fixture.cases {
    #expect(try decoder.decode(reference.ids) == reference.text, "\(reference.name)")
  }
  #expect(throws: GraniteError.self) { try decoder.decode([Int.max]) }
}

@Test func multilingualTurboCTCTimingsJoinUtf8AndIgnoreSpecialTokenSpans() throws {
  let fixture = try turboDecoderFixture()
  let decoder = try TurboCTCTokenDecoder(data: fixture.tokenizer)
  for name in ["en", "fr", "de", "es", "pt", "it", "ja", "utf8-bytes", "special-inside-byte-run"] {
    let reference = try #require(fixture.cases.first { $0.name == name })
    let spans = reference.ids.enumerated().map { index, id in
      STTTokenTiming(
        tokenID: id, startSeconds: Double(index) * 0.08,
        endSeconds: Double(index + 1) * 0.08)
    }
    let words = try #require(try decoder.wordTimings(spans))
    #expect(
      words.map(\.text) == reference.text.split(whereSeparator: \.isWhitespace).map(String.init))
    #expect(words.allSatisfy { $0.startSeconds <= $0.endSeconds })
    if name == "utf8-bytes" {
      #expect(words.count == 1)
      #expect(words[0].startSeconds == 0)
      #expect(words[0].endSeconds == 0.4)
    }
  }
  for name in ["incomplete-bytes", "invalid-run-replaces-every-byte"] {
    let reference = try #require(fixture.cases.first { $0.name == name })
    let spans = reference.ids.map {
      STTTokenTiming(tokenID: $0, startSeconds: 0, endSeconds: 0.08)
    }
    #expect(try decoder.wordTimings(spans) == nil)
  }
  #expect(try decoder.wordTimings([]) == [])
}

@Test func multilingualTurboCTCRejectsUnsupportedDecoderContracts() throws {
  let fixture = try turboDecoderFixture()
  let original = try #require(
    JSONSerialization.jsonObject(with: fixture.tokenizer) as? [String: Any])
  var bad = original
  var decoder = try #require(bad["decoder"] as? [String: Any])
  var steps = try #require(decoder["decoders"] as? [[String: Any]])
  steps[3]["start"] = 2
  decoder["decoders"] = steps
  bad["decoder"] = decoder
  #expect(throws: GraniteError.self) {
    try TurboCTCTokenDecoder(data: JSONSerialization.data(withJSONObject: bad))
  }
  bad = original
  var model = try #require(bad["model"] as? [String: Any])
  model["byte_fallback"] = false
  bad["model"] = model
  #expect(throws: GraniteError.self) {
    try TurboCTCTokenDecoder(data: JSONSerialization.data(withJSONObject: bad))
  }
  model["byte_fallback"] = true
  var vocab = try #require(model["vocab"] as? [String: Int])
  vocab["duplicate"] = 0
  model["vocab"] = vocab
  bad["model"] = model
  #expect(throws: GraniteError.self) {
    try TurboCTCTokenDecoder(data: JSONSerialization.data(withJSONObject: bad))
  }
}
