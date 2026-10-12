import Foundation
import Testing

@testable import Glade

#if os(macOS)
  private let runMisakiReference =
    ProcessInfo.processInfo.environment["GLADE_RUN_MISAKI_REFERENCE_TESTS"] == "1"

  @Test(
    .enabled(
      if: runMisakiReference, "Explicit original-model qualification; disabled for routine tests"))
  func misakiTokenizerAndTrainedTaggerMatchOriginalSpacy() throws {
    let directory = URL(
      filePath: try #require(ProcessInfo.processInfo.environment["GLADE_MISAKI_DIRECTORY"]))
    struct Configuration: Decodable {
      let tokenizer: MisakiTokenizer.Configuration
      let pos_labels: [String]
      let hash_seeds: [UInt64]
    }
    struct Reference: Decodable {
      struct Token: Decodable {
        let text, whitespace, tag: String
        let features: [String]
        let buckets: [[Int]]
      }
      let text: String
      let tokens: [Token]
    }
    let config = try JSONDecoder().decode(
      Configuration.self, from: Data(contentsOf: directory.appending(path: "metadata.json")))
    let tokenizer = try MisakiTokenizer(configuration: config.tokenizer)
    let tagger = try MisakiPOSTagger(
      tensors: MisakiTensors(directory: directory), labels: config.pos_labels,
      seeds: config.hash_seeds)
    let fixtures = try JSONDecoder().decode(
      [Reference].self, from: Data(contentsOf: directory.appending(path: "pos-fixtures.json")))
    for fixture in fixtures {
      let tokens = tokenizer.tokenize(fixture.text)
      #expect(tokens.map(\.text) == fixture.tokens.map(\.text), "Tokenization: \(fixture.text)")
      #expect(
        tokens.map(\.whitespace) == fixture.tokens.map(\.whitespace), "Whitespace: \(fixture.text)")
      for (token, expected) in zip(tokens, fixture.tokens) {
        let features = tokenizer.features(token)
        #expect(features.map(String.init) == expected.features, "Features: \(token.text)")
        let sizes = [5000, 1000, 2500, 2500, 50, 50]
        for i in 0..<6 {
          #expect(
            MisakiHash.buckets(features[i], seed: config.hash_seeds[i], rows: sizes[i])
              == expected.buckets[i], "Hash: \(token.text)")
        }
      }
      #expect(
        tagger.tag(tokens, tokenizer: tokenizer) == fixture.tokens.map(\.tag),
        "POS: \(fixture.text)")
    }
  }

  @Test(
    .enabled(
      if: runMisakiReference, "Explicit original-model qualification; disabled for routine tests"))
  func misakiBARTAndFullEnglishPipelineMatchOriginalModels() throws {
    let directory = URL(
      filePath: try #require(ProcessInfo.processInfo.environment["GLADE_MISAKI_DIRECTORY"]))
    struct BARTReference: Decodable {
      let word, phonemes: String
      let ids: [Int]
      let encoder, first_logits: [Float]
    }
    struct G2PReference: Decodable {
      struct Token: Decodable {
        let text, tag, whitespace: String
        let phonemes: String?
      }
      let text, phonemes: String
      let tokens: [Token]
    }
    let frontend = try MisakiEnglishPipeline(directory: directory)
    for reference in try JSONDecoder().decode(
      [BARTReference].self, from: Data(contentsOf: directory.appending(path: "bart-fixtures.json")))
    {
      let result = try frontend.fallback.generate(reference.word) { name, actual in
        let expected = name == "encoder" ? reference.encoder : reference.first_logits
        #expect(actual.count == expected.count)
        let error = zip(actual, expected).reduce(0.0) { $0 + pow(Double($1.0) - Double($1.1), 2) }
        let power = expected.reduce(0.0) { $0 + pow(Double($1), 2) }
        #expect(sqrt(error / max(1e-30, power)) < 1e-4, "Numerics: \(reference.word) · \(name)")
      }
      #expect(result.ids == reference.ids, "BART: \(reference.word)")
      #expect(result.phonemes == reference.phonemes, "BART: \(reference.word)")
    }
    for reference in try JSONDecoder().decode(
      [G2PReference].self, from: Data(contentsOf: directory.appending(path: "g2p-fixtures.json")))
    {
      let result = try frontend.phonemize(reference.text)
      #expect(result.phonemes == reference.phonemes, "G2P: \(reference.text)")
      #expect(result.tokens.count == reference.tokens.count)
      for (index, pair) in zip(result.tokens, reference.tokens).enumerated() {
        #expect(
          pair.0.text == pair.1.text && pair.0.whitespace == pair.1.whitespace
            && pair.0.phonemes == pair.1.phonemes,
          "Token \(index): \(pair.0.text) · \(pair.0.phonemes ?? "nil") / \(pair.1.phonemes ?? "nil")"
        )
      }
    }
    struct ChunkReference: Decodable {
      struct Chunk: Decodable { let text, phonemes: String }
      let text: String
      let chunks: [Chunk]
    }
    let phonemizer = try MisakiPhonemizer(directory: directory)
    for reference in try JSONDecoder().decode(
      [ChunkReference].self,
      from: Data(contentsOf: directory.appending(path: "chunk-fixtures.json")))
    {
      let chunks: [MisakiPhonemizer.Unit]
      do { chunks = try phonemizer.plan(reference.text, capacity: 510) } catch {
        Issue.record("Chunk planning: \(reference.text.prefix(80)) · \(error)")
        continue
      }
      #expect(
        chunks.map(\.text) == reference.chunks.map(\.text),
        "Chunk text: \(reference.text.prefix(80))")
      #expect(
        chunks.map(\.phonemes) == reference.chunks.map(\.phonemes),
        "Chunk phonemes: \(reference.text.prefix(80))")
      if reference.text.count > 5_000 {
        let shortChunks = try phonemizer.plan(reference.text, capacity: 94)
        #expect(shortChunks.allSatisfy { $0.phonemes.unicodeScalars.count <= 94 })
        let expected = reference.chunks.map(\.phonemes).joined().filter { !$0.isWhitespace }
        #expect(shortChunks.map(\.phonemes).joined().filter { !$0.isWhitespace } == expected)
        var source = reference.text[...]
        for chunk in shortChunks {
          source = source.drop(while: \.isWhitespace)
          try #require(source.hasPrefix(chunk.text), "Chunk must preserve its exact source text")
          source = source.dropFirst(chunk.text.count)
        }
        #expect(source.allSatisfy { $0.isWhitespace })
      }
    }
  }
#endif
