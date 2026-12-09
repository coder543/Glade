import Foundation
import Testing

@testable import Glade

private struct TinyStringList: Decodable {
  let values: [String]
  init(from decoder: Decoder) throws {
    let container = try decoder.singleValueContainer()
    if let value = try? container.decode(String.self) {
      values = [value]
    } else {
      values = try container.decode([String].self)
    }
  }
}

private struct TinyFrontendFixture: Decodable {
  struct Request: Decodable {
    let task, text: String
    let target_language, speed, pitch, volume, emotion, dialect, style, ip, instruction: String?
    let prompt_wav, prompt_text: TinyStringList?

    func nativeTask() throws -> MingTinyTask {
      switch task {
      case "seed", "multilingual": return .speech
      case "paralinguistic": return .paralinguistic
      case "podcast": return .podcast
      case "ip": return .voice(try #require(ip))
      case "voice_design": return .voiceDesign(try #require(style))
      case "freeform": return .instruction(try #require(instruction))
      case "emotion":
        return .emotion(
          try #require(
            MingTinyTask.Emotion.allCases.first {
              String(describing: $0) == emotion || $0.rawValue == emotion
            }))
      case "dialect":
        return .dialect(
          try #require(
            MingTinyTask.Dialect.allCases.first {
              String(describing: $0) == dialect || $0.rawValue == dialect
            }))
      case "basic":
        return .attributes(
          speed: try #require(MingTinyTask.Speed(rawValue: speed ?? "")),
          pitch: try #require(MingTinyTask.Level(rawValue: pitch ?? "")),
          volume: try #require(MingTinyTask.Level(rawValue: volume ?? "")))
      default: throw TTSError.invalidRequest("Unknown task in the upstream fixture")
      }
    }
  }
  struct Resolved: Decodable {
    let task, text, conditioning: String
    let instruction, prompt_text, target_language: String?
    let include_target_language: Bool
  }
  struct Case: Decodable {
    let id: String
    let request: Request
    let resolved: Resolved
    let prompt_latent_tokens: Int
    let seed: UInt64
    let ids, speaker_positions: [Int]
    let generation_frame_bounds: [Int]?
  }
  struct Tokenization: Decodable {
    let text: String
    let ids: [Int]
  }
  let cases: [Case]
  let tokenization: [Tokenization]
}

private func tinyFixtureData(_ name: String) throws -> Data {
  let url = try #require(Bundle.module.url(forResource: name, withExtension: "json"))
  return try Data(contentsOf: url)
}

@Test func mingTinyTokenizerMatchesUpstreamUnicodeAndControlBoundaries() throws {
  let fixture = try JSONDecoder().decode(
    TinyFrontendFixture.self, from: tinyFixtureData("ming-tiny-frontend"))
  let prompt = try MingTinyPrompt(tokenizerData: tinyFixtureData("ming-tiny-tokenizer"))
  #expect(fixture.tokenization.count == 59)
  for sample in fixture.tokenization {
    #expect(try prompt.encode(sample.text) == sample.ids, "\(sample.text)")
  }
  #expect(try prompt.encode("") == [])
}

@Test func mingTinyAllReleasedTasksMatchUpstreamPromptFixtures() throws {
  let fixture = try JSONDecoder().decode(
    TinyFrontendFixture.self, from: tinyFixtureData("ming-tiny-frontend"))
  let prompt = try MingTinyPrompt(tokenizerData: tinyFixtureData("ming-tiny-tokenizer"))
  #expect(fixture.cases.count == 40)
  for sample in fixture.cases {
    let request = sample.request
    let resolved = try MingTinyResolvedTask.resolve(
      task: request.nativeTask(), text: request.text,
      targetLanguage: request.target_language.flatMap(GladeLanguage.init(identifier:)),
      referenceCount: request.prompt_wav?.values.count ?? 0,
      referenceTranscripts: request.prompt_text?.values)
    #expect(resolved.name == sample.resolved.task, "\(sample.id)")
    #expect(resolved.text == sample.resolved.text, "\(sample.id)")
    #expect(resolved.instruction == sample.resolved.instruction, "\(sample.id)")
    #expect(resolved.referenceTranscript == sample.resolved.prompt_text, "\(sample.id)")
    #expect(resolved.targetLanguage == sample.resolved.target_language, "\(sample.id)")
    #expect(
      resolved.includesTargetLanguage == sample.resolved.include_target_language, "\(sample.id)")
    #expect(resolved.conditioning.rawValue == sample.resolved.conditioning, "\(sample.id)")
    #expect(resolved.defaultSeed == sample.seed, "\(sample.id)")
    let bounds = sample.generation_frame_bounds ?? [13, 250]
    #expect(resolved.minimumDecodeSteps == bounds[0], "\(sample.id)")
    #expect(resolved.maximumDecodeSteps == bounds[1], "\(sample.id)")
    let input = try prompt.input(resolved, referenceFrames: sample.prompt_latent_tokens)
    #expect(input.ids == sample.ids, "\(sample.id)")
    #expect(input.speakerPositions == sample.speaker_positions, "\(sample.id)")
    #expect(
      input.acousticStart
        == (sample.prompt_latent_tokens > 0 ? sample.ids.count - sample.prompt_latent_tokens : nil),
      "\(sample.id)")
  }
}

@Test func mingTinyRejectsMismatchedTaskReferencesAndControls() throws {
  let invalid: [(MingTinyTask, String?, Int, [String]?)] = [
    (.speech, "en", 0, nil),
    (.speech, "en", 1, nil),
    (.speech, "en", 2, ["one", "two"]),
    (.speech, nil, 1, ["one"]),
    (.speech, "it", 1, ["one"]),
    (.paralinguistic, "ja", 1, ["one"]),
    (.voice("US_James"), nil, 1, nil),
    (.voice("US_James"), "en", 0, nil),
    (.voice(""), nil, 0, nil),
    (.voiceDesign(" "), nil, 0, nil),
    (.emotion(.happy), nil, 0, nil),
    (.emotion(.happy), nil, 1, ["unused"]),
    (.attributes(speed: .slow, pitch: .high, volume: .medium), nil, 0, nil),
    (.instruction(""), nil, 0, nil),
    (.instruction("Speak clearly"), nil, 2, nil),
    (.instruction("Speak clearly"), nil, 1, ["unused"]),
    (.podcast, "en", 2, ["one", "two"]),
    (.podcast, nil, 1, ["one"]),
    (.podcast, nil, 2, ["one"]),
  ]
  for (task, language, count, transcripts) in invalid {
    #expect(throws: (any Error).self) {
      try MingTinyResolvedTask.resolve(
        task: task, text: "Hello.", targetLanguage: language.flatMap(GladeLanguage.init(identifier:)),
        referenceCount: count, referenceTranscripts: transcripts)
    }
  }
  for text in [
    "speaker_1: Hello.", "speaker_1: \nspeaker_2: Hi.", "Hello.\nspeaker_2: Hi.",
    "speaker_0: Hello.\nspeaker_2: Hi.", "speaker_3: Hello.\nspeaker_2: Hi.",
  ] {
    #expect(throws: (any Error).self) {
      try MingTinyResolvedTask.resolve(
        task: .podcast, text: text, targetLanguage: nil,
        referenceCount: 2, referenceTranscripts: ["one", "two"])
    }
  }
}

@Test func mingTinyPodcastBudgetsCountScalarsAndPreserveTurnOrder() throws {
  let text = "speaker_٢: b\u{1E}speaker_١: " + String(repeating: "a\u{301}", count: 5)
  let resolved = try MingTinyResolvedTask.resolve(
    task: .podcast, text: text, targetLanguage: nil,
    referenceCount: 2, referenceTranscripts: ["first", "second"])
  #expect(resolved.text == " speaker_2:b\n speaker_1:\(String(repeating: "a\u{301}", count: 5))\n")
  #expect(resolved.referenceTranscript == " speaker_1:first\n speaker_2:second\n")
  #expect(resolved.minimumDecodeSteps == 11)
  #expect(resolved.maximumDecodeSteps == 48)
  let long = try MingTinyResolvedTask.resolve(
    task: .podcast,
    text: "speaker_1: " + String(repeating: "word ", count: 1000) + "\nspeaker_2: Done.",
    targetLanguage: nil, referenceCount: 2, referenceTranscripts: ["first", "second"])
  #expect(long.minimumDecodeSteps == 600)
  #expect(long.maximumDecodeSteps == 600)
}

@Test func mingTinyPromptRejectsMismatchedLatentPlaceholdersAndTokenizerContracts() throws {
  let data = try tinyFixtureData("ming-tiny-tokenizer")
  let prompt = try MingTinyPrompt(tokenizerData: data)
  let speech = try MingTinyResolvedTask.resolve(
    task: .speech, text: "Hello.", targetLanguage: .english,
    referenceCount: 1, referenceTranscripts: ["Reference."])
  #expect(throws: (any Error).self) { try prompt.input(speech, referenceFrames: 0) }
  #expect(throws: (any Error).self) { try prompt.input(speech, referenceFrames: 4097) }
  let native = try MingTinyResolvedTask.resolve(
    task: .voice("US_James"), text: "Hello.", targetLanguage: nil,
    referenceCount: 0, referenceTranscripts: nil)
  #expect(throws: (any Error).self) { try prompt.input(native, referenceFrames: 1) }
  var object = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
  object["normalizer"] = ["type": "NFKC"]
  let changed = try JSONSerialization.data(withJSONObject: object)
  #expect(throws: (any Error).self) { try MingTinyPrompt(tokenizerData: changed) }
}
