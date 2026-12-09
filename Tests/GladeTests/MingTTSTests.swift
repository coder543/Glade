import Foundation
import Testing

@testable import Glade

@Test func mingInstructionTasksUseTheUpstreamZeroSpeakerSlot() {
  for task: MingTTSTask in [
    .voice("US_Stella"), .voiceDesign("Low voice"), .instruction("Whisper"),
  ] {
    #expect(task.usesZeroSpeakerByDefault)
  }
  for task: MingTTSTask in [
    .speech, .emotion(.happy), .dialect(.cantonese),
    .attributes(speed: .slow, pitch: nil, volume: nil),
  ] {
    #expect(!task.usesZeroSpeakerByDefault)
  }
}

@Test func mingVoiceSelectionCannotSilentlyReplaceExpressiveControls() throws {
  #expect(try MingTTSTask.speech.resolving(voice: "US_Stella") == .voice("US_Stella"))
  #expect(try MingTTSTask.voice("US_Stella").resolving(voice: "another") == .voice("another"))
  for task: MingTTSTask in [
    .emotion(.happy), .dialect(.cantonese), .attributes(speed: .slow, pitch: nil, volume: nil),
    .voiceDesign("A quiet voice"), .instruction("Speak quietly"),
  ] {
    #expect(try task.resolving(voice: nil) == task)
    #expect(throws: TTSError.self) { try task.resolving(voice: "US_Stella") }
  }
}

private struct MingFrontendReference: Decodable {
  struct Text: Decodable { let text, expected: String }
  struct Preprocessing: Decodable {
    let text, preprocessed, with_period, talker_preprocessed: String
    let fragments: [String]
  }
  struct Instruction: Decodable {
    let task, instruction: String
    let controls: [String: String]
    let ids: [Int]
  }
  struct Prompt: Decodable {
    let language, text: String
    let num_speakers, prompt_latent_steps, latent_position: Int
    let prompt_text: String?
    let ids, speaker_positions: [Int]
  }
  let english_numbers, chinese_rules: [Text]
  let preprocessing: [Preprocessing]
  let instructions: [Instruction]
  let prompts: [Prompt]
  static func load() throws -> Self {
    let url = try #require(
      Bundle.module.url(forResource: "ming-frontend-reference", withExtension: "json"))
    return try JSONDecoder().decode(Self.self, from: Data(contentsOf: url))
  }
}

@Test func mingPromptIDsMatchAllSevenLanguagesAndVoiceSlots() throws {
  let url = try #require(Bundle.module.url(forResource: "ming-tokenizer", withExtension: "json"))
  let tokenizer = try MingTTSPrompt(tokenizerData: Data(contentsOf: url))
  for row in try MingFrontendReference.load().prompts {
    let input = try tokenizer.input(
      text: row.text, language: GladeLanguage(identifier: row.language)!, task: .speech,
      speakerCount: row.num_speakers, referenceTranscript: row.prompt_text,
      referenceFrames: row.prompt_latent_steps)
    #expect(input.ids == row.ids, "\(row.language): \(row.text)")
    #expect(input.speakerPositions == row.speaker_positions)
    #expect((input.latentPosition ?? -1) == row.latent_position)
  }
}
@Test func mingEnglishNumbersMatchPinnedUpstream() throws {
  for item in try MingFrontendReference.load().english_numbers {
    #expect(MingTTSEnglishNumbers.normalize(item.text) == item.expected, "\(item.text)")
  }
}

@Test func mingChineseNormalizationMatchesPinnedUpstream() throws {
  let url = try #require(
    Bundle.module.url(forResource: "ming-chinese-rules", withExtension: "json"))
  let normalizer = try MingTTSChineseNormalization(configurationURL: url)
  for item in try MingFrontendReference.load().chinese_rules {
    #expect(normalizer.normalize(item.text) == item.expected, "\(item.text)")
  }
}

@Test func mingTextSplittingAndCleaningMatchPinnedUpstream() throws {
  for item in try MingFrontendReference.load().preprocessing {
    #expect(MingTTSTextProcessor.preprocess(item.text) == item.preprocessed)
    #expect(MingTTSTextProcessor.addPeriod(item.preprocessed) == item.with_period, "\(item.text)")
    #expect(
      MingTTSTextProcessor.preprocessTalker(item.text) == item.talker_preprocessed, "\(item.text)")
    #expect(MingTTSTextProcessor.split(item.with_period) == item.fragments, "\(item.text)")
  }
}

@Test func mingTaskCaptionsKeepTrainingFieldOrder() throws {
  let url = try #require(Bundle.module.url(forResource: "ming-tokenizer", withExtension: "json"))
  let tokenizer = try MingTTSPrompt(tokenizerData: Data(contentsOf: url))
  for item in try MingFrontendReference.load().instructions {
    let task: MingTTSTask
    switch item.task {
    case "IP": task = .voice(try #require(item.controls["ip"]))
    case "BASIC":
      task = .attributes(speed: .slow, pitch: .medium, volume: .high)
    case "EMOTION": task = .emotion(.happy)
    case "DIALECT": task = .dialect(.cantonese)
    case "VOICE_DESIGN", "STYLE": task = .voiceDesign(try #require(item.controls["style"]))
    default: throw TTSError.invalidRequest("Unexpected fixture task")
    }
    #expect(try task.caption() == item.instruction, "\(item.task)")
    let input = try tokenizer.input(
      text:
        "Sunlight pours through the trees. A gentle breeze moves across the clearing. Welcome to Glade.",
      language: nil, task: task)
    #expect(input.ids == item.ids, "\(item.task)")
  }
}

@Test func mingNormalizationParserPreservesQuotedContents() throws {
  for input in [
    #"word { name: "" }"#,
    #"word { name: " leading space" }"#,
    #"word { name: "a \"quote\"" }"#,
    #"word { name: "trailing space " }"#,
  ] {
    #expect(try MingTTSTextProcessor.reorder(input, english: true) == input)
  }
  #expect(
    try MingTTSTextProcessor.reorder(
      #"money { currency_maj: "dollars" integer_part: "five" }"#, english: true)
      == #"money { integer_part: "five" currency_maj: "dollars" }"#)
  #expect(throws: (any Error).self) {
    try MingTTSTextProcessor.reorder(#"word { name: "missing end"#, english: true)
  }
}

@Test func mingInverseFFTMatchesAnalyticTonesAndImpulse() throws {
  let signal = try MingTTSSignal()
  var magnitude = [Float](repeating: -100, count: 1765)
  var phase = [Float](repeating: 0, count: 1765)
  magnitude[0] = 0
  let dc = try signal.inverseFrame(logMagnitude: magnitude, phase: phase)
  #expect(dc.allSatisfy { abs($0 - 1 / 3528) < 1e-8 })
  magnitude[0] = -100
  magnitude[17] = 0
  phase[17] = 0.7
  let tone = try signal.inverseFrame(logMagnitude: magnitude, phase: phase)
  let maximumError = tone.enumerated().map { index, sample in
    abs(Double(sample) - 2 / 3528 * cos(2 * Double.pi * 17 * Double(index) / 3528 + 0.7))
  }.max()!
  #expect(maximumError < 1e-8)
  let impulse = try signal.inverseFrame(
    logMagnitude: [Float](repeating: 0, count: 1765), phase: [Float](repeating: 0, count: 1765))
  #expect(abs(impulse[0] - 1) < 1e-5)
  #expect(impulse.dropFirst().allSatisfy { abs($0) < 1e-5 })
}

@Test func mingSilenceTrimUsesWholeFramesAndKeepsNativeTail() {
  var audio = [Float](repeating: 0, count: 4410 * 12 + 77)
  audio[4410 * 3] = 20
  let result = MingTTSSignal.trimSilence(audio)
  #expect(result.count == 4410 * 7)
  #expect(MingTTSSignal.trimSilence([Float](repeating: 0, count: 4410 * 12)).count == 13230)
  #expect(MingTTSSignal.trimSilence([Float](repeating: 0, count: 4)).count == 4)
}

@Test func mingRejectsInvalidConditioningBeforeInference() {
  #expect(throws: (any Error).self) {
    try MingTTSVoiceConditioning(transcript: " ", latents: [Float](repeating: 0, count: 64))
  }
  #expect(throws: (any Error).self) {
    try MingTTSVoiceConditioning(transcript: "Hello.", latents: [.nan])
  }
  #expect(throws: (any Error).self) {
    try MingTTSSpeakerConditioning(embedding: [0])
  }
}
