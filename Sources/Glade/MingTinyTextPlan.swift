import Foundation

/// Ordinary prose planning belongs to the synthesizer, independently of the
/// caller's submission boundaries. Source slices retain every character; only
/// the spoken prompt folds whitespace so a newline cannot terminate the text.
package struct MingTinyTextPlan: Sendable {
  package struct Unit: Sendable {
    package let source: String
    package let request: MingTinyResolvedTask
    package let pauseBeforeSeconds: Double
    package init(source: String, request: MingTinyResolvedTask, pauseBeforeSeconds: Double = 0) {
      self.source = source
      self.request = request
      self.pauseBeforeSeconds = pauseBeforeSeconds
    }
  }
  private let prompt: MingTinyPrompt
  private let referenceFrames, capacity: Int

  package init(prompt: MingTinyPrompt, referenceFrames: Int, capacity: Int) throws {
    guard (1...4096).contains(capacity), (0..<capacity).contains(referenceFrames) else {
      throw TTSError.invalidRequest("Invalid Ming Tiny prompt capacity")
    }
    self.prompt = prompt
    self.referenceFrames = referenceFrames
    self.capacity = capacity
  }

  package func units(for request: MingTinyResolvedTask) throws -> [Unit] {
    // A Podcast is a structured speaker script, not ordinary prose. Retain its
    // native turn protocol and frame bounds, including significant newlines.
    if request.name == "podcast" {
      guard
        try prompt.input(request, referenceFrames: referenceFrames).ids.count
          <= capacity - request.maximumDecodeSteps
      else { throw TTSError.invalidRequest("Ming Tiny Podcast exceeds its context budget") }
      return [Unit(source: request.text, request: request)]
    }
    return try MingProsePlan.units(request.text).flatMap {
      try fit(source: $0.source, template: request, pauseBeforeSeconds: $0.pauseBeforeSeconds)
    }
  }

  /// Retry a capped utterance at smaller natural boundaries, keeping the same
  /// conditioning and native stop rule. Never return capped audio as complete.
  package func subdivide(_ unit: Unit) throws -> [Unit] {
    guard unit.request.name != "podcast" else {
      throw TTSError.invalidRequest("Ming Tiny Podcast reached its native generation limit")
    }
    let (left, right) = try Self.bisect(unit.source)
    return try fit(
      source: left, template: unit.request, pauseBeforeSeconds: unit.pauseBeforeSeconds)
      + fit(source: right, template: unit.request)
  }

  private func fit(
    source: String, template: MingTinyResolvedTask, pauseBeforeSeconds: Double = 0
  ) throws -> [Unit] {
    let spoken = source.split(whereSeparator: \.isWhitespace).joined(separator: " ")
    guard !spoken.isEmpty else { throw TTSError.invalidRequest("Ming Tiny text is empty") }
    let request = template.replacing(text: spoken)
    let positions = try prompt.input(request, referenceFrames: referenceFrames).ids.count
    if positions <= capacity - request.maximumDecodeSteps {
      return [Unit(source: source, request: request, pauseBeforeSeconds: pauseBeforeSeconds)]
    }
    let (left, right) = try Self.bisect(source)
    return try fit(source: left, template: template, pauseBeforeSeconds: pauseBeforeSeconds)
      + fit(source: right, template: template)
  }

  package static func semanticLength(_ text: String) -> Int {
    MingProsePlan.semanticLength(text)
  }
  private static func bisect(_ source: String) throws -> (String, String) {
    try MingProsePlan.bisect(source)
  }
}

extension MingTinyResolvedTask {
  fileprivate func replacing(text: String) -> Self {
    Self(
      name: name, text: text, instruction: instruction,
      referenceTranscript: referenceTranscript, targetLanguage: targetLanguage,
      conditioning: conditioning, referenceCount: referenceCount,
      includesTargetLanguage: includesTargetLanguage,
      minimumDecodeSteps: minimumDecodeSteps, maximumDecodeSteps: maximumDecodeSteps)
  }
}
