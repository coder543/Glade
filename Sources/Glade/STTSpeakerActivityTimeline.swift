import Foundation

/// Converts 10 ms Nemotron activity frames into turns without retaining a
/// recording-sized probability tensor. Active frames keep one confidence byte
/// each so overlapping voices do not become arbitrary binary ties.
/// Open turns span inference boundaries.
public struct STTSpeakerActivityTimeline: Sendable {
  public static let frameSeconds = 0.01
  private let speakerCount: Int
  private let frameDuration: Double
  private let minimumFrames: Int
  private let activationThreshold: Float

  public init(
    speakerCount: Int = 8, frameSeconds: Double = Self.frameSeconds,
    minimumTurnDuration: Double = 0.2, activationThreshold: Float = 0.5
  ) {
    precondition(
      speakerCount > 0 && frameSeconds.isFinite && frameSeconds > 0
        && minimumTurnDuration.isFinite && minimumTurnDuration >= 0
        && activationThreshold.isFinite && (0...1).contains(activationThreshold))
    let frames = ceil(minimumTurnDuration / frameSeconds)
    precondition(frames.isFinite && frames < Double(Int.max))
    self.speakerCount = speakerCount
    self.frameDuration = frameSeconds
    self.minimumFrames = max(1, Int(frames))
    self.activationThreshold = activationThreshold
    self.openStarts = Array(repeating: nil, count: speakerCount)
    self.openScores = Array(repeating: [], count: speakerCount)
  }
  private var openStarts: [Int?]
  private var openScores: [[UInt8]]
  private var completed: [STTSpeakerTurn] = []
  public private(set) var frameCount = 0
  public var audioTime: Double { Double(frameCount) * frameDuration }
  private var publishedFrameCount = 0
  private var publishedTurns: [STTSpeakerTurn] = []

  public mutating func append(startFrame: Int, probabilities: [Float]) throws {
    guard startFrame == frameCount else {
      throw STTSpeakerActivityError.noncontiguousUpdate(expected: frameCount, actual: startFrame)
    }
    guard probabilities.count % speakerCount == 0,
      probabilities.count / speakerCount <= Int.max - frameCount,
      probabilities.allSatisfy({ $0.isFinite && (0...1).contains($0) })
    else {
      throw STTSpeakerActivityError.invalidProbabilities
    }
    consume(probabilities: probabilities, frameCount: probabilities.count / speakerCount)
  }

  public mutating func append(_ update: NemotronDiarizationUpdate) throws {
    guard speakerCount == 8, frameDuration == Self.frameSeconds else {
      throw STTSpeakerActivityError.invalidProbabilities
    }
    try append(startFrame: update.startFrame, probabilities: update.probabilities)
  }

  public mutating func append(probabilities: [Float], frameCount count: Int) throws {
    guard count >= 0, count <= Int.max / speakerCount,
      probabilities.count == count * speakerCount
    else {
      throw STTSpeakerActivityError.invalidProbabilities
    }
    try append(startFrame: frameCount, probabilities: probabilities)
  }

  private mutating func consume(probabilities: [Float], frameCount count: Int) {
    let speakers = speakerCount
    for frame in 0..<count {
      let time = frameCount + frame
      for slot in 0..<speakers {
        if probabilities[frame * speakers + slot] > activationThreshold {
          if openStarts[slot] == nil { openStarts[slot] = time }
          openScores[slot].append(
            UInt8((min(1, probabilities[frame * speakers + slot]) * 255).rounded()))
        } else if let start = openStarts[slot] {
          if time - start >= minimumFrames {
            completed.append(turn(slot: slot, start: start, end: time))
          }
          openStarts[slot] = nil
          openScores[slot].removeAll(keepingCapacity: true)
        }
      }
    }
    frameCount += count
  }

  public var turns: [STTSpeakerTurn] {
    let active = openStarts.enumerated().compactMap { slot, start -> STTSpeakerTurn? in
      guard let start, frameCount - start >= minimumFrames else { return nil }
      return turn(slot: slot, start: start, end: frameCount)
    }
    return (completed + active).sorted {
      $0.startTime == $1.startTime ? $0.slot < $1.slot : $0.startTime < $1.startTime
    }
  }

  /// Live publication follows new model output, including growing open turns.
  /// Audio buffers between inferences and unchanged silence need no UI update.
  public mutating func takeChangedTurns() -> [STTSpeakerTurn]? {
    guard frameCount != publishedFrameCount else { return nil }
    publishedFrameCount = frameCount
    let current = turns
    guard current != publishedTurns else { return nil }
    publishedTurns = current
    return current
  }

  private func turn(slot: Int, start: Int, end: Int) -> STTSpeakerTurn {
    STTSpeakerTurn(
      slot: slot, startTime: Double(start) * frameDuration,
      endTime: Double(end) * frameDuration,
      activityScores: openScores[slot], scoreStartTime: Double(start) * frameDuration,
      activityFrameSeconds: frameDuration)
  }
}

public enum STTSpeakerActivityError: Error, LocalizedError, Sendable, Equatable {
  case invalidProbabilities
  case noncontiguousUpdate(expected: Int, actual: Int)

  public var errorDescription: String? {
    switch self {
    case .invalidProbabilities:
      "Speaker probabilities must be finite values between zero and one in complete frames."
    case .noncontiguousUpdate: "Speaker activity updates must be consecutive."
    }
  }
}
