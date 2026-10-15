import Foundation

public struct STTSpeakerTurn: Sendable, Equatable {
  public var slot: Int
  public var startTime: TimeInterval
  public var endTime: TimeInterval
  /// Quantized confidence for each active frame, at activityFrameSeconds cadence.
  /// Empty for backends that supply only turn boundaries.
  public var activityScores: [UInt8] = []
  public var scoreStartTime: TimeInterval? = nil

  public let activityFrameSeconds: Double

  public init(
    slot: Int, startTime: Double, endTime: Double,
    activityScores: [UInt8] = [], scoreStartTime: Double? = nil,
    activityFrameSeconds: Double = 0.01
  ) {
    precondition(activityFrameSeconds.isFinite && activityFrameSeconds > 0)
    self.slot = slot
    self.startTime = startTime
    self.endTime = endTime
    self.activityScores = activityScores
    self.scoreStartTime = scoreStartTime
    self.activityFrameSeconds = activityFrameSeconds
  }

  public func weightedOverlap(from start: Double, through end: Double) -> Double {
    guard start.isFinite, end.isFinite, startTime.isFinite, endTime.isFinite else { return 0 }
    let first = max(startTime, start)
    let last = min(endTime, end)
    guard last > first else { return 0 }
    guard !activityScores.isEmpty else { return last - first }
    let origin = scoreStartTime ?? startTime
    guard origin.isFinite else { return 0 }
    let step = activityFrameSeconds
    let lower = Int(min(Double(activityScores.count), max(0, floor((first - origin) / step))))
    let upper = Int(min(Double(activityScores.count), max(0, ceil((last - origin) / step))))
    guard upper > lower else { return 0 }
    return (lower..<upper).reduce(0) { sum, index in
      let frameStart = origin + Double(index) * step
      return sum + max(0, min(last, frameStart + step) - max(first, frameStart))
        * Double(activityScores[index]) / 255
    }
  }

  public func clipped(from start: Double, through end: Double) -> STTSpeakerTurn? {
    var turn = self
    if !activityScores.isEmpty, scoreStartTime == nil { turn.scoreStartTime = startTime }
    turn.startTime = max(start, startTime)
    turn.endTime = min(end, endTime)
    return turn.endTime > turn.startTime ? turn : nil
  }

  public func shifted(by offset: Double) -> STTSpeakerTurn {
    var turn = self
    turn.startTime += offset
    turn.endTime += offset
    if !activityScores.isEmpty { turn.scoreStartTime = (scoreStartTime ?? startTime) + offset }
    return turn
  }
}
