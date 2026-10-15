import Foundation

/// Assigns word spans to speaker slots using integrated activity confidence.
/// Queries may arrive out of order. No word text, app identities, or UI state
/// is required; clients map the returned slots to their own speaker profiles.
public struct STTSpeakerAttribution: Sendable {
  public let turns: [STTSpeakerTurn]
  private let prefixEnd: [Double]
  private let latestTurn: STTSpeakerTurn?
  private let minimumWordDuration: Double

  public init(turns: [STTSpeakerTurn], minimumWordDuration: Double = 0.01) {
    precondition(minimumWordDuration.isFinite && minimumWordDuration > 0)
    self.minimumWordDuration = minimumWordDuration
    self.turns = turns.filter {
      $0.startTime.isFinite && $0.endTime.isFinite && $0.endTime > $0.startTime
    }
    .sorted { $0.startTime == $1.startTime ? $0.slot < $1.slot : $0.startTime < $1.startTime }
    var end = -Double.infinity
    self.prefixEnd = self.turns.map { turn in
      end = max(end, turn.endTime)
      return end
    }
    self.latestTurn = self.turns.max { $0.endTime < $1.endTime }
  }

  public func slot(start: Double, end: Double, live: Bool = false) -> Int? {
    guard start.isFinite, end.isFinite, end >= start else { return nil }
    let upper = max(end, start + minimumWordDuration)
    var low = 0
    var high = turns.count
    while low < high {
      let middle = (low + high) / 2
      if prefixEnd[middle] <= start { low = middle + 1 } else { high = middle }
    }
    var scores: [Int: Double] = [:]
    var coveredThrough: [Int: Double] = [:]
    var slotOrder: [Int] = []
    var index = low
    while index < turns.count, turns[index].startTime < upper {
      let turn = turns[index]
      let overlapEnd = min(upper, turn.endTime)
      let score = turn.weightedOverlap(
        from: max(start, coveredThrough[turn.slot] ?? start), through: overlapEnd)
      coveredThrough[turn.slot] = max(coveredThrough[turn.slot] ?? start, overlapEnd)
      if scores[turn.slot] == nil { slotOrder.append(turn.slot) }
      scores[turn.slot, default: 0] += score
      index += 1
    }
    var bestScore = 0.0
    var bestSlot: Int?
    for slot in slotOrder {
      if let score = scores[slot], score > bestScore {
        bestScore = score
        bestSlot = slot
      }
    }
    if let bestSlot { return bestSlot }
    if live, let latestTurn, start >= latestTurn.endTime { return latestTurn.slot }
    return nil
  }

  /// Bridge a short unassigned run only when the identities on both sides
  /// agree. Clients retain control of recording and manual-correction boundaries.
  public static func fillShortGaps<Speaker: Equatable>(
    in speakers: inout [Speaker?], maximumDuration: Double = 2,
    startTime: (Int) -> Double, endTime: (Int) -> Double
  ) {
    var index = 0
    while index < speakers.count {
      guard speakers[index] == nil else {
        index += 1
        continue
      }
      let first = index
      while index < speakers.count, speakers[index] == nil { index += 1 }
      guard first > 0, index < speakers.count,
        let speaker = speakers[first - 1], speakers[index] == speaker,
        let end = (first..<index).map(endTime).max(),
        end - startTime(first) < maximumDuration
      else { continue }
      for gap in first..<index { speakers[gap] = speaker }
    }
  }
}
