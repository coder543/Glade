import Foundation

/// A submitted job owns one continuous noise stream. Its next fragment cannot
/// enter a batch until the preceding fragment's generated-frame count is known.
struct MingTTSSequencePlan {
  struct Unit: Sendable {
    let order: [Int]
    let request: TTSRequest
    let task: MingTTSTask
    let prose: MingProsePlan.Unit
    var text: String { prose.text }
    var language: GladeLanguage? { request.language }
    var seed: UInt64 { request.seed }
  }
  private(set) var pending: [[Unit]]
  private(set) var completedFrames: [Int]

  init(_ pending: [[Unit]]) {
    self.pending = pending
    completedFrames = Array(repeating: 0, count: pending.count)
  }
  var finished: [Bool] { pending.map(\.isEmpty) }
  func batch(maximum: Int) -> [Unit] {
    Array(pending.compactMap(\.first).prefix(maximum))
  }
  /// Capped attempts consume noise too. Replace their source with smaller
  /// pieces before admitting any later text from the same job.
  mutating func finish(_ unit: Unit, frames: Int, stopped: Bool) throws -> Bool {
    let index = unit.order[0]
    guard frames > 0, pending.indices.contains(index), pending[index].first?.order == unit.order
    else { throw TTSError.invalidRequest("Invalid Ming sequence completion") }
    let (total, overflow) = completedFrames[index].addingReportingOverflow(frames)
    guard !overflow else { throw TTSError.invalidRequest("Ming noise stream is too long") }
    completedFrames[index] = total
    var replacements: [Unit] = []
    if !stopped {
      guard unit.order.count < 14, !unit.task.isWholeUtterance else {
        throw TTSError.invalidRequest("Ming repeatedly exhausted its generation window")
      }
      let (left, right) = try MingProsePlan.bisect(unit.prose.source)
      replacements = [left, right].enumerated().map { part, source in
        Unit(
          order: unit.order + [part], request: unit.request, task: unit.task,
          prose: MingProsePlan.Unit(
            source: source, pauseBeforeSeconds: part == 0 ? unit.prose.pauseBeforeSeconds : 0))
      }
    }
    pending[index].replaceSubrange(0..<1, with: replacements)
    return !stopped
  }
}

/// Preserve Glade's reproducible Gaussian stream across fragment boundaries.
/// This is not bit-identical to CUDA's generator. Each latent frame consumes
/// its initial noise and all ten solver rows, including unused temperature-zero draws.
struct MingTTSRandom {
  var state: UInt64
  mutating func uniform() -> Double {
    state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
    return (Double(state >> 11) + 0.5) / 9_007_199_254_740_992
  }
  mutating func normal() -> Float {
    Float(sqrt(-2 * log(uniform())) * cos(2 * Double.pi * uniform()))
  }
  /// Two uniform draws per normal; jump in logarithmic time rather than replay
  /// every earlier fragment when a long job resumes.
  mutating func advance(normals: UInt64) {
    var steps = normals &* 2
    var multiplier: UInt64 = 6_364_136_223_846_793_005
    var increment: UInt64 = 1_442_695_040_888_963_407
    var accumulatedMultiplier: UInt64 = 1
    var accumulatedIncrement: UInt64 = 0
    while steps > 0 {
      if steps & 1 != 0 {
        accumulatedMultiplier = accumulatedMultiplier &* multiplier
        accumulatedIncrement = accumulatedIncrement &* multiplier &+ increment
      }
      increment = (multiplier &+ 1) &* increment
      multiplier = multiplier &* multiplier
      steps >>= 1
    }
    state = accumulatedMultiplier &* state &+ accumulatedIncrement
  }
  init(state: UInt64, referenceFrames: Int = 0, completedFrames: Int = 0) {
    self.state = state
    advance(normals: UInt64(referenceFrames) &* 64 &+ UInt64(completedFrames) &* 704)
  }
}
