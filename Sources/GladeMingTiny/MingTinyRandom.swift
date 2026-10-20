import Foundation

/// Reproducible Gaussian streams; these do not promise CUDA RNG bit identity.
/// CPU flow draws retain the original seed/sequence. Reference-posterior and
/// device-side SDE draws share a separate stream, as in the source generator.
struct MingTinyRandom: Sendable {
  enum Stream { case flow, device }
  private var state: UInt64

  init(seed: UInt64, stream: Stream) {
    switch stream {
    case .flow:
      state = seed
    case .device:
      // ASCII "ming-ref" is the fixed stream domain. SplitMix64 scrambles the
      // complete 64-bit seed, avoiding the identical prefixes produced when
      // both Gaussian streams start from the same LCG state.
      var value = (seed ^ 0x6d69_6e67_2d72_6566) &+ 0x9e37_79b9_7f4a_7c15
      value = (value ^ (value >> 30)) &* 0xbf58_476d_1ce4_e5b9
      value = (value ^ (value >> 27)) &* 0x94d0_49bb_1331_11eb
      state = value ^ (value >> 31)
    }
  }

  private mutating func uniform() -> Double {
    state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
    return (Double(state >> 11) + 0.5) / 9_007_199_254_740_992
  }

  mutating func normal() -> Float {
    Float(sqrt(-2 * log(uniform())) * cos(2 * Double.pi * uniform()))
  }
}
