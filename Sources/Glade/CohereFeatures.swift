import Accelerate
import Foundation

/// Cohere uses the same deterministic Slaney frontend math as Parakeet, with
/// per-utterance seeded 1e-5 dither before preemphasis. Preserve that difference.
public struct CohereFeatures: Sendable {
  private let frontend: ParakeetFeatures
  public init(directory: URL) throws { frontend = try ParakeetFeatures(directory: directory) }
  public func extract(_ pcm16k: STTMono16kPCM) throws -> [Float] {
    let pcm = pcm16k.samples
    guard pcm.count >= 320 else {
      throw STTError.invalidBundle("Cohere requires at least 20 ms of audio")
    }
    let noise = Self.normal(count: pcm.count)
    var audio = [Float](repeating: 0, count: pcm.count)
    var scale: Float = 1e-5
    noise.withUnsafeBufferPointer { n in
      pcm.withUnsafeBufferPointer { p in
        audio.withUnsafeMutableBufferPointer { dst in
          vDSP_vsma(
            n.baseAddress!, 1, &scale, p.baseAddress!, 1, dst.baseAddress!, 1,
            vDSP_Length(pcm.count))
        }
      }
    }
    return try frontend.extract(STTMono16kPCM(trustedSamples: audio))
  }

  /// MT19937 plus the CPU Torch contiguous-float Box-Muller convention.
  /// The final partial block is redrawn, as in upstream normal_fill.
  static func normal(count: Int) -> [Float] {
    precondition(count >= 16)
    var rng = MT19937(seed: UInt32(truncatingIfNeeded: count))
    var result = [Float](repeating: 0, count: count)
    let fullBlocks = count / 16
    let chunkBlocks = 512
    var uBuf = [Float](repeating: 0, count: chunkBlocks * 8)
    var aBuf = [Float](repeating: 0, count: chunkBlocks * 8)
    var sinBuf = [Float](repeating: 0, count: chunkBlocks * 8)
    var cosBuf = [Float](repeating: 0, count: chunkBlocks * 8)
    let inv24: Float = 1.0 / 16_777_216.0
    let twoPi = 2.0 * Double.pi
    var negTwo: Float = -2.0

    func transformBatch(_ blocks: Int, baseOffset: Int) {
      let pairs = blocks * 8
      uBuf.withUnsafeMutableBufferPointer { u in
        aBuf.withUnsafeMutableBufferPointer { a in
          for b in 0..<blocks {
            let pBase = b * 8
            for j in 0..<8 {
              u[pBase + j] = 1.0 - Float(rng.next() & 0x00ff_ffff) * inv24
            }
            for j in 0..<8 {
              let v = Float(rng.next() & 0x00ff_ffff) * inv24
              a[pBase + j] = Float(twoPi * Double(v))
            }
          }
          var n = Int32(pairs)
          vvlogf(u.baseAddress!, u.baseAddress!, &n)
          vDSP_vsmul(u.baseAddress!, 1, &negTwo, u.baseAddress!, 1, vDSP_Length(pairs))
          vvsqrtf(u.baseAddress!, u.baseAddress!, &n)
          sinBuf.withUnsafeMutableBufferPointer { s in
            cosBuf.withUnsafeMutableBufferPointer { c in
              vvsincosf(s.baseAddress!, c.baseAddress!, a.baseAddress!, &n)
              vDSP_vmul(u.baseAddress!, 1, c.baseAddress!, 1, c.baseAddress!, 1, vDSP_Length(pairs))
              vDSP_vmul(u.baseAddress!, 1, s.baseAddress!, 1, s.baseAddress!, 1, vDSP_Length(pairs))
              result.withUnsafeMutableBufferPointer { dst in
                for b in 0..<blocks {
                  let outBase = dst.baseAddress! + baseOffset + b * 16
                  let srcBase = b * 8
                  outBase.update(from: c.baseAddress! + srcBase, count: 8)
                  (outBase + 8).update(from: s.baseAddress! + srcBase, count: 8)
                }
              }
            }
          }
        }
      }
    }

    var block = 0
    while block < fullBlocks {
      let batch = min(chunkBlocks, fullBlocks - block)
      transformBatch(batch, baseOffset: block * 16)
      block += batch
    }
    let remainder = count % 16
    if remainder != 0 {
      // Upstream draws the remainder uniforms into the tail before redrawing the final 16-block.
      for _ in 0..<remainder { _ = rng.next() }
      transformBatch(1, baseOffset: count - 16)
    }
    return result
  }
}

private struct MT19937 {
  var state = [UInt32](repeating: 0, count: 624)
  var index = 624
  init(seed: UInt32) {
    state[0] = seed
    for i in 1..<624 {
      state[i] = 1_812_433_253 &* (state[i - 1] ^ (state[i - 1] >> 30)) &+ UInt32(i)
    }
  }
  mutating func next() -> UInt32 {
    if index == 624 {
      for i in 0..<624 {
        let bits = (state[i] & 0x8000_0000) | (state[(i + 1) % 624] & 0x7fff_ffff)
        state[i] = state[(i + 397) % 624] ^ (bits >> 1) ^ (bits & 1 == 0 ? 0 : 0x9908_b0df)
      }
      index = 0
    }
    var y = state[index]
    index += 1
    y ^= y >> 11
    y ^= (y << 7) & 0x9d2c_5680
    y ^= (y << 15) & 0xefc6_0000
    y ^= y >> 18
    return y
  }
}
