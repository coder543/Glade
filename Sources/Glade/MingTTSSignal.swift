import Accelerate
import Foundation

/// The released 3,528-point inverse FFT and "same" overlap-add convention.
/// Bluestein uses Accelerate's radix-two FFT without changing the codec's FFT
/// size (3,528 contains factors of seven, unsupported by vDSP's direct DFT).
package final class MingTTSSignal {
  package enum SpectrumPrecision {
    case float32
    /// BF16 head output and trigonometry, with FP32 exp, complex FFT and overlap-add.
    case bfloat16
  }
  private let forward: vDSP_DFT_Setup
  private let inverse: vDSP_DFT_Setup
  private let chirpReal, chirpImaginary, kernelReal, kernelImaginary, window: [Float]
  private let size = 3528
  private let transformSize = 8192
  private let spectrumPrecision: SpectrumPrecision

  package init(window: [Float]? = nil, spectrumPrecision: SpectrumPrecision = .float32) throws {
    if let window {
      guard window.count == 3528, window.allSatisfy({ $0.isFinite && $0 >= 0 }),
        window.contains(where: { $0 > 0 })
      else { throw TTSError.invalidRequest("Invalid Ming synthesis window") }
    }
    self.spectrumPrecision = spectrumPrecision
    guard let forward = vDSP_DFT_zop_CreateSetup(nil, 8192, .FORWARD) else {
      throw TTSError.invalidRequest("Cannot initialize Ming FFT")
    }
    guard let inverse = vDSP_DFT_zop_CreateSetup(nil, 8192, .INVERSE) else {
      vDSP_DFT_DestroySetup(forward)
      throw TTSError.invalidRequest("Cannot initialize Ming inverse FFT")
    }
    self.forward = forward
    self.inverse = inverse
    chirpReal = (0..<3528).map { Float(cos(Double.pi * Double($0 * $0) / 3528)) }
    chirpImaginary = (0..<3528).map { Float(sin(Double.pi * Double($0 * $0) / 3528)) }
    self.window =
      window ?? (0..<3528).map { Float(0.5 - 0.5 * cos(2 * Double.pi * Double($0) / 3528)) }
    var real = [Float](repeating: 0, count: 8192)
    var imaginary = real
    for index in 0..<3528 {
      real[index] = chirpReal[index]
      imaginary[index] = -chirpImaginary[index]
      if index > 0 {
        real[8192 - index] = real[index]
        imaginary[8192 - index] = imaginary[index]
      }
    }
    var kr = real
    var ki = real
    vDSP_DFT_Execute(forward, real, imaginary, &kr, &ki)
    kernelReal = kr
    kernelImaginary = ki
  }
  deinit {
    vDSP_DFT_DestroySetup(forward)
    vDSP_DFT_DestroySetup(inverse)
  }

  func inverseFrame(logMagnitude: [Float], phase: [Float]) throws -> [Float] {
    guard logMagnitude.count == 1765, phase.count == 1765,
      logMagnitude.allSatisfy(\.isFinite), phase.allSatisfy(\.isFinite)
    else { throw TTSError.invalidRequest("Invalid Ming spectral frame") }
    var real = [Float](repeating: 0, count: transformSize)
    var imaginary = real
    for index in 0..<size {
      let bin = index <= size / 2 ? index : size - index
      let magnitude: Float
      let cosine: Float
      let sine: Float
      switch spectrumPrecision {
      case .float32:
        magnitude = expf(min(logMagnitude[bin], logf(100)))
        cosine = cosf(phase[bin])
        sine = sinf(phase[bin])
      case .bfloat16:
        // CUDA autocast promotes exp to FP32 but retains BF16 sin/cos.
        // The complex multiply, FFT and squared-window envelope are FP32.
        magnitude = min(expf(Self.bfloat16(logMagnitude[bin])), 100)
        let angle = Self.bfloat16(phase[bin])
        cosine = Self.bfloat16(cosf(angle))
        sine = Self.bfloat16(sinf(angle))
      }
      let r = magnitude * cosine
      let i =
        index == 0 || index == size / 2
        ? 0
        : magnitude * sine * (index <= size / 2 ? 1 : -1)
      real[index] = r * chirpReal[index] - i * chirpImaginary[index]
      imaginary[index] = r * chirpImaginary[index] + i * chirpReal[index]
    }
    var frequencyReal = real
    var frequencyImaginary = imaginary
    vDSP_DFT_Execute(forward, real, imaginary, &frequencyReal, &frequencyImaginary)
    for index in 0..<transformSize {
      real[index] =
        frequencyReal[index] * kernelReal[index]
        - frequencyImaginary[index] * kernelImaginary[index]
      imaginary[index] =
        frequencyReal[index] * kernelImaginary[index]
        + frequencyImaginary[index] * kernelReal[index]
    }
    vDSP_DFT_Execute(inverse, real, imaginary, &frequencyReal, &frequencyImaginary)
    let scale = Float(1) / Float(size * transformSize)
    return (0..<size).map {
      (frequencyReal[$0] * chirpReal[$0] - frequencyImaginary[$0] * chirpImaginary[$0])
        * scale
    }
  }

  package func overlap(spectrum: [Float], frames: Int) throws -> [Float] {
    guard frames > 0, frames <= 2400, spectrum.count == frames * 3530 else {
      throw TTSError.invalidRequest("Invalid Ming spectrum length")
    }
    let length = (frames - 1) * 882 + size
    var pcm = [Float](repeating: 0, count: length)
    var envelope = pcm
    for frame in 0..<frames {
      try Task.checkCancellation()
      let samples = try inverseFrame(
        logMagnitude: (0..<1765).map { spectrum[$0 * frames + frame] },
        phase: (0..<1765).map { spectrum[($0 + 1765) * frames + frame] })
      for index in 0..<size {
        pcm[frame * 882 + index] += samples[index] * window[index]
        envelope[frame * 882 + index] += window[index] * window[index]
      }
    }
    let valid = 1323..<(length - 1323)
    guard valid.allSatisfy({ envelope[$0] > 1e-11 }) else {
      throw TTSError.invalidRequest("Invalid Ming overlap envelope")
    }
    let output = valid.map { pcm[$0] / envelope[$0] }
    guard output.allSatisfy(\.isFinite) else {
      throw TTSError.invalidRequest("Nonfinite Ming waveform")
    }
    return output
  }

  private static func bfloat16(_ value: Float) -> Float {
    let bits = value.bitPattern
    return Float(bitPattern: (bits &+ 0x7FFF &+ ((bits >> 16) & 1)) & 0xFFFF_0000)
  }

  static func trimSilence(_ pcm: [Float]) -> [Float] {
    let frame = 4410
    let tail = 13230
    guard pcm.count >= frame else { return Array(pcm.prefix(tail)) }
    let count = pcm.count / frame
    var last = count - 1
    while last >= 0 {
      let level =
        pcm[(last * frame)..<((last + 1) * frame)].reduce(Float(0)) {
          $0 + abs($1)
        } / Float(frame)
      if level > 0.001 { break }
      last -= 1
    }
    return Array(pcm.prefix(min(count * frame, (last + 1) * frame + tail)))
  }
}
