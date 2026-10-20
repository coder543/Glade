import Accelerate
import Foundation

/// Released 33-frame phase-locking filter, evaluated through native FFTs.
/// No DFT basis tensors, neural weights, or altered voicing rules are required.
final class ParadeePhaseLock {
  private let forward: vDSP_DFT_Setup
  private let inverse: vDSP_DFT_Setup
  private let window: [Float]
  private let smooth: [Float]
  init() throws {
    guard let f = vDSP_DFT_zop_CreateSetup(nil, 1024, .FORWARD) else {
      throw KokoroError.invalidBundle("FFT setup failed")
    }
    guard let i = vDSP_DFT_zop_CreateSetup(nil, 1024, .INVERSE) else {
      vDSP_DFT_DestroySetup(f)
      throw KokoroError.invalidBundle("inverse FFT setup failed")
    }
    forward = f
    inverse = i
    window = (0..<1024).map { Float(0.5 - 0.5 * cos(2 * Double.pi * Double($0) / 1024)) }
    let kernel = (1...33).map { Float(0.5 - 0.5 * cos(2 * Double.pi * Double($0) / 35)) }
    let total = kernel.reduce(Float(0), +)
    smooth = kernel.map { $0 / total }
  }
  deinit {
    vDSP_DFT_DestroySetup(forward)
    vDSP_DFT_DestroySetup(inverse)
  }

  func apply(wave: [Float], source: [Float], f0: [Float]) throws -> [Float] {
    guard wave.count == source.count else {
      throw KokoroError.invalidBundle("phase-filter waveform and source lengths differ")
    }
    let count = wave.count
    guard count > 512, !f0.isEmpty, wave.allSatisfy(\.isFinite), source.allSatisfy(\.isFinite),
      f0.allSatisfy(\.isFinite)
    else {
      throw KokoroError.nonfiniteOutput
    }
    let frames = count / 256 + 1
    let bins = 256
    var sr = [Float](repeating: 0, count: frames * bins)
    var si = sr
    var er = sr
    var ei = sr
    var input = [Float](repeating: 0, count: 1024)
    var imaginary = input
    var real = input
    var imag = input
    func reflected(_ index: Int) -> Int {
      index < 0 ? -index : (index >= count ? 2 * count - 2 - index : index)
    }
    for t in 0..<frames {
      try Task.checkCancellation()
      for n in 0..<1024 { input[n] = wave[reflected(t * 256 + n - 512)] * window[n] }
      vDSP_DFT_Execute(forward, input, imaginary, &real, &imag)
      for b in 0..<bins {
        sr[b * frames + t] = real[b + 86]
        si[b * frames + t] = imag[b + 86]
      }
      for n in 0..<1024 { input[n] = source[reflected(t * 256 + n - 512)] * window[n] }
      vDSP_DFT_Execute(forward, input, imaginary, &real, &imag)
      for b in 0..<bins {
        er[b * frames + t] = real[b + 86]
        ei[b * frames + t] = imag[b + 86]
      }
    }
    var rr = sr
    var ri = si
    for j in rr.indices {
      let magnitude = max(1e-6, hypotf(er[j], ei[j]))
      rr[j] = (sr[j] * er[j] + si[j] * ei[j]) / magnitude
      ri[j] = (si[j] * er[j] - sr[j] * ei[j]) / magnitude
    }
    var dr = sr
    var di = si
    var paddedReal = [Float](repeating: 0, count: frames + 32)
    var paddedImaginary = paddedReal
    var smoothedReal = [Float](repeating: 0, count: frames)
    var smoothedImaginary = smoothedReal
    for b in 0..<bins {
      for t in 0..<frames {
        paddedReal[t + 16] = rr[b * frames + t]
        paddedImaginary[t + 16] = ri[b * frames + t]
      }
      // Positive filter stride performs the same cross-correlation as
      // torch.conv1d, including the asymmetric periodic-Hann kernel.
      vDSP_conv(paddedReal, 1, smooth, 1, &smoothedReal, 1, vDSP_Length(frames), 33)
      vDSP_conv(paddedImaginary, 1, smooth, 1, &smoothedImaginary, 1, vDSP_Length(frames), 33)
      for t in 0..<frames {
        let index = b * frames + t
        guard f0[min(t * 256 / 300, f0.count - 1)] > 60 else {
          dr[index] = 0
          di[index] = 0
          continue
        }
        let r = smoothedReal[t]
        let i = smoothedImaginary[t]
        let em = max(1e-6, hypotf(er[index], ei[index]))
        let rm = max(1e-12, hypotf(r, i))
        let sm = hypotf(sr[index], si[index])
        dr[index] = sm * (er[index] * r - ei[index] * i) / (em * rm) - sr[index]
        di[index] = sm * (er[index] * i + ei[index] * r) / (em * rm) - si[index]
      }
    }
    var result = Array(wave.prefix(count))
    var envelope = [Float](repeating: 0, count: count)
    var delta = envelope
    imaginary = [Float](repeating: 0, count: 1024)
    for t in 0..<frames {
      vDSP_vclr(&input, 1, 1024)
      vDSP_vclr(&imaginary, 1, 1024)
      for b in 0..<bins {
        let k = b + 86
        input[k] = dr[b * frames + t]
        input[1024 - k] = input[k]
        imaginary[k] = di[b * frames + t]
        imaginary[1024 - k] = -imaginary[k]
      }
      vDSP_DFT_Execute(inverse, input, imaginary, &real, &imag)
      for n in 0..<1024 {
        let index = t * 256 + n - 512
        if index >= 0 && index < count {
          delta[index] += real[n] * window[n] / 1024
          envelope[index] += window[n] * window[n]
        }
      }
    }
    for i in result.indices { result[i] += delta[i] / max(1e-8, envelope[i]) }
    guard result.allSatisfy(\.isFinite) else { throw KokoroError.nonfiniteOutput }
    return result
  }
}
