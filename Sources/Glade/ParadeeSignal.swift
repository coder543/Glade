import Accelerate
import Foundation
import STTAccelerate

/// Paradee V1.1's source-filter head. The learned graph supplies compact gains;
/// the original harmonic sources and centered STFTs retain their native grids.
struct ParadeeSignal: Sendable {
  private struct Tensor: Decodable {
    let offset, count: Int
    let shape: [Int]
  }

  private let warp, burstWarp, window, burstWindow: [Float]
  private static let parameterChannels = 1282
  private static let burstChannels = 96
  private static let maximumFrames = 8192

  init(directory: URL) throws {
    let layoutURL = directory.appendingPathComponent("signal.json")
    let weightsURL = directory.appendingPathComponent("signal.f32")
    let layoutHandle = try FileHandle(forReadingFrom: layoutURL)
    defer { try? layoutHandle.close() }
    guard try layoutHandle.seekToEnd() <= 16_384 else {
      throw KokoroError.invalidBundle("Paradee signal layout is too large")
    }
    try layoutHandle.seek(toOffset: 0)
    let layoutData = try layoutHandle.read(upToCount: 16_385) ?? Data()
    guard layoutData.count <= 16_384 else {
      throw KokoroError.invalidBundle("Paradee signal layout is too large")
    }
    let layout = try JSONDecoder().decode([String: Tensor].self, from: layoutData)
    let expected = [
      "head.M": [301, 80], "head.Mb": [76, 24], "head.window": [600], "head.wb": [150],
    ]
    guard Set(layout.keys) == Set(expected.keys) else {
      throw KokoroError.invalidBundle("Paradee signal buffers are incomplete")
    }
    let handle = try FileHandle(forReadingFrom: weightsURL)
    defer { try? handle.close() }
    guard try handle.seekToEnd() == 26_654 * 4 else {
      throw KokoroError.invalidBundle("Paradee signal storage has the wrong size")
    }
    try handle.seek(toOffset: 0)
    guard let data = try handle.read(upToCount: 26_654 * 4 + 1), data.count == 26_654 * 4 else {
      throw KokoroError.invalidBundle("Paradee signal storage is truncated")
    }
    let values = data.withUnsafeBytes { bytes in
      (0..<26_654).map { index in
        Float(
          bitPattern: UInt32(
            littleEndian: bytes.loadUnaligned(fromByteOffset: index * 4, as: UInt32.self)))
      }
    }
    var covered = Set<Int>()
    var buffers: [String: [Float]] = [:]
    for (name, shape) in expected {
      guard let tensor = layout[name], tensor.shape == shape,
        tensor.count == shape.reduce(1, *), tensor.offset >= 0,
        tensor.offset <= values.count - tensor.count
      else { throw KokoroError.invalidBundle("Invalid Paradee signal tensor \(name)") }
      let range = tensor.offset..<(tensor.offset + tensor.count)
      guard range.allSatisfy({ covered.insert($0).inserted }) else {
        throw KokoroError.invalidBundle("Paradee signal tensors overlap")
      }
      buffers[name] = Array(values[range])
    }
    try self.init(
      warp: buffers["head.M"]!, burstWarp: buffers["head.Mb"]!,
      window: buffers["head.window"]!, burstWindow: buffers["head.wb"]!)
  }

  static func validateResources(in directory: URL) throws {
    _ = try Self(directory: directory)
  }

  init(warp: [Float], burstWarp: [Float], window: [Float], burstWindow: [Float]) throws {
    guard warp.count == 301 * 80, burstWarp.count == 76 * 24,
      window.count == 600, burstWindow.count == 150,
      warp.allSatisfy(\.isFinite), burstWarp.allSatisfy(\.isFinite),
      window.allSatisfy({ $0.isFinite && $0 >= 0 }),
      burstWindow.allSatisfy({ $0.isFinite && $0 >= 0 }),
      window.contains(where: { $0 > 0 }), burstWindow.contains(where: { $0 > 0 })
    else { throw KokoroError.invalidBundle("Invalid Paradee signal buffers") }
    self.warp = warp
    self.burstWarp = burstWarp
    self.window = window
    self.burstWindow = burstWindow
  }

  /// Inputs contain only the valid acoustic rows, in channel-major order.
  /// An explicit Gaussian vector permits comparisons with the original model.
  func render(
    parameters: [Float], burst: [Float], f0: [Float], seed: UInt64,
    gaussian: [Float]? = nil, initialCycles: Double = 0,
    onStage: ((String, Double) -> Void)? = nil
  ) throws -> [Float] {
    let clock = ContinuousClock()
    var tick = clock.now
    func mark(_ name: String) {
      guard let onStage else { return }
      let now = clock.now
      let elapsed = tick.duration(to: now).components
      onStage(name, Double(elapsed.seconds) + Double(elapsed.attoseconds) * 1e-18)
      tick = now
    }
    let n = f0.count
    guard n > 1, n <= Self.maximumFrames,
      parameters.count == Self.parameterChannels * n, burst.count == Self.burstChannels * n,
      parameters.allSatisfy(\.isFinite), burst.allSatisfy(\.isFinite)
    else { throw KokoroError.invalidBundle("Invalid Paradee signal head dimensions") }
    let source = try Self.harmonicSource(f0: f0, initialCycles: initialCycles)
    mark("harmonic_source")
    let sampleCount = n * 300
    let noise = gaussian ?? KokoroSignal.gaussian(count: sampleCount, seed: seed)
    guard noise.count == sampleCount, noise.allSatisfy(\.isFinite) else {
      throw KokoroError.invalidBundle("Invalid Paradee signal noise")
    }
    let frames = n * 2 + 1
    var coarse = [Float](repeating: 0, count: frames * 8 * 80)
    var shifts = [Float](repeating: 0, count: frames)
    for t in 0..<frames {
      let valid = min(t, frames - 2)
      let row = valid / 2
      let group = valid % 2
      for c in 0..<8 {
        for point in 0..<80 {
          coarse[(t * 8 + c) * 80 + point] = parameters[(group * 641 + c * 80 + point) * n + row]
        }
      }
      shifts[t] = 0.5 * tanhf(parameters[(group * 641 + 640) * n + row])
    }
    var gains = [Float](repeating: 0, count: frames * 8 * 301)
    stt_sgemm(
      false, true, Int32(frames * 8), 301, 80, 1,
      coarse, 80, warp, 80, 0, &gains, 301)
    mark("main_gain_interpolation")
    let main = try Fourier(size: 600, hop: 150, window: window)
    mark("main_fft_setup")
    var harmonic = try main.spectrum(source.samples)
    mark("harmonic_stft")
    let plain = try main.spectrum(noise)
    mark("noise_stft")
    var modulated: [Spectrum] = []
    for m in 1...2 {
      let angleScale = Float(2 * Double.pi * Double(m))
      var angles = source.cycles.map { $0 * angleScale }
      var sine = angles
      var cosine = angles
      var count = Int32(sampleCount)
      vvsincosf(&sine, &cosine, &angles, &count)
      for wave in [cosine, sine] {
        let values = noise.indices.map { noise[$0] * source.voiced[$0] * wave[$0] }
        modulated.append(try main.spectrum(values))
      }
    }
    mark("periodic_noise_stft")
    try Self.filter(
      harmonic: &harmonic, plain: plain, modulated: modulated,
      gains: gains, shifts: shifts, f0: f0)
    mark("main_filter")
    var output = try main.inverse(harmonic, length: sampleCount)
    mark("main_istft")
    let burstFrames = n * 4 + 1
    var burstCoarse = [Float](repeating: 0, count: burstFrames * 24)
    for t in 0..<burstFrames {
      let valid = min(t, burstFrames - 2)
      for point in 0..<24 {
        burstCoarse[t * 24 + point] = burst[((valid % 4) * 24 + point) * n + valid / 4]
      }
    }
    var burstGain = [Float](repeating: 0, count: burstFrames * 76)
    stt_sgemm(
      false, true, Int32(burstFrames), 76, 24, 1,
      burstCoarse, 24, burstWarp, 24, 0, &burstGain, 76)
    mark("burst_gain_interpolation")
    let short = try Fourier(size: 150, hop: 75, window: burstWindow)
    mark("burst_fft_setup")
    var burstSpectrum = try short.spectrum(Array(noise.reversed()))
    mark("burst_stft")
    for index in burstGain.indices {
      let gain = expf(min(burstGain[index], 6))
      burstSpectrum.real[index] *= gain
      burstSpectrum.imaginary[index] *= gain
    }
    mark("burst_filter")
    let pulse = try short.inverse(burstSpectrum, length: sampleCount)
    mark("burst_istft")
    for i in output.indices { output[i] += pulse[i] }
    guard output.allSatisfy(\.isFinite) else { throw KokoroError.nonfiniteOutput }
    return output
  }

  struct Source {
    let samples, cycles, voiced: [Float]
  }

  private struct SpectrumView {
    let real, imaginary: UnsafePointer<Float>
  }

  /// All spectrum buffers remain borrowed until the innermost body returns.
  /// Only four modulation sources are visited; pointers never escape this scope.
  private static func withSpectrumViews<Result>(
    _ spectra: [Spectrum], body: ([SpectrumView]) throws -> Result
  ) throws -> Result {
    var views: [SpectrumView] = []
    func visit(_ index: Int) throws -> Result {
      if index == spectra.count { return try body(views) }
      return try spectra[index].real.withUnsafeBufferPointer { real in
        try spectra[index].imaginary.withUnsafeBufferPointer { imaginary in
          guard let real = real.baseAddress, let imaginary = imaginary.baseAddress else {
            throw KokoroError.invalidBundle("Empty Paradee spectrum")
          }
          views.append(SpectrumView(real: real, imaginary: imaginary))
          defer { views.removeLast() }
          return try visit(index + 1)
        }
      }
    }
    return try visit(0)
  }

  private static func filter(
    harmonic: inout Spectrum, plain: Spectrum, modulated: [Spectrum],
    gains: [Float], shifts: [Float], f0: [Float]
  ) throws {
    let frames = f0.count * 2 + 1
    let count = frames * 301
    guard modulated.count == 4,
      modulated.allSatisfy({ $0.real.count == count && $0.imaginary.count == count }),
      harmonic.real.count == count, harmonic.imaginary.count == count,
      plain.real.count == count, plain.imaginary.count == count,
      gains.count == frames * 8 * 301, shifts.count == frames
    else { throw KokoroError.invalidBundle("Invalid Paradee filter dimensions") }
    // Transcendental functions run in bounded FP32 vectors. Stable scalar hypot
    // and all four signed noise additions retain the original operation order.
    let filterBatch = 64 * 301
    var logarithms = [Float](repeating: 0, count: filterBatch * 2)
    var amplitudes = logarithms
    var phaseAngles = [Float](repeating: 0, count: filterBatch)
    var sines = phaseAngles
    var cosines = phaseAngles
    try withSpectrumViews(modulated) { modulation in
      let m0 = modulation[0]
      let m1 = modulation[1]
      let m2 = modulation[2]
      let m3 = modulation[3]
      try gains.withUnsafeBufferPointer { gainBuffer in
        let gain = gainBuffer.baseAddress!
        try plain.real.withUnsafeBufferPointer { plainRealBuffer in
          let plainReal = plainRealBuffer.baseAddress!
          try plain.imaginary.withUnsafeBufferPointer { plainImaginaryBuffer in
            let plainImaginary = plainImaginaryBuffer.baseAddress!
            try harmonic.real.withUnsafeMutableBufferPointer { harmonicRealBuffer in
              let harmonicReal = harmonicRealBuffer.baseAddress!
              try harmonic.imaginary.withUnsafeMutableBufferPointer { harmonicImaginaryBuffer in
                let harmonicImaginary = harmonicImaginaryBuffer.baseAddress!
                for first in stride(from: 0, to: frames, by: 64) {
                  try Task.checkCancellation()
                  let last = min(first + 64, frames)
                  let count = (last - first) * 301
                  for t in first..<last {
                    let pitch = max(f0[min(t / 2, f0.count - 1)], 60)
                    for k in 0..<301 {
                      let local = (t - first) * 301 + k
                      let g = t * 8 * 301 + k
                      logarithms[local] = min(gain[g], 6)
                      logarithms[count + local] = min(gain[g + 903], 6)
                      phaseAngles[local] = 2 * Float.pi * (Float(k) * 40 / pitch) * shifts[t]
                    }
                  }
                  var exponentCount = Int32(count * 2)
                  var angleCount = Int32(count)
                  vvexpf(&amplitudes, logarithms, &exponentCount)
                  vvsincosf(&sines, &cosines, phaseAngles, &angleCount)
                  amplitudes.withUnsafeBufferPointer { amplitudeBuffer in
                    let amplitude = amplitudeBuffer.baseAddress!
                    sines.withUnsafeBufferPointer { sineBuffer in
                      let sine = sineBuffer.baseAddress!
                      cosines.withUnsafeBufferPointer { cosineBuffer in
                        let cosine = cosineBuffer.baseAddress!
                        for t in first..<last {
                          for k in 0..<301 {
                            let local = (t - first) * 301 + k
                            let offset = t * 301 + k
                            let g = t * 8 * 301 + k
                            let harmonicGain = amplitude[local]
                            let ur = gain[g + 301]
                            let ui = gain[g + 602]
                            let norm = max(hypotf(ur, ui), 1e-4)
                            let hr = harmonicGain * (ur / norm)
                            let hi = harmonicGain * (ui / norm)
                            let filterReal = hr * cosine[local] - hi * sine[local]
                            let filterImaginary = hr * sine[local] + hi * cosine[local]
                            var mr: Float = 0
                            var mi: Float = 0
                            mr += gain[g + 1204] * m0.real[offset]
                            mi += gain[g + 1204] * m0.imaginary[offset]
                            mr += gain[g + 1505] * m1.real[offset]
                            mi += gain[g + 1505] * m1.imaginary[offset]
                            mr += gain[g + 1806] * m2.real[offset]
                            mi += gain[g + 1806] * m2.imaginary[offset]
                            mr += gain[g + 2107] * m3.real[offset]
                            mi += gain[g + 2107] * m3.imaginary[offset]
                            let nr = plainReal[offset] + mr
                            let ni = plainImaginary[offset] + mi
                            let noiseGain = amplitude[count + local]
                            let er = harmonicReal[offset]
                            let ei = harmonicImaginary[offset]
                            harmonicReal[offset] =
                              er * filterReal - ei * filterImaginary + nr * noiseGain
                            harmonicImaginary[offset] =
                              er * filterImaginary + ei * filterReal + ni * noiseGain
                          }
                        }
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }

  static func harmonicSource(f0: [Float], initialCycles: Double = 0) throws -> Source {
    guard !f0.isEmpty, f0.count <= maximumFrames, f0.allSatisfy(\.isFinite), initialCycles.isFinite
    else {
      throw KokoroError.invalidBundle("Invalid Paradee pitch curve")
    }
    let sampleCount = f0.count * 300
    let advances = f0.map { Double($0) * 300 / 24000 }
    var accumulated: Double = 0
    var centres = [Float](repeating: 0, count: f0.count)
    for i in f0.indices {
      accumulated += advances[i]
      let cycles = (accumulated + initialCycles).truncatingRemainder(dividingBy: 1)
      centres[i] = Float(cycles < 0 ? cycles + 1 : cycles)
    }
    var cycles = [Float](repeating: 0, count: sampleCount)
    var voiced = cycles
    for sample in 0..<sampleCount {
      let position = (Float(sample) + 0.5) / 300 - 0.5
      let i = max(0, min(f0.count - 1, Int(floorf(position))))
      let fraction = max(0, min(1, position - Float(i)))
      let advance = i + 1 < f0.count ? Float(advances[i + 1]) : 0
      cycles[sample] = centres[i] + fraction * advance
      voiced[sample] = f0[sample / 300] > 10 ? 1 : 0
    }
    var samples = [Float](repeating: 0, count: sampleCount)
    var angles = samples
    var sine = samples
    try cycles.withUnsafeBufferPointer { cycleInput in
      try samples.withUnsafeMutableBufferPointer { sampleOutput in
        try angles.withUnsafeMutableBufferPointer { angleBuffer in
          try sine.withUnsafeMutableBufferPointer { sineBuffer in
            for harmonic in 1...64 {
              try Task.checkCancellation()
              var scale = 2 * Float.pi * Float(harmonic)
              vDSP_vsmul(
                cycleInput.baseAddress!, 1, &scale, angleBuffer.baseAddress!, 1,
                vDSP_Length(sampleCount))
              var count = Int32(sampleCount)
              vvsinf(sineBuffer.baseAddress!, angleBuffer.baseAddress!, &count)
              for frame in f0.indices where f0[frame] > 10 && f0[frame] * Float(harmonic) < 11000 {
                let offset = frame * 300
                vDSP_vadd(
                  sampleOutput.baseAddress! + offset, 1, sineBuffer.baseAddress! + offset, 1,
                  sampleOutput.baseAddress! + offset, 1, 300)
              }
            }
            var amplitude: Float = 0.1
            vDSP_vsmul(
              sampleOutput.baseAddress!, 1, &amplitude, sampleOutput.baseAddress!, 1,
              vDSP_Length(sampleCount))
          }
        }
      }
    }
    return Source(samples: samples, cycles: cycles, voiced: voiced)
  }

  struct Spectrum {
    var real, imaginary: [Float]
  }

  /// A factor-five decomposition preserves the native frequency grid. The
  /// 30-point inner transform uses the even bins of a zero-padded 60-point DFT.
  final class Fourier {
    let size, hop, bins, innerSize, transformSize, frequencyStride: Int
    let window, twiddleReal, twiddleImaginary: [Float]
    let forward, backward: vDSP_DFT_Setup
    // Each plan belongs to one synchronous render. Workspaces are nonaliasing
    // and owned here, avoiding per-element Array exclusivity checks.
    let real, imaginary, frequencyReal, frequencyImaginary: UnsafeMutablePointer<Float>
    let innerReal, innerImaginary, innerFrequencyReal,
      innerFrequencyImaginary: UnsafeMutablePointer<Float>

    init(size: Int, hop: Int, window: [Float]) throws {
      guard (size == 600 && hop == 150) || (size == 150 && hop == 75),
        window.count == size, window.allSatisfy(\.isFinite)
      else { throw KokoroError.invalidBundle("Invalid Paradee FFT dimensions") }
      self.size = size
      self.hop = hop
      self.bins = size / 2 + 1
      self.innerSize = size / 5
      self.transformSize = size == 600 ? 120 : 60
      self.frequencyStride = transformSize / innerSize
      self.window = window
      guard let forward = vDSP_DFT_zop_CreateSetup(nil, vDSP_Length(transformSize), .FORWARD) else {
        throw KokoroError.invalidBundle("Cannot initialize Paradee FFT")
      }
      guard let backward = vDSP_DFT_zop_CreateSetup(nil, vDSP_Length(transformSize), .INVERSE)
      else {
        vDSP_DFT_DestroySetup(forward)
        throw KokoroError.invalidBundle("Cannot initialize Paradee inverse FFT")
      }
      self.forward = forward
      self.backward = backward
      twiddleReal = (0..<(size * 5)).map {
        let frequency = $0 / 5
        let part = $0 % 5
        return Float(cos(2 * Double.pi * Double(frequency * part) / Double(size)))
      }
      twiddleImaginary = (0..<(size * 5)).map {
        let frequency = $0 / 5
        let part = $0 % 5
        return Float(-sin(2 * Double.pi * Double(frequency * part) / Double(size)))
      }
      real = .allocate(capacity: size)
      imaginary = .allocate(capacity: size)
      frequencyReal = .allocate(capacity: size)
      frequencyImaginary = .allocate(capacity: size)
      innerReal = .allocate(capacity: transformSize)
      innerImaginary = .allocate(capacity: transformSize)
      innerFrequencyReal = .allocate(capacity: transformSize * 5)
      innerFrequencyImaginary = .allocate(capacity: transformSize * 5)
      for buffer in [real, imaginary, frequencyReal, frequencyImaginary] {
        buffer.initialize(repeating: 0, count: size)
      }
      for buffer in [innerReal, innerImaginary] {
        buffer.initialize(repeating: 0, count: transformSize)
      }
      for buffer in [innerFrequencyReal, innerFrequencyImaginary] {
        buffer.initialize(repeating: 0, count: transformSize * 5)
      }
    }

    deinit {
      vDSP_DFT_DestroySetup(forward)
      vDSP_DFT_DestroySetup(backward)
      for buffer in [real, imaginary, frequencyReal, frequencyImaginary] {
        buffer.deinitialize(count: size)
        buffer.deallocate()
      }
      for buffer in [innerReal, innerImaginary] {
        buffer.deinitialize(count: transformSize)
        buffer.deallocate()
      }
      for buffer in [innerFrequencyReal, innerFrequencyImaginary] {
        buffer.deinitialize(count: transformSize * 5)
        buffer.deallocate()
      }
    }

    func spectrum(_ input: [Float]) throws -> Spectrum {
      guard input.count > size / 2, input.count.isMultiple(of: hop) else {
        throw KokoroError.invalidBundle("Invalid Paradee STFT input")
      }
      let frames = input.count / hop + 1
      var result = Spectrum(
        real: [Float](repeating: 0, count: frames * bins),
        imaginary: [Float](repeating: 0, count: frames * bins))
      for t in 0..<frames {
        try Task.checkCancellation()
        for i in 0..<size {
          var position = t * hop + i - size / 2
          if position < 0 { position = -position }
          if position >= input.count { position = 2 * input.count - 2 - position }
          real[i] = input[position] * window[i]
          imaginary[i] = 0
        }
        transform(inverse: false, outputCount: bins)
        for k in 0..<bins {
          result.real[t * bins + k] = frequencyReal[k]
          result.imaginary[t * bins + k] = (k == 0 || k == bins - 1) ? 0 : frequencyImaginary[k]
        }
      }
      return result
    }

    func inverse(_ spectrum: Spectrum, length: Int) throws -> [Float] {
      guard length > size / 2, length.isMultiple(of: hop) else {
        throw KokoroError.invalidBundle("Invalid Paradee inverse STFT length")
      }
      let frames = length / hop + 1
      guard spectrum.real.count == frames * bins, spectrum.imaginary.count == frames * bins else {
        throw KokoroError.invalidBundle("Invalid Paradee inverse STFT input")
      }
      var result = [Float](repeating: 0, count: length)
      var envelope = result
      let scale = Float(1) / Float(size)
      for t in 0..<frames {
        try Task.checkCancellation()
        for i in 0..<size {
          let k = min(i, size - i)
          real[i] = spectrum.real[t * bins + k]
          let im: Float = (i == 0 || i == size / 2) ? 0 : spectrum.imaginary[t * bins + k]
          imaginary[i] = i <= size / 2 ? im : -im
        }
        transform(inverse: true, outputCount: size)
        for i in 0..<size {
          let position = t * hop + i - size / 2
          if position >= 0 && position < length {
            result[position] += frequencyReal[i] * scale * window[i]
            envelope[position] += window[i] * window[i]
          }
        }
      }
      guard envelope.allSatisfy({ $0 > 1e-11 && $0.isFinite }) else {
        throw KokoroError.invalidBundle("Invalid Paradee overlap envelope")
      }
      for i in result.indices { result[i] /= envelope[i] }
      return result
    }

    private func transform(inverse: Bool, outputCount: Int) {
      let setup = inverse ? backward : forward
      for part in 0..<5 {
        for j in 0..<innerSize {
          innerReal[j] = real[5 * j + part]
          innerImaginary[j] = imaginary[5 * j + part]
        }
        // For size150 the unused second half remains zero: DFT inputs are
        // immutable, and only the first30 workspace elements are overwritten.
        vDSP_DFT_Execute(
          setup, innerReal, innerImaginary,
          innerFrequencyReal + part * transformSize, innerFrequencyImaginary + part * transformSize)
      }
      for k in 0..<outputCount {
        let q = (k % innerSize) * frequencyStride
        var sumReal: Float = 0
        var sumImaginary: Float = 0
        for part in 0..<5 {
          let offset = part * transformSize + q
          let r = innerFrequencyReal[offset]
          let i = innerFrequencyImaginary[offset]
          let wr = twiddleReal[k * 5 + part]
          let wi = inverse ? -twiddleImaginary[k * 5 + part] : twiddleImaginary[k * 5 + part]
          sumReal += r * wr - i * wi
          sumImaginary += r * wi + i * wr
        }
        frequencyReal[k] = sumReal
        frequencyImaginary[k] = sumImaginary
      }
    }
  }
}
