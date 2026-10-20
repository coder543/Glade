import AVFoundation
import Accelerate
import Foundation
import STTMFA

/// The Tiny source pipeline averages channels before its Hann-sinc resampler.
/// Keep the complete reference for CAMP+ mean normalization.
package enum MingTinyReferenceAudio {
  package struct Waveform: Sendable {
    package let pcm: [Float]
    package let sampleRate: Int
  }

  package static func read(_ url: URL) throws -> Waveform {
    let file = try AVAudioFile(forReading: url, commonFormat: .pcmFormatFloat32, interleaved: false)
    let format = file.processingFormat
    guard format.sampleRate.isFinite, format.sampleRate.rounded() == format.sampleRate,
      (8000...192000).contains(format.sampleRate),
      (1...32).contains(format.channelCount),
      file.length > 0, Double(file.length) <= format.sampleRate * 600
    else {
      throw TTSError.invalidRequest(
        "Ming Tiny references must contain at most ten minutes of audio")
    }
    var pcm: [Float] = []
    pcm.reserveCapacity(Int(file.length))
    guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 8192) else {
      throw TTSError.invalidRequest("Cannot allocate Ming Tiny reference buffer")
    }
    while file.framePosition < file.length {
      try Task.checkCancellation()
      try file.read(into: buffer)
      guard buffer.frameLength > 0, let channels = buffer.floatChannelData else {
        throw TTSError.invalidRequest("Cannot read Ming Tiny reference audio")
      }
      for frame in 0..<Int(buffer.frameLength) {
        var value: Float = 0
        for channel in 0..<Int(format.channelCount) { value += channels[channel][frame] }
        value /= Float(format.channelCount)
        guard value.isFinite else {
          throw TTSError.invalidRequest("Nonfinite Ming Tiny reference audio")
        }
        pcm.append(value)
      }
    }
    return Waveform(pcm: pcm, sampleRate: Int(format.sampleRate))
  }

  /// Port of TorchAudio 2.9.1's transforms.Resample kernel and phase order.
  /// See TorchAudio-LICENSE.txt. The default transform constructs its index grid
  /// in Float64, its phase offsets in Float32, then stores the kernel in Float32.
  package static func resample(_ pcm: [Float], from sourceRate: Int, to targetRate: Int) throws
    -> [Float]
  {
    guard (8000...192000).contains(sourceRate), (8000...192000).contains(targetRate),
      !pcm.isEmpty, pcm.count <= sourceRate * 600, pcm.allSatisfy(\.isFinite)
    else { throw TTSError.invalidRequest("Invalid Ming Tiny resampling input") }
    if sourceRate == targetRate { return pcm }
    var a = sourceRate
    var b = targetRate
    while b != 0 { (a, b) = (b, a % b) }
    let source = sourceRate / a
    let target = targetRate / a
    let base = Double(min(source, target)) * 0.99
    let width = Int(ceil(6 * Double(source) / base))
    let kernelSize = 2 * width + source
    guard target * kernelSize <= 4_000_000 else {
      throw TTSError.invalidRequest("Unsupported reference sample-rate ratio")
    }
    // Evaluate one phase at a time instead of retaining the complete phase table.
    let count = (pcm.count * target + source - 1) / source
    var output = [Float](repeating: 0, count: count)
    let padded =
      [Float](repeating: 0, count: width) + pcm
      + [Float](repeating: 0, count: width + source)
    for phase in 0..<target {
      try Task.checkCancellation()
      let phaseOffset = Double(-Float(phase) / Float(target))
      var kernel = [Float](repeating: 0, count: kernelSize)
      for index in 0..<kernelSize {
        let t = max(-6, min(6, (phaseOffset + Double(index - width) / Double(source)) * base))
        let window = pow(cos(t * Double.pi / 12), 2)
        let angle = t * Double.pi
        kernel[index] = Float(
          (angle == 0 ? 1 : sin(angle) / angle) * window * base / Double(source))
      }
      padded.withUnsafeBufferPointer { samples in
        kernel.withUnsafeBufferPointer { weights in
          for index in stride(from: phase, to: count, by: target) {
            let start = (index / target) * source
            var value: Float = 0
            vDSP_dotpr(
              samples.baseAddress! + start, 1, weights.baseAddress!, 1, &value,
              vDSP_Length(kernelSize))
            output[index] = value
          }
        }
      }
    }
    guard output.allSatisfy(\.isFinite) else {
      throw TTSError.invalidRequest("Nonfinite resampled reference audio")
    }
    return output
  }

  package static func speakerFeatures(_ pcm: [Float]) throws -> (values: [Float], frames: Int) {
    guard (400...9_600_000).contains(pcm.count), pcm.allSatisfy(\.isFinite) else {
      throw TTSError.invalidRequest(
        "CAMP+ requires between 25 milliseconds and ten minutes of reference audio")
    }
    let frames = 1 + (pcm.count - 400) / 160
    var output = [Float](repeating: 0, count: frames * 80)
    var error = [CChar](repeating: 0, count: 1024)
    let status = glade_campplus_features(
      pcm, Int32(pcm.count), &output, Int32(output.count), &error, error.count)
    guard status == 0 else {
      throw TTSError.invalidRequest(
        String(decoding: error.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self))
    }
    return (output, frames)
  }
}
