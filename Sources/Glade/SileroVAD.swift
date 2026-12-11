import Foundation
import os

#if canImport(CoreAI)
  import CoreAI
#endif

public struct SpeechProbability: Sendable {
  public let startSample: Int64
  public let sampleCount: Int
  public let probability: Float
  public init(startSample: Int64, sampleCount: Int = 512, probability: Float) {
    self.startSample = startSample
    self.sampleCount = sampleCount
    self.probability = probability
  }
}

/// Streaming voice-activity detector over mono 16 kHz Float PCM.
/// `analyze` prepares lazily on first call and throws `STTError.busy`
/// under concurrency; `reset()` clears stream state without unloading.
public protocol VoiceActivityDetecting: Sendable {
  func prepare() async throws
  func reset() async throws
  func unload() async throws
  func analyze(_ samples: STTMono16kPCM, final: Bool) async throws -> [SpeechProbability]
  /// Samples per analysis batch: feeding exact multiples
  /// leaves no un-analyzed residue inside the detector.
  var batchSampleCount: Int { get async }
}

extension VoiceActivityDetecting {
  public var batchSampleCount: Int { get async { 4096 } }
}


/// Pinned Silero 16-kHz VAD, with persistent LSTM state and 64-sample context.
/// Independent convolutions are batched; recurrent updates retain frame order.
#if canImport(CoreAI)
  public actor SileroVAD: VoiceActivityDetecting {
    public enum ComputePolicy: String, Sendable {
      case cpu
      case ane
    }
    private let directory: URL
    private let computePolicy: ComputePolicy
    private let frames: Int
    /// Calls retain incomplete batches. Live clients should select a bundle
    /// whose batch fits their update interval (eight frames = 256 ms).
    public var batchSampleCount: Int { frames * 512 }
    private var function: InferenceFunction?
    private var pending: [Float] = []
    private var context = [Float](repeating: 0, count: 64)
    private var hidden = STTTileTensor(128, 1)
    private var cell = STTTileTensor(128, 1)
    private var consumed: Int64 = 0
    private var busy = false
    private let signposter = OSSignposter(subsystem: "Glade", category: "VAD")

    /// An embedded bundle or the companion bundle in a Glade model store.
    public static func recordingDirectory(for modelDirectory: URL) -> URL? {
      [
        modelDirectory.appendingPathComponent("silero"),
        modelDirectory.deletingLastPathComponent().appendingPathComponent("silero"),
      ]
      .first {
        FileManager.default.fileExists(atPath: $0.appendingPathComponent("metadata.json").path)
          && CoreAIModelAsset.existing(in: $0, named: "silero") != nil
      }
    }

    public init(directory: URL, computePolicy: ComputePolicy = .cpu) throws {
      struct Metadata: Decodable {
        let format_version: Int
        let model: String
        let revision: String
        let frames: Int
        let samples_per_frame: Int
        let context: Int
      }
      let metadata = try BundleJSON.decode(Metadata.self, directory: directory, file: "metadata.json")
      guard metadata.format_version == 1, metadata.model == "silero-vad-16k",
        !metadata.revision.isEmpty,
        (1...64).contains(metadata.frames), metadata.samples_per_frame == 512,
        metadata.context == 64
      else {
        throw STTError.unsupportedConfiguration("unsupported Silero VAD configuration")
      }
      self.directory = directory
      self.computePolicy = computePolicy
      frames = metadata.frames
    }

    public func prepare() async throws {
      if function != nil { return }
      let url = directory.appendingPathComponent("silero.aimodel")
      let options: SpecializationOptions =
        computePolicy == .cpu
        ? .cpuOnly : SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
      let loaded = try await CoreAIModelAsset.loadFunctions(
        asset: url, options: options, names: ["main"], onRetry: { _ in })
      guard let loadedFunction = loaded["main"] else {
        throw STTError.missingOutput("Silero/main")
      }
      function = loadedFunction
    }

    public func reset() async throws {
      pending = []
      context = .init(repeating: 0, count: 64)
      consumed = 0
      hidden = STTTileTensor(128, 1)
      cell = STTTileTensor(128, 1)
    }
    public func unload() async {
      function = nil
      try? await reset()
    }

    public func analyze(_ samples16k: STTMono16kPCM, final: Bool = false) async throws -> [SpeechProbability]
    {
      let samples = samples16k.samples
      try requireIdle(&busy, STTError.busy)
      defer { busy = false }
      try await prepare()
      pending.append(contentsOf: samples)
      var probabilities: [SpeechProbability] = []
      let count = frames * 512
      while pending.count >= count || (final && !pending.isEmpty) {
        try Task.checkCancellation()
        let valid = min(count, pending.count)
        let pcm =
          context + Array(pending.prefix(valid)) + [Float](repeating: 0, count: count - valid)
        var windows = [Float16]()
        windows.reserveCapacity(frames * 576)
        for frame in 0..<frames {
          windows += pcm[(frame * 512)..<(frame * 512 + 576)].map(Float16.init)
        }
        var audio = NDArray(shape: [frames, 1, 1, 576], scalarType: .float16)
        var view = audio.mutableView(as: Float16.self)
        view.copyElements(fromContentsOf: windows)
        let interval = signposter.beginInterval("Silero VAD", id: signposter.makeSignpostID())
        let result: (STTTileTensor, STTTileTensor, STTTileTensor)
        do {
          var output = try await function!.run(inputs: [
            "audio": audio, "h": hidden.array(), "c": cell.array(),
          ])
          guard let p = output.remove("probability")?.ndArray,
            let h = output.remove("next_h")?.ndArray, let c = output.remove("next_c")?.ndArray
          else {
            throw STTError.missingOutput("Silero outputs")
          }
          result = (STTTileTensor(p), STTTileTensor(h), STTTileTensor(c))
        } catch {
          signposter.endInterval("Silero VAD", interval)
          throw error
        }
        signposter.endInterval("Silero VAD", interval)
        guard result.0.values.allSatisfy(\.isFinite), result.1.values.allSatisfy(\.isFinite),
          result.2.values.allSatisfy(\.isFinite)
        else { throw STTError.nonfiniteOutput }
        hidden = result.1
        cell = result.2
        for frame in 0..<((valid + 511) / 512) {
          probabilities.append(
            SpeechProbability(
              startSample: consumed + Int64(frame * 512),
              sampleCount: min(512, valid - frame * 512), probability: Float(result.0.values[frame])
            ))
        }
        context = Array(pcm[(64 + valid - 64)..<(64 + valid)])
        pending.removeFirst(valid)
        consumed += Int64(valid)
      }
      return probabilities
    }
  }

#endif

/// Stateful speech/silence hysteresis over Silero probabilities. State is in
/// sample time, independent of how callers divide streaming buffers.
public struct STTSpeechActivity: Sendable {
  private var triggered = false
  private var quietSamples = 0
  private let onset: Float
  private let offset: Float
  private let hangoverSamples: Int

  public init(onset: Float = 0.5, offset: Float = 0.35, hangoverSeconds: Double = 0.25) throws {
    guard onset.isFinite, offset.isFinite, (0...1).contains(offset), offset <= onset,
      onset <= 1, hangoverSeconds.isFinite, (0...60).contains(hangoverSeconds)
    else {
      throw STTError.invalidInput("invalid speech activity thresholds")
    }
    self.onset = onset
    self.offset = offset
    hangoverSamples = Int(hangoverSeconds * 16000)
  }

  /// True if any part of this batch was active, including silence hangover.
  public mutating func consume(_ probabilities: [SpeechProbability]) -> Bool {
    var active = false
    for frame in probabilities {
      let frameActive = consume(frame)
      active = active || frameActive
    }
    return active
  }

  mutating func consume(_ frame: SpeechProbability) -> Bool {
    if frame.probability >= onset {
      triggered = true
      quietSamples = 0
    } else if triggered && frame.probability < offset {
      quietSamples += frame.sampleCount
      if quietSamples >= hangoverSamples { triggered = false }
    } else {
      quietSamples = 0
    }
    return triggered
  }

  public mutating func reset() {
    triggered = false
    quietSamples = 0
  }
}
