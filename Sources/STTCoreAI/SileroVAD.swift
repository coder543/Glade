#if canImport(CoreAI)
import CoreAI
#endif
import Foundation
import os

public struct SpeechProbability: Sendable {
    public let startSample: Int64
    public let sampleCount: Int
    public let probability: Float
    public init(startSample: Int64, sampleCount: Int = 512, probability: Float) {
        self.startSample = startSample; self.sampleCount = sampleCount; self.probability = probability
    }
}

public protocol VoiceActivityDetecting: Sendable {
    func prepare() async throws
    func reset() async
    func unload() async
    func analyze(_ samples: [Float], final: Bool) async throws -> [SpeechProbability]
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
    private var function: InferenceFunction?
    private var pending: [Float] = []
    private var context = [Float](repeating: 0, count: 64)
    private var hidden = GraniteTileTensor(128, 1)
    private var cell = GraniteTileTensor(128, 1)
    private var consumed: Int64 = 0
    private var busy = false
    private let signposter = OSSignposter(subsystem: "STTCoreAI", category: "VAD")

    public init(directory: URL, computePolicy: ComputePolicy = .cpu) throws {
        struct Metadata: Decodable { let format_version: Int; let model: String; let revision: String; let frames: Int; let samples_per_frame: Int; let context: Int }
        let metadata = try JSONDecoder().decode(Metadata.self, from: Data(contentsOf: directory.appendingPathComponent("metadata.json")))
        guard metadata.format_version == 1, metadata.model == "silero-vad-16k",
              metadata.revision == "5cd7945676eb32225748052e2e6a0580e4686a08",
              (1...64).contains(metadata.frames), metadata.samples_per_frame == 512, metadata.context == 64 else {
            throw GraniteError.invalidBundle("unsupported Silero VAD configuration")
        }
        self.directory = directory; self.computePolicy = computePolicy; frames = metadata.frames
    }

    public func prepare() async throws {
        if function != nil { return }
        let url = directory.appendingPathComponent("silero.aimodel")
        let options: SpecializationOptions = computePolicy == .cpu
            ? .cpuOnly : SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
        func load() async throws -> InferenceFunction {
            let model = try await AIModel(contentsOf: url, options: options)
            guard let function = try model.loadFunction(named: "main") else { throw GraniteError.missingOutput("Silero/main") }
            return function
        }
        do { function = try await load() }
        catch {
            try Task.checkCancellation()
            try AIModelCache.default.deleteEntry(for: url, options: options)
            function = try await load()
        }
    }

    public func reset() {
        pending = []; context = .init(repeating: 0, count: 64); consumed = 0
        hidden = GraniteTileTensor(128, 1); cell = GraniteTileTensor(128, 1)
    }
    public func unload() { function = nil; reset() }

    public func analyze(_ samples: [Float], final: Bool = false) async throws -> [SpeechProbability] {
        guard !busy else { throw GraniteError.invalidBundle("VAD analysis is already running") }
        busy = true
        defer { busy = false }
        try await prepare()
        pending.append(contentsOf: samples)
        var probabilities: [SpeechProbability] = []
        let count = frames * 512
        while pending.count >= count || (final && !pending.isEmpty) {
            try Task.checkCancellation()
            let valid = min(count, pending.count)
            let pcm = context + Array(pending.prefix(valid)) + [Float](repeating: 0, count: count - valid)
            var windows = [Float16](); windows.reserveCapacity(frames * 576)
            for frame in 0..<frames { windows += pcm[(frame * 512)..<(frame * 512 + 576)].map(Float16.init) }
            var audio = NDArray(shape: [frames, 1, 1, 576], scalarType: .float16)
            var view = audio.mutableView(as: Float16.self)
            view.copyElements(fromContentsOf: windows)
            let interval = signposter.beginInterval("Silero VAD", id: signposter.makeSignpostID())
            let result: (GraniteTileTensor, GraniteTileTensor, GraniteTileTensor)
            do {
                var output = try await function!.run(inputs: ["audio": audio, "h": hidden.array(), "c": cell.array()])
                guard let p = output.remove("probability")?.ndArray,
                      let h = output.remove("next_h")?.ndArray, let c = output.remove("next_c")?.ndArray else {
                    throw GraniteError.missingOutput("Silero outputs")
                }
                result = (GraniteTileTensor(p), GraniteTileTensor(h), GraniteTileTensor(c))
            } catch { signposter.endInterval("Silero VAD", interval); throw error }
            signposter.endInterval("Silero VAD", interval)
            guard result.0.values.allSatisfy(\.isFinite), result.1.values.allSatisfy(\.isFinite), result.2.values.allSatisfy(\.isFinite) else { throw GraniteError.nonfiniteOutput }
            hidden = result.1; cell = result.2
            for frame in 0..<((valid + 511) / 512) {
                probabilities.append(SpeechProbability(startSample: consumed + Int64(frame * 512),
                    sampleCount: min(512, valid - frame * 512), probability: Float(result.0.values[frame])))
            }
            context = Array(pcm[(64 + valid - 64)..<(64 + valid)])
            pending.removeFirst(valid); consumed += Int64(valid)
        }
        return probabilities
    }
}

#endif
