import Accelerate
import Foundation

/// The publisher's pause search, stored with the weights rather than chosen by a client.
public struct PhononChunkingConfiguration: Decodable, Sendable {
    public let minimumSeconds, maximumSeconds, targetSeconds, blockSeconds: Double
    public let noiseFloorRMS, gateRatio, silencePeakThreshold: Float

    enum CodingKeys: String, CodingKey {
        case minimumSeconds = "minimum_seconds", maximumSeconds = "maximum_seconds"
        case targetSeconds = "target_seconds", blockSeconds = "block_seconds"
        case noiseFloorRMS = "noise_floor_rms", gateRatio = "gate_ratio"
        case silencePeakThreshold = "silence_peak_threshold"
    }

    func validate(capacity: Double) throws {
        guard [minimumSeconds,maximumSeconds,targetSeconds,blockSeconds].allSatisfy(\.isFinite),
              blockSeconds >= 0.001, blockSeconds <= minimumSeconds,
              minimumSeconds <= targetSeconds, targetSeconds <= maximumSeconds,
              maximumSeconds <= capacity, maximumSeconds <= 300,
              [noiseFloorRMS,gateRatio,silencePeakThreshold].allSatisfy(\.isFinite),
              noiseFloorRMS >= 0, (0...1).contains(gateRatio),
              silencePeakThreshold >= 0, silencePeakThreshold <= noiseFloorRMS else {
            throw GraniteError.invalidBundle("invalid Phonon pause policy")
        }
    }
}

/// Globally anchored RMS blocks, longest pause, then distance to the target.
/// Retains every sample once, including silence; buffering is bounded by one window
/// plus the caller's latest append. No learned VAD or overlap is introduced.
public actor PhononChunker: STTModelChunking {
    private let configuration: PhononChunkingConfiguration
    private let minimum, maximum, target, block: Int
    private var pending: [Float] = [], prefix: [Float] = []
    private var consumed: Int64 = 0
    private var finished = false

    public init(bundle: ParakeetModelBundle, maximumSeconds: Double? = nil) throws {
        guard bundle.repository == "FermionResearch/Phonon-2", let configuration = bundle.phononChunking else {
            throw GraniteError.invalidBundle("missing Phonon pause policy")
        }
        try configuration.validate(capacity: min(maximumSeconds ?? bundle.maximumAudioSeconds,bundle.maximumAudioSeconds))
        self.init(configuration: configuration)
    }

    init(configuration: PhononChunkingConfiguration) {
        self.configuration = configuration
        minimum = Int(configuration.minimumSeconds*16000)
        maximum = Int(configuration.maximumSeconds*16000)
        target = Int(configuration.targetSeconds*16000)
        block = Int(configuration.blockSeconds*16000)
    }

    public func append(_ samples: [Float], final: Bool = false) throws -> [GraniteAudioChunk] {
        guard !finished, samples.allSatisfy(\.isFinite) else {
            throw GraniteError.invalidBundle("invalid Phonon audio or completed chunker")
        }
        pending += samples
        var chunks: [GraniteAudioChunk] = []
        while pending.count > maximum { chunks.append(take(nextCut())) }
        if final {
            if !pending.isEmpty { chunks.append(take(pending.count)) }
            prefix.removeAll()
            finished = true
        }
        return chunks
    }

    private func nextCut() -> Int {
        // A midpoint can be half a block past the global grid. Retaining the
        // preceding partial block reproduces the source's whole-file RMS grid.
        var window = prefix
        window.append(contentsOf: pending.prefix(maximum))
        let first = (prefix.count+minimum+block-1)/block
        let last = (prefix.count+maximum)/block
        var rms = [Float](repeating: 0,count:last)
        window.withUnsafeBufferPointer { samples in
            for index in rms.indices {
                var mean: Float = 0
                vDSP_measqv(samples.baseAddress!+index*block,1,&mean,vDSP_Length(block))
                rms[index] = mean.squareRoot()
            }
        }
        let gate = max(configuration.noiseFloorRMS,configuration.gateRatio*(rms.max() ?? 0))
        var cut = target, bestLength = 0, bestDistance = Int.max, i = first
        while i < last {
            if rms[i] > gate { i += 1; continue }
            var end = i+1
            while end < last && rms[end] <= gate { end += 1 }
            let mid = (i+end)*block/2-prefix.count
            let length = end-i, distance = abs(mid-target)
            if length > bestLength || (length == bestLength &&
                (distance < bestDistance || (distance == bestDistance && mid > cut))) {
                cut = mid; bestLength = length; bestDistance = distance
            }
            i = end
        }
        return max(minimum,min(maximum,cut))
    }

    private func take(_ count: Int) -> GraniteAudioChunk {
        let samples = Array(pending.prefix(count))
        let result = GraniteAudioChunk(samples:samples,startSample:consumed)
        consumed += Int64(count)
        let carry = Int(consumed % Int64(block))
        prefix = carry <= samples.count ? Array(samples.suffix(carry)) : Array((prefix+samples).suffix(carry))
        pending.removeFirst(count)
        return result
    }
}
