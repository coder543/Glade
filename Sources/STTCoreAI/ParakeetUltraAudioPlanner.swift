import Foundation

/// Ultra's published speech-head and boundary policy, independent of backend.
public struct ParakeetUltraVADConfiguration: Decodable, Sendable {
    let blockSeconds, hiddenSize, contextKernel: Int
    let threshold, minimumSpeechSeconds, minimumGapSeconds, minimumPauseSeconds, minimumSegmentSeconds, maximumSegmentSeconds: Double
    enum CodingKeys: String, CodingKey {
        case blockSeconds = "block_seconds", hiddenSize = "hidden_size", contextKernel = "context_kernel"
        case threshold, minimumSpeechSeconds = "minimum_speech_seconds", minimumGapSeconds = "minimum_gap_seconds"
        case minimumPauseSeconds = "minimum_pause_seconds", minimumSegmentSeconds = "minimum_segment_seconds", maximumSegmentSeconds = "maximum_segment_seconds"
    }

    func validate() throws {
        guard blockSeconds == 120, hiddenSize == 128, contextKernel == 5,
              threshold == 0.5, minimumSpeechSeconds == 0.1, minimumGapSeconds == 0.1,
              minimumPauseSeconds == 0.2, minimumSegmentSeconds == 1, maximumSegmentSeconds == 30 else {
            throw GraniteError.invalidBundle("unsupported Ultra native speech-head policy")
        }
    }
}

/// Both Core AI and Core ML feed the same contiguous, pause-based planner.
/// No sample is omitted or repeated; source frontend normalization uses 120 s.
struct ParakeetUltraAudioPlanner: Sendable {
    private let maximum: Int
    private var incoming: [Float] = [], carry: [Float] = []
    private var regions: [(start: Int, end: Int)] = []
    private var consumed: Int64 = 0

    init(maximumSeconds: Double) throws {
        guard maximumSeconds.isFinite, (1...30).contains(maximumSeconds) else {
            throw GraniteError.invalidBundle("Ultra chunk length must be between one and 30 seconds")
        }
        maximum = Int(maximumSeconds*16000)
    }

    mutating func append(_ samples: [Float]) { incoming += samples }

    mutating func finishShortRecording() -> [GraniteAudioChunk]? {
        guard consumed == 0, carry.isEmpty, incoming.count <= maximum else { return nil }
        guard !incoming.isEmpty else { return [] }
        let chunk = GraniteAudioChunk(samples: incoming, startSample: 0)
        consumed += Int64(incoming.count); incoming.removeAll()
        return [chunk]
    }

    mutating func nextBlock(final: Bool) -> [Float]? {
        let blockSize = 120*16000
        guard incoming.count >= blockSize || (final && !incoming.isEmpty) else { return nil }
        let count = min(blockSize, incoming.count), block = Array(incoming.prefix(count))
        incoming.removeFirst(count)
        return block
    }

    mutating func accept(_ block: [Float], probabilities: [Float]) -> [GraniteAudioChunk] {
        let offset = carry.count
        regions += Self.speechRegions(probabilities, sampleCount: block.count).map { ($0.start+offset, $0.end+offset) }
        carry += block
        var chunks: [GraniteAudioChunk] = []
        while carry.count > maximum { chunks.append(take(nextCut())) }
        return chunks
    }

    mutating func finish() -> [GraniteAudioChunk] {
        carry.isEmpty ? [] : [take(carry.count)]
    }

    static func speechRegions(_ probabilities: [Float], sampleCount: Int) -> [(start: Int, end: Int)] {
        if sampleCount < 320 { return [(0, sampleCount)] }
        var raw: [(start: Int, end: Int)] = [], first: Int?
        for i in 0...probabilities.count {
            let speech = i < probabilities.count && probabilities[i] >= 0.5
            if speech && first == nil { first = i*1280 }
            if !speech, let start = first { raw.append((start, min(i*1280, sampleCount))); first = nil }
        }
        var joined: [(start: Int, end: Int)] = []
        for region in raw {
            if let previous = joined.last, region.start-previous.end < 1600 {
                joined[joined.count-1] = (previous.start, region.end)
            } else { joined.append(region) }
        }
        return joined.filter { $0.end-$0.start >= 1600 }
    }

    private mutating func take(_ count: Int) -> GraniteAudioChunk {
        let chunk = GraniteAudioChunk(samples: Array(carry.prefix(count)), startSample: consumed)
        carry.removeFirst(count); consumed += Int64(count)
        regions = regions.filter { $0.end > count }.map { (max(0, $0.start-count), $0.end-count) }
        return chunk
    }

    private func nextCut() -> Int {
        var pauses: [(start: Int, end: Int)] = [], previous = 0
        for region in regions {
            if region.start-previous >= 3200 { pauses.append((previous, region.start)) }
            previous = max(previous, region.end)
        }
        if carry.count-previous >= 3200 { pauses.append((previous, carry.count)) }
        let inside = pauses.filter { $0.start >= 16000 && $0.end <= maximum }
        let candidates = inside.isEmpty ? pauses.filter { (16000...maximum).contains(($0.start+$0.end)/2) } : inside
        guard let chosen = candidates.last else { return maximum }
        return (chosen.start+chosen.end)/2
    }
}
