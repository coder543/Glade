import Foundation
import STTAccelerate

/// Arrival-order speaker cache from the published model's streaming policy.
/// Stores input embeddings: the encoder recomputes their states each update.
struct NemotronDiarizationCache: Sendable {
    let capacity: Int
    let fifoCapacity: Int
    let updatePeriod: Int
    let silence: [Float]
    private(set) var embeddings: [Float] = []
    private(set) var probabilities: [Float] = []
    private(set) var fifo: [Float] = []
    private(set) var compressed = false
    var cacheFrames: Int { embeddings.count / 512 }
    var fifoFrames: Int { fifo.count / 512 }
    var cachedFrames: Int { cacheFrames + fifoFrames }
    var inputs: [Float] { embeddings + fifo }

    mutating func reset() {
        embeddings.removeAll(keepingCapacity: true)
        probabilities.removeAll(keepingCapacity: true)
        fifo.removeAll(keepingCapacity: true)
        compressed = false
    }

    /// Logits are time-major, eight 10 ms subframes per 80 ms embedding.
    mutating func update(input: [Float], logits: [Float], chunkFrames: Int) throws {
        let oldCache = cacheFrames, oldFIFO = fifoFrames, total = input.count / 512
        guard input.count.isMultiple(of: 512), chunkFrames > 0,
              total >= oldCache + oldFIFO + chunkFrames, logits.count == total*8*8,
              input.allSatisfy(\.isFinite), logits.allSatisfy(\.isFinite) else {
            throw GraniteError.invalidBundle("invalid diarization cache update")
        }
        var pooled = [Float](repeating: 0, count: total*8)
        for frame in 0..<total {
            for subframe in 0..<8 {
                for speaker in 0..<8 {
                    let logit = logits[(frame*8+subframe)*8+speaker]
                    pooled[frame*8+speaker] += (1 / (1+exp(-logit))) / 8
                }
            }
        }
        let first = (oldCache+oldFIFO)*512
        fifo.append(contentsOf: input[first..<first+chunkFrames*512])
        guard fifoFrames > fifoCapacity else { return }
        let popped = min(fifoFrames, max(updatePeriod, fifoFrames-fifoCapacity))
        var nextProbabilities = compressed ? probabilities : Array(pooled.prefix(oldCache*8))
        nextProbabilities.append(contentsOf: pooled[oldCache*8..<(oldCache+popped)*8])
        embeddings.append(contentsOf: fifo.prefix(popped*512))
        fifo.removeFirst(popped*512)
        probabilities = nextProbabilities
        if cacheFrames > capacity { compress() }
    }

    private mutating func compress() {
        let count = cacheFrames, speakers = 8
        let budget = capacity/speakers-1
        let minPositive = Int(floor(Double(budget)*0.5))
        var scores = [Float](repeating: -.infinity, count: count*speakers)
        for frame in 0..<count {
            var complements = [Float](repeating: 0, count: speakers)
            for speaker in 0..<speakers {
                complements[speaker] = log(max(0.25, 1-probabilities[frame*8+speaker]))
            }
            let sum = complements.reduce(0, +)
            for speaker in 0..<speakers where probabilities[frame*8+speaker] > 0.5 {
                scores[speaker*count+frame] = log(max(0.25, probabilities[frame*8+speaker]))
                    - complements[speaker] + sum - log(Float(0.5))
            }
        }
        for speaker in 0..<speakers {
            let offset = speaker*count
            if (0..<count).filter({ scores[offset+$0] > 0 }).count >= minPositive {
                for frame in 0..<count where scores[offset+frame] <= 0 {
                    scores[offset+frame] = -.infinity
                }
            }
            for frame in capacity..<count { scores[offset+frame] += 0.05 }
            for (rate, boost) in [(0.75, -2*log(Float(0.5))), (1.5, -log(Float(0.5)))] {
                let ranked = Self.topIndices(Array(scores[offset..<offset+count]), count: Int(floor(Double(budget)*rate)))
                for frame in ranked {
                    scores[offset+frame] += boost
                }
            }
        }
        // Reserve one learned silence frame for each speaker. Missing speech
        // candidates also select silence, matching the source's sentinel rule.
        let stride = count+1, sentinel = stride*speakers
        var candidates: [Float] = []
        candidates.reserveCapacity(stride*speakers)
        for speaker in 0..<speakers {
            for frame in 0..<count {
                candidates.append(scores[speaker*count+frame])
            }
            candidates.append(.infinity)
        }
        let indices = Self.topIndices(candidates, count: capacity).map {
            candidates[$0] == -.infinity ? sentinel : $0
        }.sorted()
        var nextEmbeddings: [Float] = [], nextProbabilities: [Float] = []
        nextEmbeddings.reserveCapacity(capacity*512); nextProbabilities.reserveCapacity(capacity*8)
        for index in indices {
            let frame = index == sentinel ? count : min(count, index % stride)
            if frame == count {
                nextEmbeddings.append(contentsOf: silence)
                nextProbabilities.append(contentsOf: repeatElement(0, count: 8))
            } else {
                nextEmbeddings.append(contentsOf: embeddings[frame*512..<(frame+1)*512])
                nextProbabilities.append(contentsOf: probabilities[frame*8..<(frame+1)*8])
            }
        }
        embeddings = nextEmbeddings; probabilities = nextProbabilities; compressed = true
    }

    private static func topIndices(_ values: [Float], count: Int) -> [Int] {
        var indices = [Int32](repeating: 0, count: count)
        stt_topk_indices(values, Int32(values.count), Int32(count), &indices)
        return indices.map(Int.init)
    }
}
