import Foundation

/// Align newly emitted words using bounded recent audio. Older aligned words
/// stay fixed; a small word overlap refines the tail. Offline
/// alignment remains a separate, higher-context pass over the saved recording.
public actor STTLiveWordAligner {
    private let aligner: any STTForcedAligning
    private let language: String
    private let windowSeconds: Double
    private var pcm: [Float] = []
    private var firstSample: Int64 = 0
    private var totalSamples: Int64 = 0
    private var cached: [STTWordTiming] = []

    public init(aligner: any STTForcedAligning, language: String = "en", windowSeconds: Double = 8) throws {
        guard windowSeconds.isFinite, (2...30).contains(windowSeconds) else {
            throw GraniteError.invalidBundle("invalid live alignment window")
        }
        self.aligner = aligner; self.language = language; self.windowSeconds = windowSeconds
    }

    public func append(pcm samples: [Float]) throws {
        guard samples.allSatisfy(\.isFinite) else { throw GraniteError.invalidBundle("non-finite live alignment audio") }
        totalSamples += Int64(samples.count)
        let capacity = Int((windowSeconds + 2) * 16000)
        pcm += samples.suffix(capacity)
        if pcm.count > capacity { pcm.removeFirst(pcm.count - capacity) }
        firstSample = totalSamples - Int64(pcm.count)
    }

    public func align(words native: [STTWordTiming]) async throws -> [STTWordTiming] {
        guard !native.isEmpty, !pcm.isEmpty else { return native }
        var common = 0
        while common < min(cached.count, native.count), cached[common].text == native[common].text { common += 1 }
        if common == native.count { return cached.prefix(common).map { $0 } }
        var result = native
        for index in 0..<common { result[index] = cached[index] }
        // Include up to two already aligned words for boundary context. Never
        // realign the whole recording or invent text for unrecognized audio.
        var first = max(0, common - 2)
        let availableStart = Double(firstSample) / 16000
        let duration = Double(totalSamples) / 16000
        while first < native.count - 1,
              native[first].startSeconds < max(availableStart, duration - windowSeconds + 1) { first += 1 }
        let anchor = first < common ? cached[first].startSeconds : native[first].startSeconds
        // Starting far before an anchor would include speech whose words are
        // absent from this graph, forcing them into the new words. Use the
        // prior acoustic boundary for a tight crop; only an unaligned first
        // word needs a wider allowance for the recognizer's emission delay.
        let overlap = first < common ? 0.05 : 0.5
        let start = max(firstSample, Int64(max(0, (anchor - overlap) * 16000)))
        let end = totalSamples
        guard end > start, Double(end - start) / 16000 <= min(windowSeconds, await aligner.maximumAudioSeconds),
              start >= firstSample else { cached = result; return result }
        let offset = Double(start) / 16000
        let aligned = try await aligner.wordTimings(pcm: Array(pcm[Int(start - firstSample)..<pcm.count]),
            transcript: native[first...].map(\.text).joined(separator: " "), language: language)
        var cursor = first
        for word in aligned {
            while cursor < native.count, native[cursor].text != word.text { cursor += 1 }
            guard cursor < native.count else { break }
            // Refine the small overlap now that the following words are known.
            if cursor >= first {
                result[cursor] = .init(text: word.text, startSeconds: offset + word.startSeconds,
                                      endSeconds: offset + word.endSeconds)
            }
            cursor += 1
        }
        cached = result
        return result
    }

    /// Release model weights when backgrounded while retaining bounded audio
    /// and word history for a resumed live session.
    public func suspend() async throws { try await aligner.unload() }
    public func unload() async throws {
        try await aligner.unload()
        pcm.removeAll(); cached.removeAll(); firstSample = 0; totalSamples = 0
    }
}
