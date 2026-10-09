import Foundation

/// Preserve every scalar and split only at character boundaries. Prefer a
/// sentence ending, then whitespace, within each native phoneme token budget.
enum TTSPhonemePlan {
    static func split(_ input: String, capacity: Int) throws -> [String] {
        guard capacity > 0 else { throw TTSError.invalidRequest("Invalid phoneme capacity") }
        var result: [String] = [], start = input.startIndex
        while start < input.endIndex {
            var end = start, count = 0, sentence: String.Index?, space: String.Index?
            while end < input.endIndex {
                let character = input[end], size = character.unicodeScalars.count
                if count + size > capacity { break }
                count += size; end = input.index(after: end)
                if ".!?;".contains(character) { sentence = end }
                if character.isWhitespace { space = end }
            }
            guard end > start else { throw TTSError.invalidRequest("A phoneme character exceeds the native token capacity") }
            let cut = end == input.endIndex ? end : sentence ?? space ?? end
            result.append(String(input[start..<cut])); start = cut
        }
        return result
    }
    static func units(_ requests: [TTSRequest], capacity: Int, model: String,
                      validate: (TTSRequest) throws -> Void) throws -> [TTSWorkUnit] {
        try requests.enumerated().flatMap { index, request in
            try validate(request)
            guard case .phonemes(let value) = request.input else {
                throw TTSError.unsupportedInput("\(model) requires phonemes from a compatible phonemizer.")
            }
            return try split(value, capacity: capacity).enumerated().map { part, text in
                var piece = request; piece.input = .phonemes(text); piece.seed = request.seed &+ UInt64(part)
                return TTSWorkUnit(order: [index, part], request: piece)
            }
        }
    }
}

#if canImport(CoreAI)
extension KokoroSynthesizer: TTSBatchSessionBackend {
    package var synthesisCapabilities: TTSSynthesisCapabilities {
        TTSSynthesisCapabilities(maximumBatchSize: bundle.vocoderBatchCapacity)
    }
    package func planRequests(_ requests: [TTSRequest]) throws -> [TTSWorkUnit] {
        try TTSPhonemePlan.units(requests, capacity: bundle.tokenCapacity-2, model: "Kokoro") { request in
            guard bundle.voices.contains(request.voice ?? "af_heart") else { throw TTSError.invalidRequest("Unknown Kokoro voice") }
        }
    }
    package func batchCount(for units: ArraySlice<TTSWorkUnit>) -> Int {
        guard let first = units.first else { return 0 }
        return units.prefix(bundle.vocoderBatchCapacity).prefix {
            ($0.request.voice ?? "af_heart") == (first.request.voice ?? "af_heart") && $0.request.speed == first.request.speed
        }.count
    }
    package func renderBatch(_ units: [TTSWorkUnit]) async throws -> [TTSOutputChunk] {
        let phonemes = try units.map { unit -> String in
            guard case .phonemes(let text) = unit.request.input else { throw TTSError.unsupportedInput("Kokoro requires phonemes") }
            return text
        }
        let results = try await synthesizeBatch(phonemes: phonemes, voice: units[0].request.voice ?? "af_heart",
            speed: units[0].request.speed, seeds: units.map { $0.request.seed })
        return zip(units, results).map { unit, result in
            TTSOutputChunk(order: unit.order, input: unit.request.input, audio: TTSAudio(pcm: result.pcm, sampleRate: result.sampleRate))
        }
    }
}

extension ParadeeSynthesizer: TTSBatchSessionBackend {
    package var synthesisCapabilities: TTSSynthesisCapabilities { TTSSynthesisCapabilities() }
    package func planRequests(_ requests: [TTSRequest]) throws -> [TTSWorkUnit] {
        try TTSPhonemePlan.units(requests, capacity: bundle.tokenCapacity-2, model: "Paradee") { request in
            guard request.voice == nil || request.voice == "af_heart" else { throw TTSError.invalidRequest("Paradee supports its built-in voice only") }
        }
    }
    package func batchCount(for units: ArraySlice<TTSWorkUnit>) -> Int { min(1, units.count) }
    package func renderBatch(_ units: [TTSWorkUnit]) async throws -> [TTSOutputChunk] {
        let unit = units[0]
        return [TTSOutputChunk(order: unit.order, input: unit.request.input, audio: try await synthesize(unit.request))]
    }
}

extension PocketSynthesizer: TTSBatchSessionBackend, TTSIncrementalUnitBackend {
    package var synthesisCapabilities: TTSSynthesisCapabilities { TTSSynthesisCapabilities(incrementalAudio: true) }
    package func planRequests(_ requests: [TTSRequest]) throws -> [TTSWorkUnit] {
        try requests.enumerated().flatMap { index, request in
            guard case .text(let text) = request.input else { throw TTSError.unsupportedInput("Pocket requires text") }
            guard request.speed == 1, request.voice == nil || request.voice == "alba" else {
                throw TTSError.invalidRequest("This Pocket bundle supports the Alba voice at native speed")
            }
            return try textChunks(text).enumerated().map { part, text in
                var piece = request; piece.input = .text(text); piece.seed = request.seed &+ UInt64(part)
                return TTSWorkUnit(order: [index, part], request: piece)
            }
        }
    }
    package func batchCount(for units: ArraySlice<TTSWorkUnit>) -> Int { min(1, units.count) }
    package func renderBatch(_ units: [TTSWorkUnit]) async throws -> [TTSOutputChunk] {
        let unit = units[0]
        return [TTSOutputChunk(order: unit.order, input: unit.request.input, audio: try await synthesize(unit.request))]
    }
    package func streamUnit(_ request: TTSRequest,
                            receive: @escaping @Sendable (TTSAudio) async throws -> Void) async throws {
        guard case .text(let text) = request.input else { throw TTSError.unsupportedInput("Pocket requires text") }
        _ = try await synthesize(text: text, seed: request.seed) { pcm in
            try await receive(TTSAudio(pcm: pcm, sampleRate: 24000))
        }
    }
}
#endif
