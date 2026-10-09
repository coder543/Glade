import Foundation

/// Decoding needs only the ByteLevel vocabulary; no BPE merge/tokenization work.
struct GraniteTokenDecoder: Sendable {
    private let tokens: [Int: [UInt8]]
    private let special: Set<Int>

    init(data: Data) throws {
        struct Tokenizer: Decodable {
            struct Model: Decodable { let type: String; let vocab: [String: Int] }
            struct Decoder: Decodable { let type: String }
            struct Added: Decodable { let id: Int; let special: Bool }
            let model: Model
            let decoder: Decoder
            let added_tokens: [Added]
        }
        let tokenizer = try JSONDecoder().decode(Tokenizer.self, from: data)
        guard tokenizer.model.type == "BPE", tokenizer.decoder.type == "ByteLevel" else {
            throw GraniteError.invalidBundle("expected a ByteLevel BPE tokenizer")
        }
        var bytes = Array(33...126) + Array(161...172) + Array(174...255)
        var codepoints = bytes
        var extra = 0
        for byte in 0...255 where !bytes.contains(byte) {
            bytes.append(byte)
            codepoints.append(256 + extra)
            extra += 1
        }
        let inverse = Dictionary(uniqueKeysWithValues: zip(codepoints, bytes).map { (UInt32($0), UInt8($1)) })
        special = Set(tokenizer.added_tokens.filter(\.special).map(\.id))
        var vocabulary: [Int: [UInt8]] = [:]
        for (piece, id) in tokenizer.model.vocab where !special.contains(id) {
            // Added non-special tokens can contain literal Unicode. HF ByteLevel
            // passes unmapped scalars through as UTF-8.
            vocabulary[id] = piece.unicodeScalars.flatMap { scalar -> [UInt8] in
                if let byte = inverse[scalar.value] { return [byte] }
                return Array(String(scalar).utf8)
            }
        }
        tokens = vocabulary
    }

    func decode(_ ids: [Int]) throws -> String {
        var bytes: [UInt8] = []
        for id in ids where !special.contains(id) {
            guard let piece = tokens[id] else { throw GraniteError.invalidBundle("token \(id) is absent from the vocabulary") }
            bytes.append(contentsOf: piece)
        }
        return String(decoding: bytes, as: UTF8.self)
    }

    func wordTimings(_ timings: [STTTokenTiming]) throws -> [STTWordTiming]? {
        let pieces = try timings.map { token -> [UInt8] in
            if special.contains(token.tokenID) { return [] }
            guard let piece = tokens[token.tokenID] else { throw GraniteError.invalidBundle("missing timing token") }
            return piece
        }
        return try STTWordAlignment.words(pieces: pieces, timings: timings)
    }
}
