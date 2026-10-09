import Foundation

/// Kyutai's released Unigram tokenizer, including UTF-8 byte fallback.
struct PocketTokenizer: Sendable {
    private struct Node: Sendable { var children: [UInt8: Int] = [:]; var token: Int? }
    private let nodes: [Node]
    private let scores: [Double]
    private let pieces: [String]
    private let bytes: [Int]
    private let unknownScore: Double

    init(data: Data) throws {
        guard let spec = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let model = spec["model"] as? [String: Any], model["type"] as? String == "Unigram",
              model["byte_fallback"] as? Bool == true,
              let vocab = model["vocab"] as? [[Any]], vocab.count == 4000,
              let normalizer = spec["normalizer"] as? [String: Any], Self.isPrependNormalizer(normalizer),
              let pre = spec["pre_tokenizer"] as? [String: Any], pre["type"] as? String == "Metaspace",
              pre["replacement"] as? String == "▁", pre["prepend_scheme"] as? String == "always",
              pre["split"] as? Bool == true else { throw PocketError.invalidBundle("unsupported tokenizer") }
        var nodes = [Node()], scores = [Double](), pieces = [String](), byteIDs = [Int](repeating: -1, count: 256)
        for (id, row) in vocab.enumerated() {
            guard row.count == 2, let piece = row[0] as? String, let score = row[1] as? Double else {
                throw PocketError.invalidBundle("invalid Unigram vocabulary")
            }
            pieces.append(piece); scores.append(score)
            if piece.hasPrefix("<0x"), piece.count == 6, let byte = Int(piece.dropFirst(3).dropLast(), radix: 16) {
                byteIDs[byte] = id
            }
            var node = 0
            for byte in piece.utf8 {
                if nodes[node].children[byte] == nil { nodes[node].children[byte] = nodes.count; nodes.append(Node()) }
                node = nodes[node].children[byte]!
            }
            nodes[node].token = id
        }
        guard byteIDs.allSatisfy({ $0 >= 0 }) else { throw PocketError.invalidBundle("missing byte fallback") }
        self.nodes = nodes; self.scores = scores; self.pieces = pieces; bytes = byteIDs
        unknownScore = (scores.min() ?? -20) - 10
    }

    private static func isPrependNormalizer(_ normalizer: [String:Any]) -> Bool {
        if normalizer["type"] as? String == "Sequence" {
            guard let stages = normalizer["normalizers"] as? [[String:Any]], stages.count == 1 else { return false }
            return stages[0]["type"] as? String == "Prepend" && stages[0]["prepend"] as? String == "▁"
        }
        return normalizer["type"] as? String == "Prepend" && normalizer["prepend"] as? String == "▁"
    }
    func encode(_ text: String) -> [Int] {
        let normalized = ("▁" + text).replacingOccurrences(of: " ", with: "▁")
        var parts = [String](), current = ""
        for scalar in normalized.unicodeScalars {
            if scalar == "▁", !current.isEmpty { parts.append(current); current = "" }
            current.unicodeScalars.append(scalar)
        }
        if !current.isEmpty { parts.append(current) }
        return parts.flatMap(encodePart)
    }

    private func encodePart(_ part: String) -> [Int] {
        let input = Array(part.utf8), count = input.count
        var best = [Double](repeating: -.infinity, count: count + 1)
        var previous = [Int](repeating: 0, count: count + 1), chosen = [[Int]](repeating: [], count: count + 1)
        best[0] = 0
        for start in 0..<count where best[start].isFinite {
            var node = 0, end = start, single = false
            let first = input[start]
            let scalarBytes = first < 0x80 ? 1 : first < 0xE0 ? 2 : first < 0xF0 ? 3 : 4
            while end < count, let next = nodes[node].children[input[end]] {
                node = next; end += 1
                if let token = nodes[node].token {
                    if end - start == scalarBytes { single = true }
                    let score = best[start] + scores[token]
                    if score > best[end] { best[end] = score; previous[end] = start; chosen[end] = [token] }
                }
            }
            if !single {
                let end = min(count, start + scalarBytes), score = best[start] + unknownScore
                if score > best[end] {
                    best[end] = score; previous[end] = start; chosen[end] = input[start..<end].map { bytes[Int($0)] }
                }
            }
        }
        var result = [[Int]](), cursor = count
        while cursor > 0 { result.append(chosen[cursor]); cursor = previous[cursor] }
        return result.reversed().flatMap { $0 }
    }

    func decode(_ ids: [Int]) -> String {
        var output = [UInt8]()
        for id in ids {
            let piece = pieces[id]
            if piece.hasPrefix("<0x"), piece.count == 6, let byte = UInt8(piece.dropFirst(3).dropLast(), radix: 16) { output.append(byte) }
            else { output.append(contentsOf: piece.replacingOccurrences(of: "▁", with: " ").utf8) }
        }
        let text = String(decoding: output, as: UTF8.self)
        return text.hasPrefix(" ") ? String(text.dropFirst()) : text
    }
}

public enum PocketError: Error, LocalizedError {
    case invalidBundle(String), busy, generationLimit
    public var errorDescription: String? {
        switch self {
        case .invalidBundle(let detail): "Invalid Pocket TTS bundle: \(detail)"
        case .busy: "Pocket TTS is busy."
        case .generationLimit: "Pocket TTS reached its generation limit without completing the utterance."
        }
    }
}
