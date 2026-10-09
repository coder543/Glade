import Foundation

enum CohereText {
    static func decode(_ pieces: [String]) -> String {
        var bytes: [UInt8] = []
        for piece in pieces where !piece.hasPrefix("<|") && piece != "<pad>" && piece != "<unk>" {
            if piece.hasPrefix("<0x"), piece.count == 6,
               let byte = UInt8(piece.dropFirst(3).dropLast(), radix: 16) {
                bytes.append(byte)
            } else {
                bytes.append(contentsOf: piece.replacingOccurrences(of: "▁", with: " ").utf8)
            }
        }
        return String(decoding: bytes, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
