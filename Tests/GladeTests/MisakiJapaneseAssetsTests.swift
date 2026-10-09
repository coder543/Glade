import Foundation
import Compression
import Testing
@testable import Glade

private func dictionaryFixture(in directory: URL) throws -> [String: Data] {
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    var files: [String: [String: Any]] = [:], expected: [String: Data] = [:]
    for name in ["sys.dic", "matrix.bin", "char.bin", "unk.dic", "dicrc", "mecabrc"] {
        let data = Data((0..<131_077).map { UInt8(($0 * 17 + name.count) % 251) })
        expected[name] = data
        let packed = name == "sys.dic" || name == "matrix.bin", stored = packed ? name + ".zlib" : name
        let encoded: Data
        if packed {
            var output = [UInt8](repeating: 0, count: data.count * 2)
            let count = data.withUnsafeBytes { input in output.withUnsafeMutableBufferPointer { destination in
                compression_encode_buffer(destination.baseAddress!, destination.count, input.bindMemory(to: UInt8.self).baseAddress!, input.count, nil, COMPRESSION_ZLIB)
            } }
            #expect(count > 0)
            encoded = Data(output.prefix(count))
        } else { encoded = data }
        try encoded.write(to: directory.appending(path: stored))
        files[name] = ["stored": stored, "codec": packed ? "deflate" : "raw", "bytes": data.count]
    }
    let metadata: [String: Any] = ["format": "misaki-unidic-v1", "identifier": String(repeating: "a", count: 64), "files": files]
    try JSONSerialization.data(withJSONObject: metadata).write(to: directory.appending(path: "dictionary.json"))
    return expected
}

@Test func japaneseDictionaryPreparationIsLosslessAndRepairsPurgedCacheFiles() throws {
    let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: root) }
    let source = root.appending(path: "source"), cache = root.appending(path: "cache")
    let expected = try dictionaryFixture(in: source)
    let prepared = try MisakiJapaneseAssets.prepare(in: source, cacheRoot: cache)
    for (name, data) in expected { #expect(try Data(contentsOf: prepared.appending(path: name)) == data) }
    try FileManager.default.removeItem(at: prepared.appending(path: "matrix.bin"))
    let repaired = try MisakiJapaneseAssets.prepare(in: source, cacheRoot: cache)
    #expect(repaired == prepared)
    #expect(try Data(contentsOf: repaired.appending(path: "matrix.bin")) == expected["matrix.bin"])
}

@Test func japaneseDictionaryRejectsTruncationWithoutPublishingPartialCache() throws {
    let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: root) }
    let source = root.appending(path: "source"), cache = root.appending(path: "cache")
    _ = try dictionaryFixture(in: source)
    let file = source.appending(path: "matrix.bin.zlib")
    let data = try Data(contentsOf: file)
    try data.prefix(data.count / 2).write(to: file)
    #expect(throws: TTSError.self) { try MisakiJapaneseAssets.prepare(in: source, cacheRoot: cache) }
    #expect(!FileManager.default.fileExists(atPath: cache.appending(path: String(repeating: "a", count: 64)).path))
}
