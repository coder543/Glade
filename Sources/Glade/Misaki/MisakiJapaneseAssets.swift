import Foundation
import Compression
import Darwin

/// Lossless dictionary storage. MeCab memory-maps the expanded files; only
/// Japanese requests materialize them in the app's disposable cache.
enum MisakiJapaneseAssets {
    private struct Metadata: Decodable {
        struct File: Decodable { let stored, codec: String; let bytes: Int }
        let format, identifier: String
        let files: [String: File]
    }
    static func prepare(in directory: URL, cacheRoot: URL = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0].appending(path: "Glade/Misaki/UniDic")) throws -> URL {
        let metadata = try JSONDecoder().decode(Metadata.self, from: Data(contentsOf: directory.appending(path: "dictionary.json")))
        let required = Set(["sys.dic", "matrix.bin", "char.bin", "unk.dic", "dicrc", "mecabrc"])
        guard metadata.format == "misaki-unidic-v1", metadata.identifier.count == 64,
              metadata.identifier.allSatisfy({ $0.isHexDigit && $0.isASCII }), Set(metadata.files.keys) == required,
              metadata.files.values.allSatisfy({ $0.bytes > 0 && $0.bytes < 1024 * 1024 * 1024 &&
                  !$0.stored.contains("/") && !$0.stored.contains("..") && ["raw", "deflate"].contains($0.codec) }) else {
            throw TTSError.invalidRequest("Invalid Japanese dictionary manifest")
        }
        let root = cacheRoot
        let destination = root.appending(path: metadata.identifier)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let descriptor = open(root.appending(path: metadata.identifier + ".lock").path, O_CREAT | O_RDWR, S_IRUSR | S_IWUSR)
        guard descriptor >= 0 else { throw TTSError.invalidRequest("Could not open Japanese dictionary cache") }
        defer { close(descriptor) }
        guard flock(descriptor, LOCK_EX) == 0 else { throw TTSError.invalidRequest("Could not lock Japanese dictionary cache") }
        defer { flock(descriptor, LOCK_UN) }
        func complete() -> Bool {
            metadata.files.allSatisfy { name, file in
                (try? FileManager.default.attributesOfItem(atPath: destination.appending(path: name).path)[.size] as? Int) == file.bytes
            }
        }
        if complete() { return destination }
        let staging = root.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: staging, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: staging) }
        for (name, file) in metadata.files {
            let source = directory.appending(path: file.stored), target = staging.appending(path: name)
            if file.codec == "raw" { try copy(source, into: target, maximumBytes: file.bytes) }
            else { try decompress(source, into: target, maximumBytes: file.bytes) }
            guard (try FileManager.default.attributesOfItem(atPath: target.path)[.size] as? Int) == file.bytes else {
                throw TTSError.invalidRequest("Incomplete Japanese dictionary: \(name)")
            }
        }
        if FileManager.default.fileExists(atPath: destination.path) { try FileManager.default.removeItem(at: destination) }
        try FileManager.default.moveItem(at: staging, to: destination)
        return destination
    }
    private static func copy(_ source: URL, into destination: URL, maximumBytes: Int) throws {
        let input = try FileHandle(forReadingFrom: source)
        defer { try? input.close() }
        guard FileManager.default.createFile(atPath: destination.path, contents: nil) else { throw TTSError.invalidRequest("Could not prepare Japanese dictionary") }
        let output = try FileHandle(forWritingTo: destination)
        defer { try? output.close() }
        var written = 0
        while let data = try input.read(upToCount: 64 * 1024), !data.isEmpty {
            guard data.count <= maximumBytes - written else { throw TTSError.invalidRequest("Japanese dictionary exceeds its declared size") }
            try output.write(contentsOf: data); written += data.count
        }
    }
    private static func decompress(_ source: URL, into destination: URL, maximumBytes: Int) throws {
        let input = try FileHandle(forReadingFrom: source)
        defer { try? input.close() }
        guard FileManager.default.createFile(atPath: destination.path, contents: nil) else {
            throw TTSError.invalidRequest("Could not prepare Japanese dictionary")
        }
        let output = try FileHandle(forWritingTo: destination)
        defer { try? output.close() }
        let empty = UnsafeMutablePointer<UInt8>.allocate(capacity: 1)
        defer { empty.deallocate() }
        var stream = compression_stream(dst_ptr: empty, dst_size: 0, src_ptr: UnsafePointer(empty), src_size: 0, state: nil)
        guard compression_stream_init(&stream, COMPRESSION_STREAM_DECODE, COMPRESSION_ZLIB) != COMPRESSION_STATUS_ERROR else {
            throw TTSError.invalidRequest("Could not decode Japanese dictionary")
        }
        defer { compression_stream_destroy(&stream) }
        var block = [UInt8](repeating: 0, count: 64 * 1024), written = 0, ended = false
        while !ended {
            let data = try input.read(upToCount: 64 * 1024) ?? Data()
            try data.withUnsafeBytes { bytes in
                stream.src_ptr = bytes.bindMemory(to: UInt8.self).baseAddress ?? UnsafePointer(empty)
                stream.src_size = bytes.count
                repeat {
                    let status = try block.withUnsafeMutableBufferPointer { buffer -> compression_status in
                        stream.dst_ptr = buffer.baseAddress!
                        stream.dst_size = buffer.count
                        let status = compression_stream_process(&stream, data.isEmpty ? Int32(COMPRESSION_STREAM_FINALIZE.rawValue) : 0)
                        guard status != COMPRESSION_STATUS_ERROR else { throw TTSError.invalidRequest("Corrupt Japanese dictionary") }
                        let count = buffer.count - stream.dst_size
                        guard count <= maximumBytes - written else { throw TTSError.invalidRequest("Japanese dictionary exceeds its declared size") }
                        if count > 0 { try output.write(contentsOf: Data(buffer.prefix(count))); written += count }
                        return status
                    }
                    if status == COMPRESSION_STATUS_END {
                        guard stream.src_size == 0 else { throw TTSError.invalidRequest("Unexpected Japanese dictionary data") }
                        ended = true
                    }
                    if data.isEmpty && !ended && stream.dst_size > 0 { throw TTSError.invalidRequest("Truncated Japanese dictionary") }
                } while !ended && (stream.src_size > 0 || stream.dst_size == 0)
            }
            if ended, !(try input.read(upToCount: 1) ?? Data()).isEmpty { throw TTSError.invalidRequest("Unexpected Japanese dictionary data") }
        }
    }
}
