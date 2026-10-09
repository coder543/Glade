import Foundation

/// Lossless handoff between the two offline network stages. Tensor storage is
/// bounded to one chunk in RAM; the caller owns removal on success or failure.
struct GraniteEncodedChunkSpool: Sendable {
    struct Record: Sendable, Codable {
        let index: Int
        let startSample: Int64
        let sampleCount: Int
        let audioPositions: Int
        let draft: [Int]
        var byteCount: Int { audioPositions * 2048 * MemoryLayout<Float16>.size }
    }
    let directory: URL

    init(parent: URL = FileManager.default.temporaryDirectory) throws {
        directory = parent.appendingPathComponent("granite-encoded-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    }

    func append(_ chunk: GraniteEncodedChunk, startSample: Int64, index: Int) throws -> Record {
        let record = Record(index: index, startSample: startSample, sampleCount: chunk.sampleCount,
                            audioPositions: chunk.audio.count, draft: chunk.draft)
        try validate(record)
        guard chunk.audio.channels == 2048, chunk.audio.values.allSatisfy(\.isFinite) else {
            throw GraniteError.invalidBundle("invalid acoustic handoff tensor")
        }
        let data = chunk.audio.values.withUnsafeBytes { Data($0) }
        try data.write(to: path(index), options: .withoutOverwriting)
        return record
    }

    func read(_ record: Record) throws -> GraniteEncodedChunk {
        try validate(record)
        let url = path(record.index)
        let size = try url.resourceValues(forKeys: [.fileSizeKey]).fileSize
        guard size == record.byteCount else { throw GraniteError.invalidBundle("acoustic handoff size mismatch") }
        let data = try Data(contentsOf: url)
        guard data.count == record.byteCount else { throw GraniteError.invalidBundle("acoustic handoff changed while reading") }
        var values = [Float16](repeating: 0, count: record.byteCount / 2)
        _ = values.withUnsafeMutableBytes { data.copyBytes(to: $0) }
        guard values.allSatisfy(\.isFinite) else { throw GraniteError.nonfiniteOutput }
        return GraniteEncodedChunk(audio: GraniteTileTensor(values, 2048, record.audioPositions),
                                   draft: record.draft, sampleCount: record.sampleCount)
    }

    func remove() throws { try FileManager.default.removeItem(at: directory) }
    private func path(_ index: Int) -> URL { directory.appendingPathComponent("\(index).f16") }

    private func validate(_ record: Record) throws {
        guard record.index >= 0, record.startSample >= 0, (1...960_000).contains(record.sampleCount),
              (0...600).contains(record.audioPositions), record.draft.count <= 1024,
              record.draft.allSatisfy({ (0..<100352).contains($0) }) else {
            throw GraniteError.invalidBundle("invalid acoustic handoff metadata")
        }
    }
}
