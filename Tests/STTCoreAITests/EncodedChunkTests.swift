import Foundation
import Testing
@testable import STTCoreAI

@Test func acousticSpoolPreservesBitsAndMetadata() throws {
    let spool = try GraniteEncodedChunkSpool()
    defer { try? spool.remove() }
    var values: [Float16] = (0..<(2048 * 3)).map { Float16(Float($0 % 17 - 8) / 8) }
    values[0] = Float16(bitPattern: 0x8000) // Negative zero must survive serialization.
    values[1] = Float16(bitPattern: 0x0001) // Smallest subnormal must also survive.
    let chunk = GraniteEncodedChunk(audio: GraniteTileTensor(values, 2048, 3), draft: [7, 12, 100257], sampleCount: 4800)
    let record = try spool.append(chunk, startSample: 800_000, index: 0)
    let restored = try spool.read(record)
    #expect(restored.audio.values.map(\.bitPattern) == values.map(\.bitPattern))
    #expect(restored.draft == chunk.draft)
    #expect(restored.sampleCount == 4800)
    #expect(record.startSample == 800_000)
    #expect(record.byteCount == 12_288)
    #expect(throws: (any Error).self) { try spool.append(chunk, startSample: 0, index: 0) }
}

@Test func acousticSpoolRejectsTruncationAndInvalidDimensions() throws {
    let spool = try GraniteEncodedChunkSpool()
    defer { try? spool.remove() }
    let chunk = GraniteEncodedChunk(audio: GraniteTileTensor(2048, 3), draft: [], sampleCount: 4800)
    let record = try spool.append(chunk, startSample: 0, index: 0)
    try Data([0, 0]).write(to: spool.directory.appendingPathComponent("0.f16"))
    #expect(throws: GraniteError.self) { try spool.read(record) }
    let huge = GraniteEncodedChunkSpool.Record(index: 0, startSample: 0, sampleCount: 4800,
                                               audioPositions: Int.max, draft: [])
    #expect(throws: GraniteError.self) { try spool.read(huge) }
    #expect(throws: GraniteError.self) { try spool.append(chunk, startSample: 0, index: -1) }
}
