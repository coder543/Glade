import CryptoKit
import Foundation
#if canImport(CoreAI)
import CoreAI
#endif

/// Lossless expansion of the publisher's ternary-sign and magnitude-bit storage.
/// Only the current tensor has a temporary dense copy while NDArrays are built.
enum PhononEncoderWeights {
    static func unpack(_ data: Data, rows: Int, columns: Int) throws -> [Float16] {
        guard (1...4096).contains(rows), (1...4096).contains(columns), rows*columns <= 4_194_304 else {
            throw GraniteError.invalidBundle("invalid Phonon encoder dimensions")
        }
        let rowBytes = (columns+4)/5, count = rows*columns, codeBytes = rows*rowBytes
        let maskBytes = data.count-codeBytes-rows*4
        guard maskBytes >= 0, maskBytes <= (count+7)/8 else {
            throw GraniteError.invalidBundle("invalid Phonon encoder record size")
        }
        var result = [Float16](repeating: 0, count: count)
        try data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            let base = raw.baseAddress!
            let scaleOffset = codeBytes+maskBytes
            var bit = 0
            for row in 0..<rows {
                let lo = Float16(bitPattern: UInt16(littleEndian: base.loadUnaligned(fromByteOffset: scaleOffset+row*2, as: UInt16.self)))
                let hi = Float16(bitPattern: UInt16(littleEndian: base.loadUnaligned(fromByteOffset: scaleOffset+(rows+row)*2, as: UInt16.self)))
                guard lo.isFinite, hi.isFinite else { throw GraniteError.nonfiniteOutput }
                for start in stride(from: 0, to: columns, by: 5) {
                    var codes = Int(raw[row*rowBytes+start/5])
                    guard codes < 243 else { throw GraniteError.invalidBundle("invalid Phonon ternary code") }
                    for i in 0..<min(5, columns-start) {
                        let code = codes % 3; codes /= 3
                        if code == 1 { continue }
                        guard bit < maskBytes*8 else { throw GraniteError.invalidBundle("truncated Phonon magnitude bits") }
                        let magnitude = ((raw[codeBytes+bit/8] >> (bit%8)) & 1) == 0 ? lo : hi
                        result[row*columns+start+i] = code == 0 ? -magnitude : magnitude
                        bit += 1
                    }
                }
            }
            guard (bit+7)/8 == maskBytes else { throw GraniteError.invalidBundle("excess Phonon magnitude bits") }
        }
        return result
    }

    #if canImport(CoreAI)
    private struct Record: Decodable { let offset, bytes: Int; let shape: [Int] }
    private struct Input: Decodable {
        let input, tensor, layout, sha256: String
        let first_row: Int
        let shape: [Int]
    }
    private struct Metadata: Decodable {
        let format: String
        let tensors: [String: Record]
        let stages: [String: [Input]]
    }

    static func load(directory: URL, stages: [String]) throws -> [String: [String: NDArray]] {
        let metadata = try JSONDecoder().decode(Metadata.self,
            from: Data(contentsOf: directory.appendingPathComponent("encoder-packed.json")))
        guard metadata.format == "phonon-five-value-encoder-v1", metadata.tensors.count == 264,
              Set(metadata.stages.keys) == Set(stages) else {
            throw GraniteError.invalidBundle("unsupported external Phonon encoder weights")
        }
        let packed = try Data(contentsOf: directory.appendingPathComponent("encoder.fv"), options: .mappedIfSafe)
        var result: [String: [String: NDArray]] = [:]
        var cachedName: String?, cachedValues: [Float16] = []
        for stage in stages {
            let specs = metadata.stages[stage]!
            guard !specs.isEmpty, specs.count <= 432,
                  Set(specs.map(\.input)).count == specs.count else {
                throw GraniteError.invalidBundle("invalid external Phonon stage")
            }
            var inputs: [String: NDArray] = [:]
            for (index, spec) in specs.enumerated() {
                guard spec.input == "weight_\(index)", spec.shape.count == 4,
                      spec.shape[0] == 1, spec.shape[1] == 1,
                      (1...4096).contains(spec.shape[2]), (1...4096).contains(spec.shape[3]),
                      let record = metadata.tensors[spec.tensor], record.shape.count == 2,
                      (1...4096).contains(record.shape[0]), (1...4096).contains(record.shape[1]),
                      record.bytes > 0, record.bytes <= packed.count, record.offset >= 0,
                      record.offset <= packed.count-record.bytes,
                      spec.sha256.utf8.count == 64 else {
                    throw GraniteError.invalidBundle("invalid external Phonon input \(spec.input)")
                }
                if cachedName != spec.tensor {
                    cachedValues = try unpack(packed.subdata(in: record.offset..<record.offset+record.bytes),
                        rows: record.shape[0], columns: record.shape[1])
                    cachedName = spec.tensor
                }
                let values: [Float16]
                if spec.layout == "row-major" {
                    guard spec.first_row == 0, Array(spec.shape.suffix(2)) == record.shape else {
                        throw GraniteError.invalidBundle("inconsistent external Phonon matrix")
                    }
                    values = cachedValues
                } else if spec.layout == "sinusoidal-relative" {
                    guard record.shape == [1024,1024], spec.shape == [1,1,1024,128],
                          (0...896).contains(spec.first_row), spec.first_row % 128 == 0 else {
                        throw GraniteError.invalidBundle("inconsistent external Phonon relative projection")
                    }
                    var transposed = [Float16](repeating: 0, count: 1024*128)
                    for column in 0..<1024 {
                        let sourceColumn = column < 512 ? column*2 : (column-512)*2+1
                        for row in 0..<128 {
                            transposed[column*128+row] = cachedValues[(spec.first_row+row)*1024+sourceColumn]
                        }
                    }
                    values = transposed
                } else { throw GraniteError.invalidBundle("unsupported external Phonon matrix layout") }
                let digest = values.withUnsafeBytes { SHA256.hash(data: $0).map { String(format: "%02x", $0) }.joined() }
                guard digest == spec.sha256 else {
                    throw GraniteError.invalidBundle("reconstructed Phonon weight mismatch: \(spec.input)")
                }
                var array = NDArray(shape: spec.shape, scalarType: .float16)
                var view = array.mutableView(as: Float16.self)
                values.withUnsafeBufferPointer { view.copyElements(fromContentsOf: $0) }
                inputs[spec.input] = array
            }
            result[stage] = inputs
        }
        return result
    }
    #endif
}
