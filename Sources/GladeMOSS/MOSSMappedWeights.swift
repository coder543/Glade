import Darwin
import Foundation
import MLX

/// The MLX pointer initializer can silently copy if Metal cannot wrap a mapping.
/// Its finalizer then runs during construction, rather than at array destruction.
private final class MOSSMappingLifetime: @unchecked Sendable {
    private let lock = NSLock()
    private let pointer: UnsafeMutableRawPointer
    private let length: Int
    private var released = false
    init(pointer: UnsafeMutableRawPointer, length: Int) { self.pointer = pointer; self.length = length }
    var isReleased: Bool { lock.withLock { released } }
    func release() {
        lock.withLock {
            guard !released else { return }
            released = true
            _ = munmap(pointer,length)
        }
    }
    deinit { release() }
}

/// Read-only model data in the exact runtime layout. Metal buffers borrow file
/// mappings through MLX's public pointer-backed initializer. File-backed memory
/// is accounted differently from MLX-owned buffers; logical size is not residency.
struct MOSSMappedWeights {
    struct Tensor: Codable {
        let offset, bytes: Int
        let shape: [Int]
        let dtype: String
    }
    struct Manifest: Codable {
        let schemaVersion: Int
        let modelFamily: String
        let alignment: Int
        let file: String
        let residualScale: Int
        let linears: [String: Int]
        let tensors: [String: Tensor]
    }
    static let manifestName = "mapped-weights.json"
    let manifest: Manifest
    private let directory: URL
    init(directory: URL, modelFamily: String = "moss_tts_v1_5") throws {
        manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: directory.appending(path: Self.manifestName)))
        guard manifest.schemaVersion == 1, manifest.modelFamily == modelFamily,
              manifest.alignment == 16384, manifest.file == "weights.bin", manifest.residualScale == 8,
              manifest.alignment.isMultiple(of: Int(sysconf(_SC_PAGESIZE))),
              manifest.linears.values.allSatisfy({ [4,8].contains($0) }) else {
            throw MOSSError.invalidBundle("unsupported mapped MOSS layout")
        }
        self.directory = directory
    }
    func array(_ name: String, shape: [Int], dtype: DType) throws -> MLXArray {
        guard let tensor = manifest.tensors[name], tensor.shape == shape,
              tensor.dtype == (dtype == .uint32 ? "uint32" : "float16"),
              tensor.offset >= 0, tensor.offset.isMultiple(of: manifest.alignment),
              shape.allSatisfy({ $0 > 0 && $0 < 1_000_000 }) else {
            throw MOSSError.invalidBundle("invalid mapped tensor \(name)")
        }
        var count = 1
        for dimension in shape {
            let product = count.multipliedReportingOverflow(by: dimension)
            guard !product.overflow else { throw MOSSError.invalidBundle("mapped tensor size overflow") }
            count = product.partialValue
        }
        let bytes = count.multipliedReportingOverflow(by: dtype.size)
        guard !bytes.overflow, bytes.partialValue == tensor.bytes,
              tensor.bytes <= Int.max-manifest.alignment else { throw MOSSError.invalidBundle("mapped tensor byte count") }
        let length = (tensor.bytes+manifest.alignment-1)/manifest.alignment*manifest.alignment
        let fd = open(directory.appending(path: manifest.file).path, O_RDONLY)
        guard fd >= 0 else { throw CocoaError(.fileReadNoSuchFile) }
        defer { close(fd) }
        var status = stat()
        guard fstat(fd, &status) == 0, let fileLength = Int(exactly: status.st_size),
              length <= fileLength, tensor.offset <= fileLength-length else {
            throw MOSSError.invalidBundle("mapped tensor exceeds weights file")
        }
        guard let pointer = mmap(nil, length, PROT_READ, MAP_SHARED, fd, off_t(tensor.offset)), pointer != MAP_FAILED else {
            throw MOSSError.invalidBundle("could not map tensor \(name)")
        }
        // Metal requires both the base address and allocation length to be page
        // aligned. The public tensor is a contiguous view of the valid prefix.
        let lifetime = MOSSMappingLifetime(pointer: pointer, length: length)
        let allocation = MLXArray(rawPointer: pointer, [length/dtype.size], dtype: dtype) {
            lifetime.release()
        }
        guard !lifetime.isReleased else {
            throw MOSSError.invalidBundle("The GPU runtime copied mapped tensor \(name) instead of wrapping its file-backed memory")
        }
        return allocation[0..<count].reshaped(shape)
    }

    static func write(directory: URL, arrays: [(String, MLXArray)], linears: [String: Int]) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let file = directory.appending(path: "weights.bin")
        guard !FileManager.default.fileExists(atPath: file.path) else { throw MOSSError.invalidBundle("mapped output already exists") }
        guard FileManager.default.createFile(atPath: file.path, contents: nil) else { throw CocoaError(.fileWriteUnknown) }
        let output = try FileHandle(forWritingTo: file); defer { try? output.close() }
        var records: [String: Tensor] = [:], offset = 0
        for (name, array) in arrays {
            try Task.checkCancellation()
            guard array.dtype == .uint32 || array.dtype == .float16 else { throw MOSSError.invalidBundle("unexpected mapped dtype") }
            eval(array)
            let data = array.asData(access: .noCopyIfContiguous).data
            try output.write(contentsOf: data)
            let length = (data.count+16383)/16384*16384
            try output.write(contentsOf: Data(repeating: 0, count: length-data.count))
            records[name] = Tensor(offset: offset, bytes: data.count, shape: array.shape,
                                   dtype: array.dtype == .uint32 ? "uint32" : "float16")
            offset += length
        }
        let manifest = Manifest(schemaVersion: 1, modelFamily: "moss_tts_v1_5", alignment: 16384,
            file: "weights.bin", residualScale: 8, linears: linears, tensors: records)
        let encoder = JSONEncoder(); encoder.outputFormatting = [.sortedKeys, .prettyPrinted]
        try encoder.encode(manifest).write(to: directory.appending(path: manifestName), options: .atomic)
    }
}
