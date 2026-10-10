import CoreML
import CryptoKit
import Foundation

/// Portable package compilation is distinct from Core ML's device preparation.
/// Cache identities cover every source file and the current OS. Hosts may clear
/// one bundle without deleting source weights or another model's cache.
public enum CoreMLModelCache {
    private static var root: URL {
        FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0].appending(
            path: "Glade/CoreML")
    }
    private static func destination(_ source: URL) throws -> URL {
        var hash = SHA256()
        hash.update(data: Data(ProcessInfo.processInfo.operatingSystemVersionString.utf8))
        guard
            let enumeration = FileManager.default.enumerator(
                at: source, includingPropertiesForKeys: [.isRegularFileKey],
                options: [.skipsHiddenFiles])
        else { throw CocoaError(.fileReadUnknown) }
        let files = enumeration.compactMap { $0 as? URL }.sorted { $0.path < $1.path }
        for file in files
        where try file.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true {
            try Task.checkCancellation()
            hash.update(data: Data(file.path.dropFirst(source.path.count).utf8))
            let input = try FileHandle(forReadingFrom: file)
            defer { try? input.close() }
            while let block = try input.read(upToCount: 1024 * 1024), !block.isEmpty {
                try Task.checkCancellation()
                hash.update(data: block)
            }
        }
        return root.appending(
            path: hash.finalize().map { String(format: "%02x", $0) }.joined() + ".mlmodelc")
    }
    static func compiled(_ source: URL) throws -> URL {
        if source.pathExtension == "mlmodelc" { return source }
        #if os(watchOS)
            // The Watch SDK excludes portable-package compilation. Loading a
            // published .mlmodelc still performs Core ML's device specialization.
            throw GraniteError.invalidBundle(
                "Core ML package compilation is unavailable on watchOS; provide a .mlmodelc model")
        #else
            guard source.pathExtension == "mlpackage" else {
                throw GraniteError.invalidBundle("Expected a portable Core ML package")
            }
            let destination = try destination(source)
            if FileManager.default.fileExists(atPath: destination.path) { return destination }
            let compiled = try MLModel.compileModel(at: source)
            try Task.checkCancellation()
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            do { try FileManager.default.moveItem(at: compiled, to: destination) } catch {
                guard FileManager.default.fileExists(atPath: destination.path) else { throw error }
                try? FileManager.default.removeItem(at: compiled)
            }
            return destination
        #endif
    }
    public static func clearEntries(in directory: URL) throws {
        let files = try FileManager.default.contentsOfDirectory(
            at: directory, includingPropertiesForKeys: nil)
        for file in files where file.pathExtension == "mlpackage" {
            let cached = try destination(file)
            if FileManager.default.fileExists(atPath: cached.path) {
                try FileManager.default.removeItem(at: cached)
            }
        }
    }
}
