import Foundation

/// Publisher-owned file groups for independently installable model languages.
/// Paths name exact repository files; shared resources occur only once in a transfer.
public struct ModelLanguageDownloads: Codable, Sendable {
    public static let filename = "languages.json"
    public struct Language: Codable, Sendable, Identifiable {
        public let id, name: String
        public let files: [String]
        public init(id: String, name: String, files: [String]) {
            self.id = id; self.name = name; self.files = files
        }
    }
    public let schemaVersion: Int
    public let defaultLanguage: String
    public let sharedFiles: [String]
    public let languages: [Language]
    public let fileSizes: [String: Int64]

    public init(defaultLanguage: String, sharedFiles: [String], languages: [Language], fileSizes: [String: Int64]) throws {
        schemaVersion = 1; self.defaultLanguage = defaultLanguage; self.sharedFiles = sharedFiles
        self.languages = languages; self.fileSizes = fileSizes
        try validate()
    }
    public static func read(at directory: URL) throws -> Self {
        let value = try JSONDecoder().decode(Self.self, from: Data(contentsOf: directory.appending(path: filename)))
        try value.validate(); return value
    }
    public func validate() throws {
        guard schemaVersion == 1, !languages.isEmpty, languages.contains(where: { $0.id == defaultLanguage }),
              Set(languages.map(\.id)).count == languages.count,
              languages.allSatisfy({ !$0.id.isEmpty && !$0.name.isEmpty && !$0.files.isEmpty
                  && Set($0.files).count == $0.files.count }),
              Set(sharedFiles).count == sharedFiles.count,
              sharedFiles.allSatisfy(Self.safePath), languages.flatMap(\.files).allSatisfy(Self.safePath),
              !allFiles.contains(Self.filename), Set(fileSizes.keys) == allFiles,
              fileSizes.values.allSatisfy({ $0 >= 0 }) else {
            throw TTSError.invalidRequest("Invalid model language file groups")
        }
    }
    public var allFiles: Set<String> { Set(sharedFiles + languages.flatMap(\.files)) }
    public func files(for selected: Set<String>) throws -> Set<String> {
        guard !selected.isEmpty, selected.isSubset(of: Set(languages.map(\.id))) else {
            throw TTSError.invalidRequest("Choose at least one supported model language")
        }
        return Set(sharedFiles + languages.filter { selected.contains($0.id) }.flatMap(\.files))
    }
    public func bytes(for selected: Set<String>) throws -> Int64 {
        try files(for: selected).reduce(0) { $0 + fileSizes[$1]! }
    }
    public func installed(at directory: URL) -> Set<String> {
        func exists(_ file: String) -> Bool {
            var isDirectory: ObjCBool = false
            return FileManager.default.fileExists(atPath: directory.appending(path: file).path, isDirectory: &isDirectory)
                && !isDirectory.boolValue
        }
        guard sharedFiles.allSatisfy(exists) else { return [] }
        return Set(languages.filter { $0.files.allSatisfy(exists) }.map(\.id))
    }
    private static func safePath(_ path: String) -> Bool {
        !path.isEmpty && !path.contains("\\") && !path.contains(":") && !path.contains("%")
            && path.split(separator: "/", omittingEmptySubsequences: false).allSatisfy {
                !$0.isEmpty && !$0.hasPrefix(".")
            }
    }
}
