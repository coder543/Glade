import Foundation

/// Source revisions identify bundle provenance; they are not application pins.
enum CoreMLBundleValidation {
    static func requireRevision(_ revision: String) throws {
        guard revision.utf8.count == 40, revision.utf8.allSatisfy({
            (48...57).contains($0) || (65...70).contains($0) || (97...102).contains($0)
        }) else { throw GraniteError.invalidBundle("invalid Core ML source revision") }
    }

    static func requireGraphs(_ graphs: [String], names: [String]) throws {
        // Compilation preserves graph identity while replacing package suffixes.
        guard graphs == names.map({ $0+".mlpackage" }) || graphs == names.map({ $0+".mlmodelc" }) else {
            throw GraniteError.invalidBundle("unexpected Core ML graph list")
        }
    }
}
