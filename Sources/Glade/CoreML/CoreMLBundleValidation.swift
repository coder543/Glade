import Foundation

/// Source revisions identify bundle provenance; they are not application pins.
enum CoreMLBundleValidation {
    static func requireRevision(_ revision: String) throws {
        guard revision.utf8.count == 40, revision.utf8.allSatisfy({
            (48...57).contains($0) || (65...70).contains($0) || (97...102).contains($0)
        }) else { throw GraniteError.invalidBundle("invalid Core ML source revision") }
    }

    static func requireGraphs(_ graphs: [String], names: [String]) throws {
        // Some published Watch bundles retain authoring names in metadata.
        // Their runtimes load fixed .mlmodelc paths and never compile packages.
        guard
            graphs == names.map({ $0 + ".mlmodelc" })
                || graphs == names.map({ $0 + ".mlpackage" })
        else {
            throw GraniteError.invalidBundle("unexpected Core ML graph list")
        }
    }
}
