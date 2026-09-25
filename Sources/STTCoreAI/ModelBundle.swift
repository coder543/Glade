import Foundation

public struct GraniteModelBundle: Sendable {
    public struct Tiles: Sendable {
        public let encoder: Int
        public let encoderBuckets: [Int]
        public let halo: Int
        public let projector: Int
        public let query: Int
        public let key: Int
        public let splitEditorAssets: Bool
        public let fusedEditor: Bool
        public let fusedEditorOnly: Bool
    }
    public static let revision = "a1e3416e25ce29ab3852778e54fa8b3bd59c4bf2"
    public static let editorContextLimit = 4096
    public static let componentNames = ["encoder", "ctc_head", "projector"]
        + stride(from: 0, to: 40, by: 8).map { "editor_\($0)" } + ["editor_head"]
    public static var requiredFiles: [String] {
        ["metadata.json", "embeddings.f16", "tokenizer.json"] + componentNames.flatMap { name in
            ["main.mlirb", "main.hash", "metadata.json"].map { "\(name).aimodel/\($0)" }
        }
    }
    public let directory: URL
    public let encoderFrames: Int
    public let editorPositions: Int
    public let encoderFrameBuckets: [Int]
    public let editorPositionBuckets: [Int]
    let specializedEncoder: Bool
    let specializedEncoderTiles: Bool
    let specializedEditor: Bool
    public let weightPrecision: String
    public let activationPrecision: String
    public let tiles: Tiles?
    public var modelFiles: [String] {
        ["metadata.json", "embeddings.f16", "tokenizer.json"] + modelNames.flatMap { name in
            ["main.mlirb", "main.hash", "metadata.json"].map { "\(name).aimodel/\($0)" }
        }
    }
    public var maximumAudioSeconds: Double {
        if let tiles { return tiles.halo == 0 ? Double(tiles.encoder) / 50 : 120 }
        return min(Double(encoderFrames) / 50, Double(editorPositions - minimumEditLength) / 10)
    }
    /// Nominal chunk cap. Tiled bundles also check the actual draft capacity;
    /// the recording runner subdivides chunks that exceed it. Fixed bundles
    /// use a conservative cap that fits even a different token at every step.
    public var maximumChunkSeconds: Double {
        if tiles != nil { return min(60, maximumAudioSeconds) }
        var frames = min(encoderFrames, 3000)
        while frames > 0 && frames / 5 + max(2 * ((frames + 3) / 4) + 1, minimumEditLength) > editorPositions {
            frames -= 1
        }
        return Double(frames) / 50
    }
    public var preparationFunctions: [String: String] {
        Dictionary(uniqueKeysWithValues: modelNames.map { ($0, entrypoint(for: $0, capacity: initialCapacity(for: $0))) })
    }
    let headPositions: Int
    let vocabularyPartition: Int
    let blank: Int
    let minimumEditLength: Int
    let hiddenSize: Int
    let vocabularySize: Int
    let embeddingMultiplier: Float
    let ropeTheta: Float
    let headDimension: Int
    public let modelNames: [String]

    public init(directory: URL) throws {
        struct Metadata: Decodable {
            struct Config: Decodable {
                struct Text: Decodable {
                    struct Rope: Decodable { let ropeTheta: Float }
                    let hiddenSize: Int
                    let vocabSize: Int
                    let embeddingMultiplier: Float
                    let numAttentionHeads: Int
                    let numHiddenLayers: Int
                    let maxPositionEmbeddings: Int
                    let ropeParameters: Rope
                }
                let blankTokenId: Int
                let minEditSequenceLength: Int
                let textConfig: Text
            }
            let formatVersion: Int
            let revision: String
            let sampleRate: Int
            let encoderFrames: Int
            let editorPositions: Int
            let encoderFrameBuckets: [Int]?
            let editorPositionBuckets: [Int]?
            let headPositions: Int
            let vocabularyPartition: Int
            let editorLayersPerStage: Int
            let weightPrecision: String
            let activationPrecision: String
            let config: Config
            let layout: String?
            let encoderTile: Int?
            let encoderTileBuckets: [Int]?
            let encoderHalo: Int?
            let queryTile: Int?
            let keyTile: Int?
            let splitEditorAssets: Bool?
            let fusedEditor: Bool?
            let fusedEditorOnly: Bool?
        }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let metadata = try decoder.decode(Metadata.self, from: Data(contentsOf: directory.appendingPathComponent("metadata.json")))
        let text = metadata.config.textConfig
        let frameBuckets = metadata.encoderFrameBuckets ?? [metadata.encoderFrames]
        let positionBuckets = metadata.editorPositionBuckets ?? [metadata.editorPositions]
        let tiled = metadata.layout == "tiled-v1"
        guard Self.validBuckets(frameBuckets, multiple: 200, maximum: 60_000),
              Self.validBuckets(positionBuckets, multiple: 32, maximum: Self.editorContextLimit),
              frameBuckets.contains(metadata.encoderFrames), positionBuckets.contains(metadata.editorPositions),
              metadata.formatVersion == 1, metadata.revision == Self.revision,
              metadata.sampleRate == 16000, metadata.encoderFrames > 0,
              metadata.encoderFrames % 200 == 0, metadata.editorPositions > 0,
              metadata.headPositions == 32, metadata.vocabularyPartition == 2048,
              metadata.editorLayersPerStage == (tiled ? 1 : 8), text.numHiddenLayers == 40,
              metadata.layout == nil || tiled,
              metadata.encoderTileBuckets == nil || tiled,
              metadata.fusedEditorOnly != true || tiled,
              text.maxPositionEmbeddings == Self.editorContextLimit,
              text.hiddenSize == 2048, text.vocabSize == 100352, text.numAttentionHeads == 16,
              ["fp16", "int8"].contains(metadata.activationPrecision), ["fp16", "int8"].contains(metadata.weightPrecision),
              metadata.activationPrecision != "int8" || metadata.weightPrecision == "int8",
              text.embeddingMultiplier == 12, text.ropeParameters.ropeTheta == 10000,
              metadata.config.blankTokenId == 100257, metadata.config.minEditSequenceLength == 8 else {
            throw GraniteError.invalidBundle("unsupported model configuration")
        }
        self.directory = directory
        if tiled {
            guard let encoder = metadata.encoderTile, let halo = metadata.encoderHalo,
                  let query = metadata.queryTile, let key = metadata.keyTile,
                  ((halo == 200 && encoder > 2 * halo && encoder <= 2400)
                    || (halo == 0 && encoder > 0 && encoder <= 3200)), encoder % 200 == 0,
                  metadata.encoderFrames % 15 == 0,
                  query > 0, query <= 1024, query % 32 == 0,
                  key > 0, key <= 1024, key % 32 == 0,
                  metadata.fusedEditor != true || query == key,
                  metadata.fusedEditorOnly != true || (metadata.fusedEditor == true && metadata.splitEditorAssets != true && metadata.editorPositions <= query),
                  metadata.encoderFrameBuckets == nil,
                  metadata.encoderTileBuckets == nil || (halo == 0
                    && Self.validBuckets(metadata.encoderTileBuckets!, multiple: 200, maximum: 3200)
                    && metadata.encoderTileBuckets!.last == encoder),
                  metadata.editorPositionBuckets == nil || (metadata.fusedEditorOnly == true && positionBuckets.last == query) else {
                throw GraniteError.invalidBundle("unsupported tile configuration")
            }
            tiles = Tiles(encoder: encoder, encoderBuckets: metadata.encoderTileBuckets ?? [encoder], halo: halo, projector: metadata.encoderFrames,
                          query: query, key: key, splitEditorAssets: metadata.splitEditorAssets ?? false,
                          fusedEditor: metadata.fusedEditor ?? false, fusedEditorOnly: metadata.fusedEditorOnly ?? false)
            let editorNames = (0..<40).flatMap { i in
                metadata.splitEditorAssets == true
                    ? ["editor_\(i)_project", "editor_\(i)_finish"] + (metadata.fusedEditor == true ? ["editor_\(i)"] : [])
                    : ["editor_\(i)"]
            }
            modelNames = (0..<16).map { "encoder_\($0)" } + ["ctc_head", "projector"]
                + (metadata.fusedEditorOnly == true ? [] : ["attention"]) + editorNames + ["editor_head"]
        } else {
            tiles = nil
            modelNames = Self.componentNames
        }
        encoderFrameBuckets = frameBuckets
        editorPositionBuckets = positionBuckets
        encoderFrames = frameBuckets.last!
        editorPositions = tiled && metadata.fusedEditorOnly != true ? Self.editorContextLimit : positionBuckets.last!
        specializedEncoder = metadata.encoderFrameBuckets != nil
        specializedEncoderTiles = metadata.encoderTileBuckets != nil
        specializedEditor = metadata.editorPositionBuckets != nil
        headPositions = metadata.headPositions
        vocabularyPartition = metadata.vocabularyPartition
        weightPrecision = metadata.weightPrecision
        activationPrecision = metadata.activationPrecision
        blank = metadata.config.blankTokenId
        minimumEditLength = metadata.config.minEditSequenceLength
        hiddenSize = text.hiddenSize
        vocabularySize = text.vocabSize
        embeddingMultiplier = text.embeddingMultiplier
        ropeTheta = text.ropeParameters.ropeTheta
        headDimension = text.hiddenSize / text.numAttentionHeads
        for name in modelNames {
            for file in ["main.mlirb", "main.hash", "metadata.json"] {
                guard FileManager.default.fileExists(atPath: directory.appendingPathComponent("\(name).aimodel/\(file)").path) else {
                    throw GraniteError.invalidBundle("missing \(name) model")
                }
            }
        }
        let embeddingURL = directory.appendingPathComponent("embeddings.f16")
        let size = try embeddingURL.resolvingSymlinksInPath().resourceValues(forKeys: [.fileSizeKey]).fileSize
        guard size == text.vocabSize * text.hiddenSize * 2 else {
            throw GraniteError.invalidBundle("incorrect embedding table size")
        }
        guard FileManager.default.fileExists(atPath: directory.appendingPathComponent("tokenizer.json").path) else {
            throw GraniteError.invalidBundle("missing tokenizer")
        }
    }

    static func validBuckets(_ values: [Int], multiple: Int, maximum: Int) -> Bool {
        !values.isEmpty && values == Array(Set(values)).sorted()
            && values.allSatisfy { $0 > 0 && $0 <= maximum && $0 % multiple == 0 }
    }

    static func capacity(for count: Int, buckets: [Int]) throws -> Int {
        guard count >= 0, let capacity = buckets.first(where: { $0 >= count }) else { throw GraniteError.inputTooLong }
        return capacity
    }

    func entrypoint(for name: String, capacity: Int?) -> String {
        if let tiles {
            if specializedEncoderTiles, name.hasPrefix("encoder_"), let capacity {
                return "frames_\(capacity)"
            }
            if specializedEditor, name.hasPrefix("editor_"), name != "editor_head", let capacity {
                return "main_positions_\(capacity)"
            }
            return !tiles.splitEditorAssets && !tiles.fusedEditor && name.hasPrefix("editor_") && name != "editor_head" ? "project" : "main"
        }
        let specialized = name == "encoder" || name == "projector" ? specializedEncoder
            : name.hasPrefix("editor_") && name != "editor_head" && specializedEditor
        guard specialized, let capacity else { return "main" }
        return "main_\(capacity)"
    }

    func initialCapacity(for name: String) -> Int? {
        if specializedEncoderTiles, name.hasPrefix("encoder_") { return tiles?.encoderBuckets.first }
        if name == "encoder" || name == "projector" { return encoderFrameBuckets.first }
        if name.hasPrefix("editor_"), name != "editor_head" { return editorPositionBuckets.first }
        return nil
    }
}
