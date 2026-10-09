import Foundation
import Testing
@testable import Glade

@Test func pocketEveryLanguageMatchesOriginalTextPreparationAndTokenization() throws {
    struct Row: Decodable {
        let language, text, decoded, prepared: String
        let ids: [Int]
        let framesAfterEOS: Int
        let chunks: [String]
        let configuration: PocketTextConfiguration
    }
    let file = try #require(Bundle.module.url(forResource:"pocket-multilingual-golden",withExtension:"json"))
    let rows = try JSONDecoder().decode([Row].self,from:Data(contentsOf:file))
    for language in Set(rows.map(\.language)) {
        let path = try #require(Bundle.module.url(forResource:"pocket-\(language)-tokenizer",withExtension:"json"))
        let tokenizer = try PocketTokenizer(data:Data(contentsOf:path))
        for row in rows where row.language == language {
            #expect(tokenizer.encode(row.text) == row.ids,"\(language): \(row.text)")
            #expect(tokenizer.decode(row.ids) == row.decoded)
            let prepared = try PocketText.prepare(row.text,configuration:row.configuration)
            #expect(prepared.text == row.prepared)
            #expect(prepared.framesAfterEOS == row.framesAfterEOS)
            #expect(try PocketText.chunks(row.text,tokenizer:tokenizer,configuration:row.configuration) == row.chunks,"\(language) chunk plan")
        }
    }
}

@Test func pocketTextMatchesKyutaiTokenizerAndChunking() throws {
    struct Row: Decodable {
        let text, decoded, prepared: String
        let ids: [Int]
        let frames_after_eos: Int
        let chunks: [String]
    }
    let root = try #require(Bundle.module.url(forResource: "text-golden", withExtension: "json")?.deletingLastPathComponent())
    let tokenizer = try PocketTokenizer(data: Data(contentsOf: root.appending(path: "tokenizer.json")))
    let rows = try JSONDecoder().decode([Row].self, from: Data(contentsOf: root.appending(path: "text-golden.json")))
    for row in rows {
        #expect(tokenizer.encode(row.text) == row.ids, "Tokenization: \(row.text)")
        #expect(tokenizer.decode(row.ids) == row.decoded, "Decoding: \(row.text)")
        let prepared = try PocketText.prepare(row.text)
        #expect(prepared.text == row.prepared)
        #expect(prepared.framesAfterEOS == row.frames_after_eos)
        #expect(try PocketText.chunks(row.text, tokenizer: tokenizer) == row.chunks, "Chunking: \(row.text)")
    }
}

@Test func pocketFullMoonSpeechMatchesKyutaiChunkPlan() throws {
    struct Plan: Decodable {
        struct Chunk: Decodable { let text: String; let tokens: [Int] }
        let text: String; let chunks: [Chunk]
    }
    let root = try #require(Bundle.module.url(forResource: "moon-plan", withExtension: "json")?.deletingLastPathComponent())
    let tokenizer = try PocketTokenizer(data: Data(contentsOf: root.appending(path: "tokenizer.json")))
    let plan = try JSONDecoder().decode(Plan.self, from: Data(contentsOf: root.appending(path: "moon-plan.json")))
    let chunks = try PocketText.chunks(plan.text, tokenizer: tokenizer)
    #expect(chunks == plan.chunks.map(\.text))
    for (text, expected) in zip(chunks, plan.chunks) {
        #expect(tokenizer.encode(try PocketText.prepare(text).text) == expected.tokens)
    }
}
