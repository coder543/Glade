import Foundation
import MLX
import Glade

extension MOSSSynthesizer {
    package func exportMapped(to directory: URL) throws {
        guard !busy else { throw TTSError.busy }; busy = true; defer { busy = false }
        try loadLanguage(); try language!.exportMapped(to: directory, source: bundle.languageDirectory)
    }
    package func referenceHidden(promptTokens: [Int32]) async throws -> [Float] {
        guard !busy else { throw TTSError.busy }; busy = true; defer { busy = false }
        try await load()
        return try language!.prefill(promptTokens).0.asType(.float32).asArray(Float.self)
    }
    package func raggedBatchError(promptTokens: [Int32]) async throws -> Float {
        guard !busy else { throw TTSError.busy }; busy = true; defer { busy = false }
        try await load(); return try language!.raggedBatchError(promptTokens)
    }
    /// Explicit real-model diagnostic; not used by application synthesis.
    package func profileMemory(text: String, codes: [Int32],
                               report: @Sendable (String, Double, [String: UInt64]) -> Void) async throws {
        guard !busy else { throw TTSError.busy }; busy = true; defer { busy = false }
        let begin = ProcessInfo.processInfo.systemUptime
        var session: MOSSLanguage.Session?
        func snapshot(_ name: String) {
            var values = language?.weightBytes ?? [:]
            values["kv_logical_bytes"] = UInt64(session?.cacheBytes ?? 0)
            values["shared_prompt_logical_bytes"] = UInt64(language?.sharedPromptBytes ?? 0)
            report(name, ProcessInfo.processInfo.systemUptime-begin, values)
        }
        snapshot("empty_runtime")
        language = try MOSSLanguage(directory: bundle.languageDirectory)
        snapshot("language_loaded")
        Memory.clearCache(); snapshot("language_temporary_pool_cleared")
        session = MOSSLanguage.Session(model: language!, seed: 42)
        let prompt = try processor.prompt(text: text, referenceCodes: voice?.audioCodes ?? [])
        for id in 0..<maximumBatchSize { try session!.admit(id: id, prompt: prompt, limit: 320) }
        snapshot("batch_prefilled")
        for _ in 0..<16 { _ = try session!.step() }
        snapshot("language_decode_warm")
        try await decoder.prepare(); snapshot("codec_loaded")
        _ = try await decoder.decode(codes: codes); snapshot("codec_first_render")
        try await decoder.unload(); snapshot("codec_unloaded")
        try await Task.sleep(for: .milliseconds(100)); snapshot("codec_unloaded_100ms")
        try await Task.sleep(for: .seconds(1)); snapshot("codec_unloaded_1s")
        try await decoder.prepare(); snapshot("codec_reloaded")
        _ = try await decoder.decode(codes: codes); snapshot("codec_second_render")
        try await decoder.unload()
        session = nil; Memory.clearCache(); snapshot("live_sequences_released")
        language?.discardSharedPrompt(); Memory.clearCache(); snapshot("shared_prompt_released")
        language = nil; Memory.clearCache(); snapshot("language_released")
    }
    package func profileDecoder(text: String, batches: [Int], steps: Int,
                                report: @Sendable (String, Double, [String: UInt64]) -> Void) async throws {
        guard !busy, !batches.isEmpty, batches.allSatisfy({ (1...32).contains($0) }), (1...512).contains(steps) else {
            throw TTSError.invalidRequest("Invalid decoder diagnostic")
        }
        busy = true; defer { busy = false }
        try await decoder.unload()
        if language == nil { language = try MOSSLanguage(directory: bundle.languageDirectory) }
        let prompt = try processor.prompt(text: text, referenceCodes: voice?.audioCodes ?? [])
        let begin = ProcessInfo.processInfo.systemUptime
        for batch in batches {
            var session: MOSSLanguage.Session? = MOSSLanguage.Session(model: language!, seed: 42)
            let prefill = ProcessInfo.processInfo.systemUptime
            for id in 0..<batch { try session!.admit(id: id, prompt: prompt, limit: 5000) }
            let prefillSeconds = ProcessInfo.processInfo.systemUptime-prefill
            for _ in 0..<40 { _ = try session!.step() }
            guard session!.activeCount == batch else { throw TTSError.invalidRequest("Use a longer text for the decoder diagnostic") }
            Memory.peakMemory = 0
            report("batch_\(batch)_before", ProcessInfo.processInfo.systemUptime-begin,
                   ["lanes":UInt64(batch),"kv_logical_bytes":UInt64(session!.cacheBytes)])
            let start = ProcessInfo.processInfo.systemUptime
            for _ in 0..<steps {
                _ = try session!.step()
                guard session!.activeCount == batch else { throw TTSError.invalidRequest("A stream ended during the fixed-work diagnostic") }
                await Task.yield()
            }
            let seconds = ProcessInfo.processInfo.systemUptime-start
            report("batch_\(batch)_after", ProcessInfo.processInfo.systemUptime-begin,
                   ["lanes":UInt64(batch),"steps":UInt64(steps),"kv_logical_bytes":UInt64(session!.cacheBytes),
                    "decode_microseconds":UInt64(seconds*1e6),"prefill_microseconds":UInt64(prefillSeconds*1e6)])
            session = nil; Memory.clearCache()
        }
    }
}
