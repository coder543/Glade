import AVFoundation
import CoreAI
import Darwin
import Foundation
import Synchronization
@testable import STTCoreAI

/// Matches the device harness's bounded recording path, including file reads.
@main struct HybridBenchmarkCLI {
    @MainActor static func main() async throws {
        func option(_ name: String) -> String? {
            guard let i = CommandLine.arguments.firstIndex(of: name), i+1 < CommandLine.arguments.count else { return nil }
            return CommandLine.arguments[i+1]
        }
        guard let model = option("--model"), let audio = option("--audio"), let output = option("--output"),
              let mode = ParakeetDecodingMode(rawValue: option("--decoding") ?? "ctc"),
              let count = Int(option("--runs") ?? "3"), count > 0,
              let concurrency = Int(option("--coreml-concurrency") ?? "4") else {
            throw GraniteError.invalidBundle("--model BUNDLE --audio WAV --output JSON [--coreml-hybrid GRAPHS] [--decoding ctc|tdt]")
        }
        let bundle = try ParakeetHybridModelBundle(directory: URL(fileURLWithPath: model))
        let stages = Mutex<[String: [Double]]>([:])
        let peak = Mutex<[String: UInt64]>([:])
        let progress: @Sendable (GranitePreparationProgress) async -> Void = { event in
            print("Prepare", event.asset, event.phase.rawValue, event.seconds)
        }
        let timing: @Sendable (String, Double) -> Void = { name, seconds in
            stages.withLock { $0[name, default: []].append(seconds) }
        }
        let base: any STTBatchTranscribing
        if let graphs = option("--coreml-hybrid") {
            base = try CoreMLHybridBenchmark(bundle: bundle, directory: URL(fileURLWithPath: graphs),
                mode: mode, cpuOnly: false, concurrency: concurrency, progress: progress, timing: timing)
        } else {
            base = try ParakeetHybridTranscriber(bundle: bundle, mode: mode,
                preparationProgress: progress, stageTiming: timing)
        }
        let runtime = HybridRecordingCollector(base)
        let recording = try STTRecordingTranscriber(runtime: runtime)
        let loadStart = ProcessInfo.processInfo.systemUptime
        try await runtime.prepare()
        let loadSeconds = ProcessInfo.processInfo.systemUptime-loadStart
        let sampler = Task.detached {
            while !Task.isCancelled {
                let values = memory()
                peak.withLock { for (key,value) in values { $0[key] = max($0[key,default:0],value) } }
                try? await Task.sleep(for: .milliseconds(50))
            }
        }
        defer { sampler.cancel() }
        func run(_ path: String) async throws -> [String: Any] {
            let url = URL(fileURLWithPath: path)
            let file = try AVAudioFile(forReading: url)
            guard file.processingFormat.sampleRate == 16000, file.processingFormat.channelCount == 1 else {
                throw GraniteError.invalidBundle("Expected mono 16 kHz audio")
            }
            await runtime.reset()
            stages.withLock { $0 = [:] }; peak.withLock { $0 = memory() }
            let start = Mutex(0.0)
            try await recording.transcribe(fileURL: url, onPrepared: {
                start.withLock { $0 = ProcessInfo.processInfo.systemUptime }
            }, onSegment: { segment in await runtime.append(segment) })
            let seconds = ProcessInfo.processInfo.systemUptime-start.withLock { $0 }
            let rows = try await runtime.result(expectedSamples: file.length)
            return ["seconds":seconds,"rtfx":Double(file.length)/16000/seconds,
                "segments":rows.map(\.json),"consumed_samples":file.length,
                "text":rows.map { $0.transcript.text.trimmingCharacters(in: .whitespacesAndNewlines) }.joined(separator:" "),
                "memory":peak.withLock { $0 },"stage_timings":stages.withLock { $0 }]
        }
        let warmup = try await run(option("--warmup") ?? audio)
        var runs: [[String: Any]] = []
        for index in 0..<count {
            let result = try await run(audio); runs.append(result)
            print("Run",index+1,result["seconds"]!,"seconds;",result["rtfx"]!,"RTFx")
        }
        await base.unload()
        let report: [String: Any] = ["backend":option("--coreml-hybrid") == nil ? "Core AI, ANE preferred" : "Core ML CPU+ANE; CPU TDT decoder",
            "decoding_mode":mode.rawValue,"coreml_encoder_concurrency":concurrency,
            "load_seconds":loadSeconds,"audio_seconds":Double((runs[0]["consumed_samples"] as! Int64))/16000,
            "bundle_metadata":try JSONSerialization.jsonObject(with: Data(contentsOf: bundle.directory.appendingPathComponent("metadata.json"))),
            "scope":"Prepared public recording API, bounded WAV reading, chunking, frontend, predictions, decoding and ordered delivery; excludes report serialization.",
            "memory_scope":"50 ms samples of client physical footprint plus attributed neural no-footprint allocations; excludes clean mapped pages and unattributed system memory.",
            "warmup":warmup,"runs":runs,"complete":true]
        try JSONSerialization.data(withJSONObject:report,options:[.prettyPrinted,.sortedKeys]).write(to:URL(fileURLWithPath:output))
    }

    static func memory() -> [String: UInt64] {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size/MemoryLayout<integer_t>.size)
        let status = withUnsafeMutablePointer(to:&info) { p in
            p.withMemoryRebound(to:integer_t.self,capacity:Int(count)) { task_info(mach_task_self_,task_flavor_t(TASK_VM_INFO),$0,&count) }
        }
        guard status == KERN_SUCCESS else { return [:] }
        let neural = UInt64(max(0,info.ledger_tag_neural_nofootprint_total))
        return ["client_footprint_bytes":info.phys_footprint,"neural_nofootprint_total_bytes":neural,
            "combined_attributed_bytes":info.phys_footprint+neural]
    }
}

private actor HybridRecordingCollector: STTBatchTranscribing {
    struct Row: Sendable {
        let transcript: GraniteTranscript; let start, end: Int64
        var json: [String: Any] { ["text":transcript.text,"draft":transcript.draft,"token_ids":transcript.tokenIDs,"start_sample":start,"end_sample":end] }
    }
    let base: any STTBatchTranscribing
    var predictions: [GraniteTranscript] = []
    var segments: [STTTranscriptSegment] = []
    init(_ base: any STTBatchTranscribing) { self.base = base }
    var maximumAudioSeconds: Double { get async { await base.maximumAudioSeconds } }
    var maximumChunkSeconds: Double { get async { await base.maximumChunkSeconds } }
    var recordingBatchSize: Int { get async { await base.recordingBatchSize } }
    var recordingFixedChunks: Bool { true }
    func prepare() async throws { try await base.prepare() }
    func unload() {} // Benchmark retains prepared resources across repetitions.
    func reset() { predictions.removeAll(); segments.removeAll() }
    func append(_ segment: STTTranscriptSegment) { segments.append(segment) }
    func transcribe(pcm: [Float]) async throws -> GraniteTranscript { try await transcribeBatch(pcm:[pcm])[0] }
    func transcribeBatch(pcm: [[Float]]) async throws -> [GraniteTranscript] {
        let result = try await base.transcribeBatch(pcm:pcm); predictions += result; return result
    }
    func result(expectedSamples: Int64) throws -> [Row] {
        guard predictions.count == segments.count else { throw GraniteError.invalidBundle("Output/segment count mismatch") }
        var end: Int64 = 0; var rows: [Row] = []
        for (segment,prediction) in zip(segments,predictions) {
            guard segment.startSample == end, segment.text == prediction.text else { throw GraniteError.invalidBundle("Unordered output") }
            let start = end; end += Int64(segment.sampleCount)
            rows.append(Row(transcript:prediction,start:start,end:end))
        }
        guard end == expectedSamples else { throw GraniteError.invalidBundle("Audio samples omitted") }
        return rows
    }
}
