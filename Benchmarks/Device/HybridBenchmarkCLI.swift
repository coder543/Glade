import AVFoundation
import CoreAI
import CryptoKit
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
              let count = Int(option("--runs") ?? "3"), count > 0,
              let concurrency = Int(option("--coreml-concurrency") ?? "1"), (1...4).contains(concurrency) else {
            throw GraniteError.invalidBundle("--model BUNDLE --audio WAV --output JSON [--coreml-hybrid GRAPHS] [--decoding ctc|tdt]")
        }
        let directory = URL(fileURLWithPath: model)
        guard let metadata = try JSONSerialization.jsonObject(with: Data(contentsOf: directory.appendingPathComponent("metadata.json"))) as? [String: Any] else {
            throw GraniteError.invalidBundle("Missing model metadata")
        }
        let cpuOnly = CommandLine.arguments.contains("--cpu-only")
        if metadata["format"] as? String == "nemotron-rnnt-streaming-coreml-v1" {
            return try await runStreamingASR(directory: directory, metadata: metadata, audio: audio,
                warmup: option("--warmup") ?? audio, output: URL(fileURLWithPath: output),
                count: count, cpuOnly: cpuOnly, prepareOnly: CommandLine.arguments.contains("--prepare-only"))
        }
        if metadata["format"] as? String == "nemotron3-diarization-coreml-v1" {
            return try await runDiarization(directory: directory, metadata: metadata, audio: audio,
                warmup: option("--warmup") ?? audio, output: URL(fileURLWithPath: output),
                count: count, cpuOnly: cpuOnly, prepareOnly: CommandLine.arguments.contains("--prepare-only"))
        }
        let isCoreMLParakeet = metadata["format"] as? String == "parakeet-tdt-coreml-v1"
        let batchedCPUDecoder = CommandLine.arguments.contains("--coreml-batched-decoder")
        let singleThreadedBLAS = CommandLine.arguments.contains("--coreml-single-threaded-blas")
        guard (!batchedCPUDecoder && !singleThreadedBLAS) || isCoreMLParakeet else {
            throw GraniteError.invalidBundle("Core ML decoder options require a Core ML TDT bundle")
        }
        guard let mode = ParakeetDecodingMode(rawValue: option("--decoding") ?? (isCoreMLParakeet ? "tdt" : "ctc")),
              !isCoreMLParakeet || mode == .tdt else {
            throw GraniteError.invalidBundle("Parakeet V2 Core ML uses TDT decoding")
        }
        let stages = Mutex<[String: [Double]]>([:])
        let peak = Mutex(memory())
        let sampler = Task.detached {
            while !Task.isCancelled {
                let values = memory()
                peak.withLock { for (key,value) in values { $0[key] = max($0[key,default:0],value) } }
                try? await Task.sleep(for: .milliseconds(50))
            }
        }
        defer { sampler.cancel() }
        let progress: @Sendable (GranitePreparationProgress) async -> Void = { event in
            print("Prepare", event.asset, event.phase.rawValue, event.seconds)
        }
        let timing: @Sendable (String, Double) -> Void = { name, seconds in
            stages.withLock { $0[name, default: []].append(seconds) }
        }
        let loadStart = ProcessInfo.processInfo.systemUptime
        let base: any STTBatchTranscribing
        if isCoreMLParakeet {
            base = try CoreMLParakeetTDTBenchmark(directory: directory, cpuOnly: cpuOnly,
                concurrency: concurrency, batchedCPUDecoder: batchedCPUDecoder,
                singleThreadedBLAS: singleThreadedBLAS, progress: progress, timing: timing)
        } else if let graphs = option("--coreml-hybrid") {
            let bundle = try ParakeetHybridModelBundle(directory: directory)
            base = try CoreMLHybridBenchmark(bundle: bundle, directory: URL(fileURLWithPath: graphs),
                mode: mode, cpuOnly: cpuOnly, concurrency: concurrency, progress: progress, timing: timing)
        } else {
            let bundle = try ParakeetHybridModelBundle(directory: directory)
            base = try ParakeetHybridTranscriber(bundle: bundle, mode: mode,
                decoderPlacement: cpuOnly ? .cpu : nil,
                encoderSpecialization: cpuOnly ? .cpuOnly : .init(preferredComputeUnitKind: .neuralEngine),
                preparationProgress: progress, stageTiming: timing)
        }
        let runtime = HybridRecordingCollector(base)
        let recording = try STTRecordingTranscriber(runtime: runtime)
        try await runtime.prepare()
        let loadSeconds = ProcessInfo.processInfo.systemUptime-loadStart
        let loadMemory = peak.withLock { $0 }
        if CommandLine.arguments.contains("--prepare-only") {
            try write(["complete":true,"prepare_only":true,"load_seconds":loadSeconds,
                "load_memory":loadMemory,"bundle_metadata":metadata], to:URL(fileURLWithPath:output))
            await base.unload()
            return
        }
        func run(_ path: String) async throws -> [String: Any] {
            let url = URL(fileURLWithPath: path)
            let file = try AVAudioFile(forReading: url)
            guard file.processingFormat.sampleRate == 16000, file.processingFormat.channelCount == 1 else {
                throw GraniteError.invalidBundle("Expected mono 16 kHz audio")
            }
            await runtime.reset()
            stages.withLock { $0 = [:] }; peak.withLock { $0 = memory() }
            let thermal = ProcessInfo.processInfo.thermalState.rawValue
            let start = Mutex(0.0)
            try await recording.transcribe(fileURL: url, onPrepared: {
                start.withLock { $0 = ProcessInfo.processInfo.systemUptime }
            }, onSegment: { segment in await runtime.append(segment) })
            let seconds = ProcessInfo.processInfo.systemUptime-start.withLock { $0 }
            let rows = try await runtime.result(expectedSamples: file.length)
            return ["seconds":seconds,"rtfx":Double(file.length)/16000/seconds,
                "segments":rows.map(\.json),"consumed_samples":file.length,
                "text":rows.map { $0.transcript.text.trimmingCharacters(in: .whitespacesAndNewlines) }.joined(separator:" "),
                "memory":peak.withLock { $0 },"stage_timings":stages.withLock { $0 },
                "thermal_start":thermal,"thermal_end":ProcessInfo.processInfo.thermalState.rawValue]
        }
        let warmup = try await run(option("--warmup") ?? audio)
        var runs: [[String: Any]] = []
        for index in 0..<count {
            let result = try await run(audio); runs.append(result)
            print("Run",index+1,result["seconds"]!,"seconds;",result["rtfx"]!,"RTFx")
        }
        await base.unload()
        let isCoreML = isCoreMLParakeet || option("--coreml-hybrid") != nil
        let report: [String: Any] = ["backend":isCoreML ? "Experimental Core ML \(cpuOnly ? "CPU-only" : "CPU+ANE"); CPU decoder" : "Core AI \(cpuOnly ? "CPU-only" : "ANE preferred")",
            "decoding_mode":mode.rawValue,"coreml_encoder_concurrency":concurrency,
            "coreml_cpu_decoder_batching":batchedCPUDecoder,
            "coreml_cpu_decoder_threading":singleThreadedBLAS ? "single-threaded BLAS" : "Accelerate default",
            "load_seconds":loadSeconds,"load_memory":loadMemory,
            "audio_seconds":Double((runs[0]["consumed_samples"] as! Int64))/16000,
            "bundle_metadata":metadata,
            "scope":"Prepared public recording API, bounded WAV reading, chunking, frontend, predictions, decoding and ordered delivery; excludes report serialization.",
            "memory_scope":"50 ms samples of client physical footprint plus attributed neural no-footprint allocations; excludes clean mapped pages and unattributed system memory.",
            "warmup":warmup,"runs":runs,"complete":true]
        try write(report, to:URL(fileURLWithPath:output))
    }

    static func write(_ value: [String: Any], to url: URL) throws {
        try JSONSerialization.data(withJSONObject:value,options:[.prettyPrinted,.sortedKeys]).write(to:url,options:.atomic)
    }

    static func runStreamingASR(directory: URL, metadata: [String: Any], audio: String,
                                warmup: String, output: URL, count: Int, cpuOnly: Bool,
                                prepareOnly: Bool) async throws {
        let stages = Mutex<[String: [Double]]>([:])
        let peak = Mutex(memory())
        let sampler = Task.detached {
            while !Task.isCancelled {
                let values = memory()
                peak.withLock { for (key,value) in values { $0[key] = max($0[key,default:0],value) } }
                try? await Task.sleep(for:.milliseconds(50))
            }
        }
        defer { sampler.cancel() }
        let loadStart = ProcessInfo.processInfo.systemUptime
        let asr = try CoreMLNemotronStreamingBenchmark(directory:directory,cpuOnly:cpuOnly,
            stageTiming: { name,seconds in stages.withLock { $0[name,default:[]].append(seconds) } },
            preparationProgress: { event in print("Prepare",event.asset,event.phase.rawValue,event.seconds) })
        try await asr.prepare()
        let loadSeconds = ProcessInfo.processInfo.systemUptime-loadStart
        let loadMemory = peak.withLock { $0 }
        if prepareOnly {
            try write(["complete":true,"prepare_only":true,"load_seconds":loadSeconds,
                "load_memory":loadMemory,"bundle_metadata":metadata],to:output)
            try await asr.unload(); return
        }
        var expectedTokens: [Int]?
        func run(_ path: String, timed: Bool) async throws -> [String:Any] {
            try await asr.reset()
            stages.withLock { $0.removeAll(keepingCapacity:true) }; peak.withLock { $0 = memory() }
            let start = ProcessInfo.processInfo.systemUptime
            let reader = try STTAudioFileReader(url:URL(fileURLWithPath:path))
            var samples = 0
            while let pcm = try reader.read(seconds:0.16) { _ = try await asr.process(pcm:pcm); samples += pcm.count }
            let final = try await asr.finish()
            let seconds = ProcessInfo.processInfo.systemUptime-start
            guard samples == final.samplesReceived else { throw GraniteError.invalidBundle("Streaming audio samples omitted") }
            if timed {
                guard expectedTokens == nil || expectedTokens == final.tokenIDs else { throw GraniteError.invalidBundle("Unstable streaming tokens") }
                expectedTokens = final.tokenIDs
            }
            return ["seconds":seconds,"rtfx":Double(samples)/16000/seconds,"consumed_samples":samples,
                "text":final.text,"token_ids":final.tokenIDs,"token_frames":final.tokenFrames,
                "encoder_updates":final.encoderUpdates,"memory":peak.withLock { $0 },"stage_timings":stages.withLock { $0 }]
        }
        let warmupResult = try await run(warmup,timed:false)
        var runs: [[String:Any]] = []
        for index in 0..<count {
            let result = try await run(audio,timed:true); runs.append(result)
            print("Run",index+1,result["seconds"]!,"seconds;",result["rtfx"]!,"RTFx")
        }
        try await asr.unload()
        try write(["complete":true,"backend":"Experimental Core ML \(cpuOnly ? "CPU-only" : "CPU+ANE") streaming encoder; CPU RNN-T decoder",
            "bundle_metadata":metadata,"load_seconds":loadSeconds,"load_memory":loadMemory,
            "audio_seconds":Double(runs[0]["consumed_samples"] as! Int)/16000,"warmup":warmupResult,"runs":runs,
            "scope":"Bounded PCM reading, frontend, persistent attention/convolution/predictor caches, stage loads, predictions and ordered delivery; excludes preparation and serialization."],to:output)
    }

    /// Same 160-ms PCM delivery and persistent cache used on the Watch, without
    /// real-time pauses. Raw probabilities allow an off-device source check.
    static func runDiarization(directory: URL, metadata: [String: Any], audio: String,
                              warmup: String, output: URL, count: Int, cpuOnly: Bool,
                              prepareOnly: Bool) async throws {
        let stages = Mutex<[String: [Double]]>([:])
        let peak = Mutex(memory())
        let sampler = Task.detached {
            while !Task.isCancelled {
                let values = memory()
                peak.withLock { for (key,value) in values { $0[key] = max($0[key,default:0],value) } }
                try? await Task.sleep(for:.milliseconds(50))
            }
        }
        defer { sampler.cancel() }
        let loadStart = ProcessInfo.processInfo.systemUptime
        let diarizer = try CoreMLDiarizationBenchmark(directory:directory,cpuOnly:cpuOnly,
            stageTiming: { name,seconds in stages.withLock { $0[name,default:[]].append(seconds) } },
            preparationProgress: { event in print("Prepare",event.asset,event.phase.rawValue,event.seconds) })
        try await diarizer.prepare()
        let loadSeconds = ProcessInfo.processInfo.systemUptime-loadStart
        let loadMemory = peak.withLock { $0 }
        if prepareOnly {
            try write(["complete":true,"prepare_only":true,"load_seconds":loadSeconds,
                "load_memory":loadMemory,"bundle_metadata":metadata],to:output)
            try await diarizer.unload()
            return
        }
        var expectedHash: String?
        func run(_ path: String, persist: Bool) async throws -> [String:Any] {
            try await diarizer.reset()
            stages.withLock { $0.removeAll(keepingCapacity:true) }
            peak.withLock { $0 = memory() }
            let start = ProcessInfo.processInfo.systemUptime
            let reader = try STTAudioFileReader(url:URL(fileURLWithPath:path))
            var samples = 0, probabilities: [Float] = []
            func consume(_ updates: [NemotronDiarizationUpdate]) throws {
                for update in updates {
                    guard update.startFrame == probabilities.count/8 else {
                        throw GraniteError.invalidBundle("Noncontiguous diarization output")
                    }
                    probabilities.append(contentsOf:update.probabilities)
                }
            }
            while let pcm = try reader.read(seconds:0.16) {
                try consume(try await diarizer.process(pcm:pcm)); samples += pcm.count
            }
            try consume(try await diarizer.finish())
            let seconds = ProcessInfo.processInfo.systemUptime-start
            let runMemory = peak.withLock { $0 }
            guard let chunk = metadata["chunk_frames"] as? Int, let right = metadata["right_context_frames"] as? Int else {
                throw GraniteError.invalidBundle("Missing diarization cadence metadata")
            }
            let firstSamples = ((chunk+right)*8-1)*160+200
            let frames = samples < firstSamples ? samples/160 : max(0,(samples-256)/160+1)
            guard probabilities.count == frames*8, probabilities.allSatisfy(\.isFinite) else {
                throw GraniteError.invalidBundle("Incomplete or nonfinite diarization output")
            }
            let bytes = probabilities.withUnsafeBytes { Data($0) }
            let hash = SHA256.hash(data:bytes).map { String(format:"%02x",$0) }.joined()
            if persist {
                guard expectedHash == nil || expectedHash == hash else { throw GraniteError.invalidBundle("Unstable diarization probabilities") }
                expectedHash = hash
                try bytes.write(to:output.appendingPathExtension("probabilities.f32"),options:.atomic)
            }
            return ["seconds":seconds,"rtfx":Double(samples)/16000/seconds,
                "consumed_samples":samples,"frames":frames,"probability_sha256":hash,
                "memory":runMemory,"stage_timings":stages.withLock { $0 },
                "text":"\(frames) speaker frames"]
        }
        let warmupResult = try await run(warmup,persist:false)
        var runs: [[String:Any]] = []
        for index in 0..<count {
            let result = try await run(audio,persist:true); runs.append(result)
            print("Run",index+1,result["seconds"]!,"seconds;",result["rtfx"]!,"RTFx")
        }
        try await diarizer.unload()
        try write(["complete":true,"backend":"Experimental Core ML \(cpuOnly ? "CPU-only" : "CPU+ANE"); persistent streaming diarization",
            "bundle_metadata":metadata,"load_seconds":loadSeconds,"load_memory":loadMemory,
            "audio_seconds":Double(runs[0]["consumed_samples"] as! Int)/16000,
            "warmup":warmupResult,"runs":runs,
            "scope":"Bounded PCM reading, frontend, streaming state/cache, predictions and ordered delivery; excludes preparation, output hashing and probability-file writing."],to:output)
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
        var json: [String: Any] {
            var row: [String: Any] = ["text":transcript.text,"draft":transcript.draft,
                "token_ids":transcript.tokenIDs,"start_sample":start,"end_sample":end]
            if let timings = transcript.tokenTimings {
                row["token_timings"] = timings.map { timing -> [String: Any] in
                    ["token_id":timing.tokenID,"start_seconds":timing.startSeconds,"end_seconds":timing.endSeconds]
                }
            }
            if let timings = transcript.wordTimings {
                row["word_timings"] = timings.map { timing -> [String: Any] in
                    ["text":timing.text,"start_seconds":timing.startSeconds,"end_seconds":timing.endSeconds]
                }
            }
            return row
        }
    }
    let base: any STTBatchTranscribing
    var predictions: [GraniteTranscript] = []
    var segments: [STTTranscriptSegment] = []
    init(_ base: any STTBatchTranscribing) { self.base = base }
    var maximumAudioSeconds: Double { get async { await base.maximumAudioSeconds } }
    var maximumChunkSeconds: Double { get async { await base.maximumChunkSeconds } }
    var recordingBatchSize: Int { get async { await base.recordingBatchSize } }
    var recordingFixedChunks: Bool { get async { await base.recordingFixedChunks } }
    func makeRecordingChunker(maximumSeconds: Double) async throws -> (any STTModelChunking)? {
        try await base.makeRecordingChunker(maximumSeconds: maximumSeconds)
    }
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
