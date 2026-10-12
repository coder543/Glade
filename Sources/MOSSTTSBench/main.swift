import AVFoundation
import Darwin
import Foundation
import Glade
import GladeMOSS
import MLX
import Synchronization

@main struct MOSSBenchmark {
    struct MemoryPhase: Codable, Sendable {
        let name: String
        let seconds: Double
        let memory, model: [String: UInt64]
    }
    struct BufferEvent: Codable, Sendable {
        let seconds: Double
        let state: String
        let playbackSeconds, bufferedThroughSeconds, completedThroughSeconds: Double
    }
    static func main() async {
        do {
            let args = CommandLine.arguments
            func option(_ name: String) -> String? { guard let i = args.firstIndex(of: name), i+1 < args.count else { return nil }; return args[i+1] }
            guard let model = option("--model"), let codec = option("--codec"), let output = option("--output") else {
                throw TTSError.invalidRequest("moss-tts-bench --model DIR --codec DIR --output DIR [--text TEXT | --text-file FILE] [--batch-size 2] [--plan-only]")
            }
            let root = URL(filePath: output)
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            let text = try option("--text-file").map { try String(contentsOfFile: $0, encoding: .utf8) }
                ?? option("--text") ?? "Hello, this is a test of speech synthesis on Apple Silicon."
            let budget = try MOSSGenerationBudget(maximumGeneratedPositions: Int(option("--max-tokens") ?? "5000") ?? 5000,
                                                  targetSpeechSeconds: Double(option("--target-seconds") ?? "300") ?? 300)
            let batchSize = Int(option("--batch-size") ?? "2") ?? 2
            guard let codecResidency = MOSSCodecResidency(rawValue: option("--codec-residency") ?? "resident") else {
                throw TTSError.invalidRequest("Invalid codec residency")
            }
            guard let weightResidency = MOSSWeightResidency(rawValue: option("--weight-residency") ?? "resident"),
                  let delivery = MOSSAudioDelivery(rawValue: option("--delivery") ?? "sourceOrder"),
                  let renderingPolicy = MOSSRenderingPolicy(rawValue: option("--rendering-policy") ?? "serial") else {
                throw TTSError.invalidRequest("Invalid residency or audio delivery policy")
            }
            let cacheMiB = Int(option("--gpu-cache-mib") ?? "128") ?? 128
            guard cacheMiB >= 0 else { throw TTSError.invalidRequest("Invalid GPU buffer-pool limit") }
            Memory.cacheLimit = cacheMiB * 1024 * 1024
            let inputTexts = try option("--texts-json").map { try JSONDecoder().decode([String].self, from: Data(contentsOf: URL(filePath: $0))) } ?? [text]
            let texts = Array(repeating: inputTexts, count: max(1, Int(option("--copies") ?? "1") ?? 1)).flatMap { $0 }
            let peaks = Mutex<[String: UInt64]>([:])
            let sampler = Task.detached {
                while !Task.isCancelled {
                    peaks.withLock { p in for (key,value) in memory() { p[key] = max(p[key,default:0],value) } }
                    try? await Task.sleep(for: .milliseconds(20))
                }
            }
            defer { sampler.cancel() }
            let recovery = try option("--mfa").map { MFATTSPrefixRecovery(bundle: try MFAForcedAlignerBundle(directory: URL(filePath: $0))) }
            if let file = option("--recover-audio") {
                guard let recovery else { throw TTSError.invalidRequest("--recover-audio requires --mfa") }
                let reader = try STTAudioFileReader(url: URL(filePath: file), sampleRate: 24000)
                var pcm: [Float] = []
                while let part = try reader.read() { pcm.append(contentsOf: part) }
                guard let result = try await recovery.recover(audio: TTSAudio(pcm: pcm, sampleRate: 24000), transcript: text) else {
                    throw TTSError.invalidRequest("No verified sentence prefix to preserve")
                }
                try writeWave(result.audio.pcm, to: root.appending(path: "preserved.wav"))
                try writeJSON(["source_end_utf16":result.sourceEndUTF16,"preserved_seconds":result.audio.audioSeconds,
                               "input_audio_seconds":reader.duration,"alignment_seconds":result.alignmentSeconds,
                               "preserved_text":(text as NSString).substring(to:result.sourceEndUTF16)],
                              to:root.appending(path:"recovery.json"))
                return
            }
            var voice: MOSSVoiceConditioning?
            if let voiceFile = option("--voice-file") {
                guard let encoderDirectory = option("--voice-encoder") else { throw TTSError.invalidRequest("--voice-file requires --voice-encoder") }
                let encoder = MOSSVoiceEncoder(encoderDirectory: URL(filePath: encoderDirectory), codecDirectory: URL(filePath: codec))
                if args.contains("--voice-only") { await encoder.captureDiagnostics() }
                let start = ProcessInfo.processInfo.systemUptime
                voice = try await encoder.prepare(TTSVoiceReference(audioURL: URL(filePath: voiceFile)),
                                                   cacheDirectory: option("--voice-cache").map { URL(filePath: $0) })
                print("Prepared voice in \(ProcessInfo.processInfo.systemUptime-start)s"); fflush(stdout)
                if let voice, args.contains("--voice-only") {
                    try voice.audioCodes.withUnsafeBytes { try Data($0).write(to: root.appending(path: "voice-codes.i32")) }
                    if let latent = await encoder.diagnosticLatents {
                        try latent.withUnsafeBytes { try Data($0).write(to: root.appending(path: "voice-latent.f32")) }
                    }
                    try writeJSON(["audio_seconds":voice.audioSeconds,"frames":voice.audioCodes.count/32,
                                   "seconds":ProcessInfo.processInfo.systemUptime-start,"peak_memory":peaks.withLock{$0}], to:root.appending(path:"voice-result.json"))
                    return
                }
            }
            var plan = MOSSSynthesisPlan(texts: texts, budget: budget)
            _ = try plan.nextBatch(maximumCount: batchSize)
            let processor = try MOSSTextProcessor(tokenizerURL: URL(filePath: model).appending(path: "tokenizer.json"))
            let planReport: [[String: Any]] = try plan.pending.map {
                ["order":$0.order,"text":$0.text,"characters":$0.text.unicodeScalars.count,
                 "prompt_ids":try processor.prompt(text:$0.text, referenceCodes:voice?.audioCodes ?? []).textTokens,"generation_limit":budget.limit(for:$0.text)]
            }
            try writeJSON(planReport, to: root.appending(path: "plan.json"))
            if args.contains("--dump-prompt"), let text = texts.first {
                let prompt = try processor.prompt(text: text, referenceCodes: voice?.audioCodes ?? [])
                try prompt.rows.withUnsafeBytes { try Data($0).write(to: root.appending(path: "prompt.i32")) }
            }
            if args.contains("--plan-only") { print("Planned \(plan.pending.count) units"); return }
            let begin = ProcessInfo.processInfo.systemUptime
            if let codesPath = option("--codes") {
                let data = try Data(contentsOf: URL(filePath: codesPath))
                guard data.count.isMultiple(of: 128) else { throw TTSError.invalidRequest("Expected frame-major raw Int32 codes") }
                let codes = data.withUnsafeBytes { Array($0.bindMemory(to: Int32.self)) }
                let decoder = try MOSSAudioDecoder(directory: URL(filePath: codec), residency: codecResidency)
                try await decoder.prepare()
                let preparation = ProcessInfo.processInfo.systemUptime - begin
                let start = ProcessInfo.processInfo.systemUptime
                var pcm: [Float] = []
                if let raw = option("--codec-stream-frames"), let frames = Int(raw), frames > 0 {
                    let stream = try await decoder.beginStream()
                    for first in stride(from: 0, to: codes.count, by: frames*32) {
                        pcm += try await decoder.append(codes: Array(codes[first..<min(codes.count,first+frames*32)]), to: stream)
                    }
                    try await decoder.endStream(stream)
                } else { pcm = try await decoder.decode(codes: codes) }
                let elapsed = ProcessInfo.processInfo.systemUptime - start
                try writeWave(pcm, to: root.appending(path: "generated.wav"))
                try writeJSON(["preparation_seconds":preparation,"synthesis_seconds":elapsed,
                               "audio_seconds":Double(pcm.count)/24000,"rtfx":Double(pcm.count)/24000/elapsed,
                               "peak_memory":peaks.withLock{$0}], to:root.appending(path:"result.json"))
                return
            }
            let bundle = try MOSSModelBundle(languageDirectory: URL(filePath: model), codecDirectory: URL(filePath: codec))
            let runtime = try MOSSSynthesizer(bundle: bundle, budget: budget, maximumBatchSize: batchSize,
                                              maximumKVCacheBytes: Int((Double(option("--max-kv-gib") ?? "2") ?? 2)*Double(1024*1024*1024)), voice: voice, recovery: recovery,
                                              codecResidency: codecResidency, weightResidency: weightResidency,
                                              renderingPolicy: renderingPolicy,
                                              maximumBufferedAudioChunks: Int(option("--buffered-audio-chunks") ?? "2") ?? 2)
            if args.contains("--capture-codes") {
                try await runtime.captureGenerations { id, unit, codes, positions, completed in
                    let name = "generation-\(id)"
                    try codes.withUnsafeBytes { try Data($0).write(to: root.appending(path: name+".i32")) }
                    try writeJSON(["order":unit.order,"text":unit.text,"positions":positions,
                                   "completed":completed,"frames":codes.count/32], to:root.appending(path:name+".json"))
                }
            }
            if let limit = option("--test-first-generation-limit").flatMap(Int.init) {
                try await runtime.limitFirstGenerationForRecoveryTest(to: limit)
            }
            if let export = option("--export-mapped") {
                try await runtime.exportMapped(to: URL(filePath: export))
                print("Exported exact fused, page-aligned tensors"); return
            }
            if args.contains("--decode-control") {
                let batches = (option("--batch-sizes") ?? "1,2,4,8,16").split(separator: ",").compactMap { Int($0) }
                let phases = Mutex<[MemoryPhase]>([])
                try await runtime.profileDecoder(text: text, batches: batches, steps: Int(option("--steps") ?? "128") ?? 128) { name, seconds, model in
                    let phase = MemoryPhase(name: name, seconds: seconds, memory: memory(), model: model)
                    phases.withLock { $0.append(phase) }
                    print(name, seconds, phase.model, phase.memory); fflush(stdout)
                }
                let encoder = JSONEncoder(); encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
                try encoder.encode(phases.withLock { $0 }).write(to: root.appending(path: "decoder-control.json"))
                return
            }
            if let codesPath = option("--memory-phases") {
                let data = try Data(contentsOf: URL(filePath: codesPath))
                let codes = data.withUnsafeBytes { Array($0.bindMemory(to: Int32.self)) }
                let phases = Mutex<[MemoryPhase]>([])
                try await runtime.profileMemory(text: text, codes: codes) { name, seconds, sizes in
                    var sizes = sizes
                    if let resident = try? fileResidentBytes(URL(filePath: model).appending(path: "weights.bin")) {
                        sizes["mapped_file_cached_bytes"] = resident
                    }
                    let phase = MemoryPhase(name: name, seconds: seconds, memory: memory(), model: sizes)
                    phases.withLock { $0.append(phase) }
                    print(name, seconds, phase.memory); fflush(stdout)
                }
                let encoder = JSONEncoder(); encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
                try encoder.encode(phases.withLock { $0 }).write(to: root.appending(path: "memory-phases.json"))
                return
            }
            try await runtime.prepare()
            let preparation = ProcessInfo.processInfo.systemUptime - begin
            print("Prepared native Swift MOSS in \(preparation)s"); fflush(stdout)
            if let reference = option("--reference-hidden") {
                let tokens = try processor.promptTokens(text: text)
                let actual = try await runtime.referenceHidden(promptTokens: tokens)
                let data = try Data(contentsOf: URL(filePath: reference))
                let expected = data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
                guard expected.count == actual.count else { throw TTSError.invalidRequest("Hidden fixture length mismatch") }
                let error = sqrt(zip(actual,expected).reduce(0.0) { $0 + pow(Double($1.0-$1.1),2) } / expected.reduce(0.0) { $0+pow(Double($1),2) })
                try writeJSON(["relative_rms":error], to:root.appending(path:"hidden-check.json"))
                guard error.isFinite, error < 0.01 else { throw MOSSError.numericalFailure }
                print("Native language relative RMS: \(error)"); fflush(stdout)
                if args.contains("--validate-only") { return }
            }
            if args.contains("--verify-batch") {
                let error = try await runtime.raggedBatchError(promptTokens: processor.promptTokens(text: text))
                try writeJSON(["relative_rms":error], to:root.appending(path:"ragged-check.json"))
                guard error.isFinite, error < 0.01 else { throw MOSSError.numericalFailure }
                print("Ragged batch relative RMS: \(error)"); fflush(stdout)
            }
            let progress: @Sendable (MOSSProgress) -> Void = { value in
                print("\(value.stage.rawValue): \(value.completedUnits) complete, \(value.pendingUnits) pending, \(value.activeLanes) lanes, position \(value.generatedPositions)")
                fflush(stdout)
            }
            if args.contains("--verify-buffer-control"), !args.contains("--incremental") {
                throw TTSError.invalidRequest("Buffer-control verification requires --incremental")
            }
            let chunkFiles = args.contains("--chunk-files")
            let receiver: @Sendable (MOSSAudioChunk) async throws -> Void = { chunk in
                if chunkFiles {
                    let name = "chunk-" + chunk.order.map { String(format: "%04d", $0) }.joined(separator: "-") + ".wav"
                    try writeWave(chunk.audio.pcm, to: root.appending(path: name))
                }
                print("Audio ready: \(chunk.order), \(chunk.audio.audioSeconds)s"); fflush(stdout)
            }
            let statistics: MOSSSynthesisStatistics
            let memoryBefore = memory()
            let streamEvents = Mutex<[[String: Double]]>([])
            let bufferEvents = Mutex<[BufferEvent]>([])
            let playbackBuffer = try args.contains("--verify-buffer-control")
                ? TTSPlaybackBuffer(lowWaterSeconds: 5, highWaterSeconds: 20) : nil
            let bufferStart = ProcessInfo.processInfo.systemUptime
            let observer: Task<Void, Never>? = playbackBuffer.map { buffer in
                Task {
                    for await status in await buffer.updates() {
                        bufferEvents.withLock { $0.append(BufferEvent(seconds: ProcessInfo.processInfo.systemUptime-bufferStart,
                            state: String(describing: status.state), playbackSeconds: status.playbackSeconds,
                            bufferedThroughSeconds: status.bufferedRange.upperBound,
                            completedThroughSeconds: status.completedThroughSeconds)) }
                        if status.state == .waitingForPlayback {
                            // Diagnostic consumer: prove suspension, then simulate
                            // playback moving forward. This is not a power test.
                            do {
                                try await Task.sleep(for: .milliseconds(250))
                                try await buffer.updatePlaybackPosition(seconds: max(0, status.bufferedRange.upperBound-5))
                            } catch { break }
                        }
                    }
                }
            }
            defer { observer?.cancel() }
            try await playbackBuffer?.attach()
            if args.contains("--incremental") {
                let streamFile = Mutex<AVAudioFile?>(nil)
                let start = ProcessInfo.processInfo.systemUptime
                statistics = try await runtime.synthesizeAudioStream(texts: texts,
                    seed: UInt64(option("--seed") ?? "42") ?? 42,
                    options: MOSSStreamingOptions(
                        codeFramesPerBlock: Int(option("--stream-frames") ?? "16") ?? 16,
                        retainedAudioSeconds: Double(option("--stream-buffer-seconds") ?? "8") ?? 8),
                    playbackBuffer: playbackBuffer,
                    progress: progress) { packet in
                        let audio = packet.audio
                        streamEvents.withLock { $0.append(["seconds":ProcessInfo.processInfo.systemUptime-start,
                                                           "audio_seconds":audio.audioSeconds]) }
                        try streamFile.withLock { file in
                            let format = AVAudioFormat(standardFormatWithSampleRate: 24000, channels: 1)!
                            if file == nil { file = try AVAudioFile(forWriting: root.appending(path: "incremental.wav"), settings: format.settings) }
                            let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(audio.pcm.count))!
                            buffer.frameLength = buffer.frameCapacity
                            audio.pcm.withUnsafeBufferPointer { buffer.floatChannelData![0].update(from: $0.baseAddress!, count: $0.count) }
                            try file!.write(from: buffer)
                        }
                        await playbackBuffer?.receivedAudio(seconds: audio.audioSeconds)
                        print("PCM ready: \(audio.audioSeconds)s"); fflush(stdout)
                    }
            } else if chunkFiles {
                statistics = try await runtime.synthesizeStreaming(texts: texts, seed: UInt64(option("--seed") ?? "42") ?? 42,
                    delivery: delivery, progress: progress, audioChunk: receiver)
            } else {
                guard playbackBuffer == nil else { throw TTSError.invalidRequest("Buffer-control verification requires --incremental or --chunk-files") }
                let result = try await runtime.synthesize(texts: texts, seed: UInt64(option("--seed") ?? "42") ?? 42,
                    delivery: delivery, progress: progress, audioChunk: receiver)
                try writeWave(result.audio.pcm, to: root.appending(path: "generated.wav"))
                statistics = result.statistics
            }
            await playbackBuffer?.finish()
            await observer?.value
            let encoder = JSONEncoder()
            let units = try JSONSerialization.jsonObject(with: encoder.encode(statistics.units))
            let batches = try JSONSerialization.jsonObject(with: encoder.encode(statistics.batches))
            let decode = try JSONSerialization.jsonObject(with: encoder.encode(statistics.decode))
            let phases = try JSONSerialization.jsonObject(with: encoder.encode(statistics.phases))
            let buffered = try JSONSerialization.jsonObject(with: encoder.encode(bufferEvents.withLock { $0 }))
            let audioSeconds = statistics.units.reduce(0) { $0+$1.audioSeconds }
            var report: [String:Any] = ["runtime":"native Swift MLX language + Core AI ANE codec", "preparation_seconds":preparation,
                "synthesis_seconds":statistics.synthesisSeconds,"audio_seconds":audioSeconds,
                "rtfx":audioSeconds/statistics.synthesisSeconds,"batch_size":batchSize,
                "first_audio_seconds":statistics.firstAudioSeconds ?? 0,"decode":decode,"phases":phases,
                "codec_residency":codecResidency.rawValue,"weight_residency":weightResidency.rawValue,
                "rendering_policy":renderingPolicy.rawValue,
                "incremental":args.contains("--incremental"),"stream_events":streamEvents.withLock { $0 },
                "buffer_events":buffered,
                "delivery":delivery.rawValue,"chunk_files":chunkFiles,"units":units,"batches":batches,
                "peak_memory":peaks.withLock{$0},"memory_before":memoryBefore,"memory_after":memory(),
                "maximum_generated_positions":budget.maximumGeneratedPositions,"target_speech_seconds":budget.targetSpeechSeconds]
            let mappedFile = URL(filePath: model).appending(path: "weights.bin")
            if let size = try? mappedFile.resourceValues(forKeys: [.fileSizeKey]).fileSize {
                report["language_weight_storage"] = "read-only shared file mappings"
                report["mapped_weight_file_bytes"] = size
                report["memory_accounting_note"] = "Task footprint excludes clean mapped weight pages. Neither task footprint nor MLX logical allocation size alone measures total resident model memory."
            } else {
                report["language_weight_storage"] = "copied MLX buffers"
            }
            try writeJSON(report, to: root.appending(path: "result.json"))
            print("\(audioSeconds)s audio in \(statistics.synthesisSeconds)s: \(audioSeconds/statistics.synthesisSeconds)x")
            try await runtime.unload()
        } catch { FileHandle.standardError.write(Data("\(error)\n".utf8)); exit(1) }
    }
    static func writeJSON(_ value: Any, to url: URL) throws {
        try JSONSerialization.data(withJSONObject: value, options: [.prettyPrinted,.sortedKeys]).write(to: url)
    }
    static func writeWave(_ pcm: [Float], to url: URL) throws {
        let format = AVAudioFormat(standardFormatWithSampleRate: 24000, channels: 1)!
        let file = try AVAudioFile(forWriting: url, settings: format.settings)
        let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(pcm.count))!
        buffer.frameLength = buffer.frameCapacity
        pcm.withUnsafeBufferPointer { buffer.floatChannelData![0].update(from: $0.baseAddress!, count: $0.count) }
        try file.write(from: buffer)
    }
    static func memory() -> [String:UInt64] {
        var info = task_vm_info_data_t(), count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size/MemoryLayout<integer_t>.size)
        let status = withUnsafeMutablePointer(to: &info) { $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        } }
        guard status == KERN_SUCCESS else { return [:] }
        let neural = UInt64(max(0, info.ledger_tag_neural_nofootprint_total))
        var result = MOSSSynthesizer.gpuMemory.merging(["resident_bytes":info.resident_size,"physical_footprint_bytes":info.phys_footprint,"neural_nofootprint_bytes":neural,
                "accounted_footprint_bytes":info.phys_footprint+neural]) { _, current in current }
        var vm = vm_statistics64_data_t()
        var vmCount = mach_msg_type_number_t(MemoryLayout<vm_statistics64_data_t>.size/MemoryLayout<integer_t>.size)
        let vmStatus = withUnsafeMutablePointer(to: &vm) { $0.withMemoryRebound(to: integer_t.self, capacity: Int(vmCount)) {
            host_statistics64(mach_host_self(), host_flavor_t(HOST_VM_INFO64), $0, &vmCount)
        } }
        if vmStatus == KERN_SUCCESS {
            let page = UInt64(max(1, sysconf(_SC_PAGESIZE)))
            result["system_swapin_bytes"] = vm.swapins * page
            result["system_swapout_bytes"] = vm.swapouts * page
            result["system_compressed_bytes"] = vm.compressions * page
            result["system_decompressed_bytes"] = vm.decompressions * page
            result["system_compressor_resident_bytes"] = UInt64(vm.compressor_page_count) * page
        }
        result["thermal_state"] = UInt64(ProcessInfo.processInfo.thermalState.rawValue)
        return result
    }
    /// Count cached backing pages without reading the weight data. This is
    /// separate from task footprint, which excludes clean file-backed pages.
    static func fileResidentBytes(_ url: URL) throws -> UInt64 {
        let fd = open(url.path, O_RDONLY)
        guard fd >= 0 else { throw CocoaError(.fileReadNoSuchFile) }
        defer { close(fd) }
        var status = stat()
        guard fstat(fd, &status) == 0, let length = Int(exactly: status.st_size), length > 0 else {
            throw CocoaError(.fileReadCorruptFile)
        }
        guard let pointer = mmap(nil, length, PROT_READ, MAP_PRIVATE, fd, 0), pointer != MAP_FAILED else {
            throw CocoaError(.fileReadUnknown)
        }
        defer { munmap(pointer, length) }
        let page = Int(sysconf(_SC_PAGESIZE))
        var flags = [Int8](repeating: 0, count: (length+page-1)/page)
        guard mincore(pointer, length, &flags) == 0 else { throw CocoaError(.fileReadUnknown) }
        return UInt64(flags.reduce(0) { $0 + (($1 & 1) != 0 ? page : 0) })
    }
}
