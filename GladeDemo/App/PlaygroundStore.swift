import Foundation
import Glade
import GladeTools
import Observation
import SwiftModelHub

struct ASRTimingResult: Identifiable, Codable {
    let id, name: String
    let words: [STTWordTiming]
    let seconds: Double?
}

enum InitialModelDownload: Equatable {
    case bundle, language(String), chooseLanguage

    static func selection(catalog: ModelLanguageDownloads?, userLanguage: String) -> Self {
        guard let catalog else { return .bundle }
        if catalog.languages.count == 1 { return .language(catalog.languages[0].id) }
        let normalized = userLanguage.replacingOccurrences(of:"_",with:"-").lowercased()
        if let exact = catalog.languages.first(where: { $0.id.lowercased() == normalized }) {
            return .language(exact.id)
        }
        let locale = Locale(identifier:userLanguage)
        let code = locale.language.languageCode?.identifier
        let matches = catalog.languages.filter {
            Locale(identifier:$0.id).language.languageCode?.identifier == code
        }
        guard let first = matches.first else { return .chooseLanguage }
        if let region = locale.region?.identifier,
           let regional = matches.first(where:{ Locale(identifier:$0.id).region?.identifier == region }) {
            return .language(regional.id)
        }
        return .language(matches.first(where:{ $0.id == catalog.defaultLanguage })?.id ?? first.id)
    }
}

struct DemoASRServices: Sendable {
    var transcribe: @Sendable (URL, URL, ASROptions,
        @escaping @Sendable (String, Double?) async -> Void,
        @escaping @Sendable (STTTranscriptSegment) async throws -> Void) async throws -> ASRResult
    var align: @Sendable (URL, URL, [STTTranscriptSegment], String,
        @escaping @Sendable (Double) async -> Void) async throws -> [STTWordTiming]
    static let live = DemoASRServices(
        transcribe: { try await ASRRuntime.transcribe(directory:$0,file:$1,options:$2,progress:$3,receive:$4) },
        align: { try await AudioAnalysis.align(directory:$0,file:$1,segments:$2,language:$3,progress:$4) })
}

@MainActor @Observable final class PlaygroundStore {
    enum Tab: Hashable { case asr, tts, settings }
    var tab: Tab = .asr
    var asrModelID = "cohere"
    var ttsModelID = "kokoro"
    var installed = Set<String>()
    var transfers: [String: TransferProgress] = [:]
    var downloading = Set<String>()
    var languageModel: ToolModel?
    var modelErrors: [String: String] = [:]
    var updates = Set<String>()
    var placements: [String: [ComponentPlacement]] = [:]
    var checkingUpdates = false
    var busy = false
    var status = ""
    var fraction: Double?
    var error: String?
    var asrFile: URL?
    var asrResult: ASRResult?
    var transcript = ""
    var asrLanguage = "en"
    var timingResults: [ASRTimingResult] = []
    var selectedTimingID = ""
    var timingErrors: [String: String] = [:]
    var useVAD = false
    var useDiarization = false
    var lowLatency = true
    var decoding: ParakeetDecodingMode = .tdt
    var speakerRegions: [AudioRegion] = []
    var speechRegions: [AudioRegion] = []
    var ttsText = "Sunlight pours through the trees. A gentle breeze moves across the clearing. Welcome to Glade."
    var ttsVoice = "af_heart"
    var ttsLanguage = "English"
    var ttsSpeed: Double = 1
    var streaming = true
    var memory: SynthesisMemory = .phased
    var batchSize = 1
    var alignTTS = false
    var ttsFile: URL?
    var ttsMetrics: TTSRunMetrics?
    var ttsWords: [TTSWordTimingUpdate] = []
    var bufferStatus: TTSBufferStatus?
    var benchmarks: [BenchmarkMeasurement] = []
    var recorder = MicrophoneRecorder()
    var asrPlayer = AudioPlayer()
    var ttsPlayer = AudioPlayer()
    let models: GladeModelStore
    @ObservationIgnored private let files: HuggingFaceModelAssetManager
    let outputs: URL
    @ObservationIgnored private var operation: Task<Void,Never>?
    @ObservationIgnored private var downloadTasks: [String: Task<Void,Never>] = [:]
    @ObservationIgnored private var bufferObserver: Task<Void,Never>?
    @ObservationIgnored private var revision = 0
    @ObservationIgnored private let asrServices: DemoASRServices
    private let historyURL: URL

    init(root: URL = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appending(path: "GladeDemo"),
         asrServices: DemoASRServices = .live) {
        self.asrServices = asrServices
        models = GladeModelStore(root: root.appending(path: "Models")); outputs = root.appending(path: "Outputs")
        files = HuggingFaceModelAssetManager(applicationSupportDirectory: root)
        historyURL = root.appending(path: "benchmarks.json")
        benchmarks = (try? JSONDecoder().decode([BenchmarkMeasurement].self, from: Data(contentsOf: historyURL))) ?? []
        try? FileManager.default.createDirectory(at: outputs, withIntermediateDirectories: true)
    }
    var asrModel: ToolModel { GladeModelCatalog.models.first { $0.id == asrModelID }! }
    var ttsModel: ToolModel { GladeModelCatalog.models.first { $0.id == ttsModelID }! }
    var availableASR: [ToolModel] { GladeModelCatalog.models.filter { $0.supportsRecorder && installed.contains($0.id) } }
    var availableTTS: [ToolModel] { GladeModelCatalog.models.filter { $0.task == .tts && installed.contains($0.id) } }
    var recorderHeading: String {
        if busy { return asrFile != nil ? "Recorded audio" : "Recording unavailable" }
        return installed.contains(asrModelID) ? "Ready to record" : "Speech model required"
    }
    var recorderDetail: String {
        if busy { return status }
        if !installed.contains(asrModelID) { return "Download a speech model in Settings" }
        return asrModel.task == .liveASR ? "Live text appears as you speak" : "Transcription begins when you stop"
    }
    var selectedTimingResult: ASRTimingResult? { timingResults.first { $0.id == selectedTimingID } }
    var usesNativeChunking: Bool {
        guard asrModel.family == .parakeet else { return false }
        let directory = models.directory(for:asrModel)
        let metadata = (try? Data(contentsOf:directory.appending(path:"metadata.json"))).flatMap { try? JSONSerialization.jsonObject(with:$0) as? [String:Any] }
        let policy = (try? Data(contentsOf:directory.appending(path:"runtime.json"))).flatMap { try? JSONSerialization.jsonObject(with:$0) as? [String:Any] }
        return policy?["chunk_policy"] as? String == "phonon"
            || (metadata?["vad"] is [String:Any] && policy?["chunk_policy"] as? String != "fixed")
    }
    var canUseSileroPlanning: Bool { asrModel.task != .liveASR && !usesNativeChunking }
    var ttsCapacity: Int {
        if [.moss,.mossLocal].contains(ttsModel.family) { return 8 }
        if ttsModel.family == .kokoro { return (try? KokoroModelBundle(directory: models.directory(for: ttsModel)).vocoderBatchCapacity) ?? 1 }
        return 1
    }
    var voices: [String] {
        (try? TTSRuntime.voices(at: models.directory(for: ttsModel))) ?? (ttsModel.family == .moss ? ExampleVoices.all.map(\.id) : [])
    }
    var synthesisLanguages: [TTSRuntime.Language] {
        (try? TTSRuntime.languages(at:models.directory(for:ttsModel))) ?? []
    }
    var synthesisLanguage: String {
        synthesisLanguages.first(where:{ $0.voices.contains(ttsVoice) })?.id ?? "en"
    }
    var languageVoices: [String] {
        synthesisLanguages.first(where:{ $0.id == synthesisLanguage })?.voices ?? voices
    }
    func selectSynthesisLanguage(_ identifier: String) {
        if let voice = synthesisLanguages.first(where:{ $0.id == identifier })?.voices.first { ttsVoice = voice }
        if !identifier.hasPrefix("en") { alignTTS = false }
    }
    func refresh() async { installed = await models.installed(); reconcileModelSelections() }
    func reconcileModelSelections() {
        guard !busy else { return }
        if !installed.contains("silero") { useVAD = false }
        if !installed.contains("diarizer-quality") { useDiarization = false }
        if !installed.contains("mfa") { alignTTS = false }
        if !installed.contains(asrModelID), let first = availableASR.first { asrModelID = first.id; changeASRModel() }
        if !installed.contains(ttsModelID), let first = availableTTS.first { ttsModelID = first.id; changeTTSModel() }
        if installed.contains(ttsModelID) {
            let availableVoices = voices
            if !availableVoices.isEmpty, !availableVoices.contains(ttsVoice) { changeTTSModel() }
        }
    }
    func changeASRModel() {
        if !canUseSileroPlanning { useVAD = false }
        if ![.hybrid,.hybridCoreML].contains(asrModel.family) { decoding = .tdt }
    }
    func changeTTSModel() { batchSize = min(batchSize,ttsCapacity); ttsVoice = voices.contains("af_heart") ? "af_heart" : voices.first ?? ""; ttsSpeed = 1; ttsLanguage = "English" }
    func voiceName(_ id: String) -> String {
        if let voice = ExampleVoices.all.first(where: { $0.id == id }) { return voice.name }
        if ttsModel.family == .kokoro { return id.split(separator: "_").dropFirst().joined(separator: " ").capitalized }
        if ttsModel.family == .pocket { return id.capitalized }
        switch id { case "af_heart": return "Heart"; default: return id }
    }
    func download(_ model: ToolModel, languages: Set<String>? = nil) {
        guard downloadTasks[model.id] == nil else { return }
        modelErrors[model.id] = nil
        downloading.insert(model.id)
        downloadTasks[model.id] = Task {
            defer {
                transfers[model.id] = nil; downloadTasks[model.id] = nil
                downloading.remove(model.id)
            }
            do {
                var selection = languages
                if selection == nil && !installed.contains(model.id) {
                    let catalog = try await models.languageCatalog(model)
                    try Task.checkCancellation()
                    let userLanguage = Locale.preferredLanguages.first ?? Locale.autoupdatingCurrent.identifier
                    switch InitialModelDownload.selection(catalog:catalog,userLanguage:userLanguage) {
                    case .bundle: break
                    case .language(let id): selection = [id]
                    case .chooseLanguage: languageModel = model; return
                    }
                }
                try await models.download(model, languages:selection) { [self] progress in self.transfers[model.id] = progress }
                updates.remove(model.id); placements[model.id] = nil; await refresh()
            } catch { if !(error is CancellationError) { modelErrors[model.id] = Self.detail(error) } }
        }
    }
    func removeLanguage(_ language: String, from model: ToolModel) async {
        guard !busy, downloadTasks[model.id] == nil else { return }
        do { try await models.removeLanguage(language, from:model); placements[model.id] = nil; await refresh() }
        catch { modelErrors[model.id] = Self.detail(error) }
    }
    func cancelDownload(_ model: ToolModel) { downloadTasks[model.id]?.cancel() }
    func delete(_ model: ToolModel) {
        guard !busy, downloadTasks[model.id] == nil else { return }
        Task { do { try await models.delete(model); placements[model.id] = nil; await refresh() } catch { modelErrors[model.id] = Self.detail(error) } }
    }
    func checkUpdates() async {
        guard !checkingUpdates else { return }; checkingUpdates = true; defer { checkingUpdates = false }
        for model in GladeModelCatalog.models where installed.contains(model.id) {
            do { if try await models.checkUpdate(model) { updates.insert(model.id) } else { updates.remove(model.id) } }
            catch { modelErrors[model.id] = Self.detail(error) }
        }
    }
    func clearCache(_ model: ToolModel) {
        guard !busy else { return }
        placements[model.id] = nil
        run("Clearing model preparation cache") { [models] in
            let directory = models.directory(for: model)
            #if canImport(CoreAI)
                try STTModelCache.deleteEntries(in: directory)
            #endif
        }
    }
    func prepare(_ model: ToolModel) {
        run("Preparing \(model.name)") {
            self.placements[model.id] = try await ModelPreparation.prepare(directory:self.models.directory(for:model))
        }
    }
    func run(_ label: String, work: @escaping @MainActor () async throws -> Void) {
        guard !busy else { return }
        revision += 1; let current = revision
        busy = true; error = nil; status = label; fraction = nil
        PlatformServices.keepAwake(true)
        operation = Task {
            do { try await work() }
            catch { if !(error is CancellationError) { self.error = Self.detail(error) } }
            guard current == revision else { return }
            busy = false; status = ""; fraction = nil; operation = nil
            reconcileModelSelections()
            PlatformServices.keepAwake(false)
        }
    }
    func cancel() {
        if recorder.isRecording { try? recorder.stop() }
        operation?.cancel(); ttsPlayer.stop(); bufferObserver?.cancel()
        status = "Cancelling"
    }
    func importedAudio(_ url: URL) {
        run("Opening audio") {
            let copied = try await Self.copyImport(url, into: self.outputs)
            self.asrFile = copied; self.clearASRResults()
            try self.asrPlayer.load(copied)
        }
    }
    func importedText(_ url: URL) {
        run("Opening text") { self.ttsText = try await Task.detached { () throws -> String in
            let access = url.startAccessingSecurityScopedResource(); defer { if access { url.stopAccessingSecurityScopedResource() } }
            return try ToolText.load(url)
        }.value }
    }
    nonisolated static func copyImport(_ url: URL, into directory: URL) async throws -> URL {
        try await Task.detached {
            let access = url.startAccessingSecurityScopedResource(); defer { if access { url.stopAccessingSecurityScopedResource() } }
            let destination = directory.appending(path: "input-\(UUID().uuidString).\(url.pathExtension)")
            try FileManager.default.copyItem(at: url, to: destination); return destination
        }.value
    }
    private func recognitionOptions() throws -> ASROptions {
        var options = ASROptions(); options.language = asrLanguage; options.decoding = decoding
        options.wordTimings = asrModel.task == .liveASR ? .requested : .notRequested
        options.lowLatencyPreview = lowLatency
        if useVAD && canUseSileroPlanning {
            let model = try GladeModelCatalog.model("silero")
            guard installed.contains(model.id) else { throw ToolError.invalid("Download Silero VAD in Settings") }
            options.vadDirectory = models.directory(for: model)
        }
        return options
    }
    func transcribe() {
        guard !busy, let file = asrFile else { return }
        let model = asrModel
        guard installed.contains(model.id) else { download(model); return }
        run("Preparing transcription") { try await self.recognize(file: file, model: model) }
    }
    private func recognize(file: URL, model: ToolModel) async throws {
        let options = try recognitionOptions()
        clearASRResults()
        asrResult = try await asrServices.transcribe(models.directory(for: model), file, options,
            { [self] label,fraction in await self.progress(label,fraction) }) { [self] segment in
                await self.appendTranscript(segment.text)
            }
        try await compareWordTimings(file:file,language:options.language)
        try await analyze(file)
    }
    private func clearASRResults() {
        transcript = ""; asrResult = nil; speakerRegions = []; speechRegions = []
        timingResults = []; selectedTimingID = ""; timingErrors = [:]
    }
    private func compareWordTimings(file:URL,language:String) async throws {
        guard let result = asrResult else { return }
        let native = result.segments.flatMap { segment in
            (segment.wordTimings ?? []).map { STTWordTiming(text:$0.text,
                startSeconds:$0.startSeconds+segment.startSeconds,endSeconds:$0.endSeconds+segment.startSeconds) }
        }
        if !native.isEmpty { timingResults.append(.init(id:"native",name:"Native",words:native,seconds:nil)); selectedTimingID = "native" }
        guard !result.text.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty else { return }
        let aligners = GladeModelCatalog.models.filter { $0.task == .alignment && installed.contains($0.id) }
        for model in aligners {
            try Task.checkCancellation()
            progress("Preparing \(model.name)")
            let start = ProcessInfo.processInfo.systemUptime
            do {
                let words = try await asrServices.align(models.directory(for:model),file,result.segments,language) { [self] fraction in
                    await self.progress("Aligning words · \(model.name)",fraction)
                }
                guard !words.isEmpty else { throw ToolError.invalid("The aligner returned no word timings") }
                timingResults.append(.init(id:model.id,name:model.name,words:words,seconds:ProcessInfo.processInfo.systemUptime-start))
                if selectedTimingID.isEmpty { selectedTimingID = model.id }
            } catch {
                if error is CancellationError { throw error }
                try Task.checkCancellation()
                timingErrors[model.name] = Self.detail(error)
            }
        }
    }
    private func appendTranscript(_ text: String) { transcript += (transcript.isEmpty ? "" : " ")+text }
    func progress(_ label: String, _ fraction: Double? = nil) { status = label; self.fraction = fraction }
    private func analyze(_ file: URL) async throws {
        if useDiarization {
            let model = try GladeModelCatalog.model("diarizer-quality")
            guard installed.contains(model.id) else { throw ToolError.invalid("Download Nemotron Diarization Quality in Settings") }
            speakerRegions = try await AudioAnalysis.diarize(directory: models.directory(for: model), file: file) { [self] fraction in
                await self.progress(fraction == nil ? "Loading speaker detection" : "Detecting speakers",fraction)
            }
        }
        if useVAD && canUseSileroPlanning { progress("Detecting speech"); speechRegions = try await AudioAnalysis.speech(directory: models.directory(for: GladeModelCatalog.model("silero")), file: file) }
    }
    func startRecording() {
        let model = asrModel
        guard installed.contains(model.id) else { download(model); return }
        asrPlayer.stop()
        run("Starting microphone") {
            self.clearASRResults(); self.asrFile = nil
            try await self.recorder.start(in: self.outputs)
            do {
                if model.task == .liveASR {
                    #if canImport(CoreAI)
                    let preparationStart = ProcessInfo.processInfo.systemUptime
                    let live = try NemotronLiveTranscriber(bundle: NemotronModelBundle(directory: self.models.directory(for: model)), language: self.asrLanguage, wordTimings: .requested, lowLatencyPreview: self.lowLatency)
                    do {
                        self.progress("Preparing live transcription")
                        try await live.prepare()
                        let preparation = ProcessInfo.processInfo.systemUptime-preparationStart
                        var activeSeconds = 0.0
                        var processedSamples = 0
                        let reader = try RawPCMReader(url: self.recorder.rawURL!)
                        while true {
                            try Task.checkCancellation()
                            let pcm = try await reader.read()
                            if pcm.isEmpty {
                                if !self.recorder.isRecording { break }
                                try await Task.sleep(for: .milliseconds(80)); continue
                            }
                            let catchingUp = !self.recorder.isRecording || self.recorder.seconds-Double(processedSamples)/16000 > 2.24
                            self.progress(catchingUp ? "Catching up" : "Recording")
                            let begin = ProcessInfo.processInfo.systemUptime
                            let update = try await live.process(pcm: pcm, policy: catchingUp ? .catchUp : .live)
                            processedSamples += pcm.count
                            activeSeconds += ProcessInfo.processInfo.systemUptime-begin
                            self.transcript = update.text
                        }
                        let begin = ProcessInfo.processInfo.systemUptime
                        let final = try await live.finish()
                        activeSeconds += ProcessInfo.processInfo.systemUptime-begin
                        self.transcript = final.text
                        self.asrResult = ASRResult(segments:[STTTranscriptSegment(text:final.text,startSample:0,sampleCount:final.samplesReceived,
                            tokenIDs:final.tokenIDs,wordTimings:final.wordTimings)],audioSeconds:Double(final.samplesReceived)/16000,
                            preparationSeconds:preparation,inferenceSeconds:activeSeconds)
                        try await live.unload()
                    } catch { try? await live.unload(); throw error }
                    #else
                    throw GraniteError.unsupportedPlatform
                    #endif
                } else {
                    self.progress("Recording")
                    while self.recorder.isRecording { try Task.checkCancellation(); try await Task.sleep(for: .milliseconds(80)) }
                }
                let file = self.outputs.appending(path: "recording-\(UUID().uuidString).wav")
                try await self.recorder.export(to: file); self.asrFile = file; try self.asrPlayer.load(file)
                if model.task == .asr { try await self.recognize(file: file, model: model) }
                else { try await self.compareWordTimings(file:file,language:self.asrLanguage); try await self.analyze(file) }
            } catch {
                try? self.recorder.stop()
                // Keep captured audio even when preparation, inference or cancellation fails.
                let file = self.outputs.appending(path: "recording-\(UUID().uuidString).wav")
                let recovery = Task.detached { [recorder = self.recorder] in try await recorder.export(to: file) }
                if (try? await recovery.value) != nil { self.asrFile = file; try? self.asrPlayer.load(file) }
                throw error
            }
        }
    }
    func stopRecording() { do { try recorder.stop(); progress("Finishing recording") } catch { self.error = Self.detail(error) } }
    private func synthesisOptions() -> SynthesisOptions {
        var options = SynthesisOptions(); options.voice = ttsVoice.isEmpty ? nil : ttsVoice
        options.language = [.moss,.mossLocal].contains(ttsModel.family) ? ttsLanguage : nil; options.speed = Float(ttsSpeed); options.batchSize = batchSize; options.memory = memory
        if alignTTS, installed.contains("mfa") { options.mfaDirectory = models.directory(for: GladeModelCatalog.models.first { $0.id == "mfa" }!) }
        return options
    }
    func synthesize() {
        let model = ttsModel
        guard installed.contains(model.id) else { download(model); return }
        let texts = ToolText.paragraphs(ttsText), configuration = synthesisOptions(), streaming = streaming
        run("Preparing synthesis") {
            self.ttsPlayer.stop(); self.ttsFile = nil; self.ttsMetrics = nil; self.ttsWords = []; self.bufferStatus = nil
            let file = self.outputs.appending(path: "speech-\(UUID().uuidString).wav"), writer = try AudioOutput(url: file)
            let buffer = streaming ? TTSPlaybackBuffer(adaptive:.standard) : nil
            if let buffer {
                try self.ttsPlayer.beginStream(buffer: buffer)
                let updates = await buffer.updates()
                self.bufferObserver = Task {
                    for await value in updates { self.bufferStatus = value; self.ttsPlayer.updateBufferStatus(value) }
                }
            }
            do {
                self.ttsMetrics = try await TTSRuntime.synthesize(directory: self.models.directory(for: model), texts: texts, options: configuration,
                    streaming: streaming, buffer: buffer, progress: { [self] label in await self.progress(label) },
                    wordTimings: { [self] update in await self.appendWords(update) }) { [self] audio in
                        try await writer.append(audio)
                        if streaming { try await self.playPacket(audio) }
                    }
                await writer.finish(); self.ttsFile = file
                if streaming { try self.ttsPlayer.completeStream(file) } else { try self.ttsPlayer.load(file) }
                self.bufferObserver?.cancel(); self.bufferObserver = nil
            } catch {
                await writer.finish(); self.bufferObserver?.cancel(); self.bufferObserver = nil
                if await writer.duration > 0 { self.ttsFile = file; try? self.ttsPlayer.load(file) }
                throw error
            }
        }
    }
    private func playPacket(_ audio: TTSAudio) throws { try ttsPlayer.enqueue(audio) }
    private func appendWords(_ update: TTSWordTimingUpdate) { ttsWords.append(update) }
    func runASRBenchmark(model: ToolModel, file: URL, decoding: ParakeetDecodingMode = .tdt) {
        var options = ASROptions(); options.decoding = decoding
        let configuration = options
        run("ASR benchmark") {
            let name = [.hybrid,.hybridCoreML].contains(model.family) ? "\(model.name) · \(decoding.rawValue.uppercased())" : model.name
            let result = try await GladeBenchmarks.asr(model: name, directory: self.models.directory(for: model), file: file, options: configuration,
                progress: { [self] label in await self.progress(label) })
            self.saveBenchmark(result)
        }
    }
    func fetchBenchmarkAudio(receive: @escaping @MainActor (URL) -> Void) {
        run("Downloading benchmark audio") {
            let destination = self.outputs.appending(path: "moon-\(UUID().uuidString).wav")
            try await self.files.downloadFile(from: URL(string:"https://raw.githubusercontent.com/coder543/stt-bench-matrix/main/samples/jfk_rice_16k.wav")!, to: destination) { [self] update in
                self.fraction = update.fraction
            }
            receive(destination)
        }
    }
    func runTTSBenchmark(model: ToolModel, text: String, batches: [Int], policies: [SynthesisMemory], modes: [BenchmarkSynthesisMode]) {
        var options = synthesisOptions(); options.batchSize = 1
        if model.id != ttsModelID {
            let choices = (try? TTSRuntime.voices(at: models.directory(for:model))) ?? []
            options.voice = choices.contains("af_heart") ? "af_heart" : choices.first
            options.speed = 1; options.language = nil
        }
        run("TTS benchmark") {
            _ = try await GladeBenchmarks.tts(model: model.name, directory: self.models.directory(for: model), texts: ToolText.paragraphs(text), options: options,
                batches: batches, policies: policies, modes: modes, progress: { [self] label in await self.progress(label) },
                receive: { [self] result in await self.saveBenchmark(result) })
        }
    }
    func saveBenchmark(_ measurement: BenchmarkMeasurement) {
        benchmarks.insert(measurement,at:0); persistBenchmarks()
    }
    func removeBenchmarks() { benchmarks = []; persistBenchmarks() }
    private func persistBenchmarks() { try? JSONEncoder().encode(benchmarks).write(to: historyURL,options:.atomic) }
    func exportTranscript() throws -> URL {
        let file = outputs.appending(path: "transcript-\(UUID().uuidString).txt")
        try transcript.write(to: file, atomically: true, encoding: .utf8); return file
    }
    func exportJSON() throws -> URL {
        let encoder = JSONEncoder(); encoder.outputFormatting = [.prettyPrinted,.sortedKeys]
        let file = outputs.appending(path: "result-\(UUID().uuidString).json")
        if let asrResult {
            struct Export: Encodable {
                let recognition: ASRResult
                let wordTimingResults: [ASRTimingResult]
                let selectedWordTimings: String
                let alignmentErrors: [String:String]
            }
            try encoder.encode(Export(recognition:asrResult,wordTimingResults:timingResults,
                selectedWordTimings:selectedTimingID,alignmentErrors:timingErrors)).write(to:file)
        } else { try encoder.encode(speakerRegions).write(to: file) }
        return file
    }
    func benchmarkJSON() -> String { (try? String(data: JSONEncoder().encode(benchmarks), encoding: .utf8)) ?? "[]" }
    nonisolated static func detail(_ error: any Error) -> String {
        let ns = error as NSError
        return error.localizedDescription + "\n\(ns.domain) (\(ns.code))\n" + String(reflecting: error)
    }
}
