import Darwin
import Foundation
import STTCoreAI

@main struct STTCoreAICLI {
    static let usage = """
    Usage: sttcoreai --model BUNDLE [--vad SILERO_BUNDLE]
                    [--compute ane|hybrid|hybrid-attention]
                    [--chunk-seconds 60] [--language en] [--output FILE] [--json] AUDIO_FILE

    Transcribes using Granite, Parakeet, Cohere or Nemotron bundles and Core AI.
    Default: prefer ANE, chunks bounded by model capacity, transcript on stdout.
    --language sets Cohere's language hint (default en).
    --vad selects boundaries using Silero; all audio is retained.
    --compute hybrid is experimental. JSON output is one segment per line.
    Nemotron uses its fixed streaming cadence and persistent state; JSON is one
    final streaming result. Chunk/VAD overrides do not apply to that model.
    Nemotron 3 Diarization requires --json and emits ordered updates containing
    startFrame (10 ms units) and eight speaker probabilities per frame.
    macOS 27+, Apple silicon. First use specializes models for this device.
    """

    static func main() async {
        do { try await run() }
        catch {
            FileHandle.standardError.write(Data(("sttcoreai: \(error.localizedDescription)\n").utf8))
            exit(1)
        }
    }

    static func run() async throws {
        let args = Array(CommandLine.arguments.dropFirst())
        if args.contains("--help") || args.contains("-h") { print(usage); return }
        var options: [String: String] = [:], audio: String?, json = false
        var index = 0
        let flags: Set<String> = ["--model", "--vad", "--compute", "--chunk-seconds", "--output", "--language"]
        while index < args.count {
            let arg = args[index]
            if arg == "--json" { json = true }
            else if flags.contains(arg) {
                index += 1
                guard index < args.count, options[arg] == nil else { throw GraniteError.invalidBundle("missing or repeated \(arg)") }
                options[arg] = args[index]
            } else if !arg.hasPrefix("-"), audio == nil { audio = arg }
            else { throw GraniteError.invalidBundle("unknown argument \(arg)\n\(usage)") }
            index += 1
        }
        guard let model = options["--model"], let audio else { throw GraniteError.invalidBundle(usage) }
        guard let maximum = Double(options["--chunk-seconds"] ?? "300"),
              let compute = GraniteComputePolicy(rawValue: options["--compute"] ?? "ane") else {
            throw GraniteError.invalidBundle("invalid chunk duration or compute policy")
        }
        let audioURL = URL(fileURLWithPath: audio)
        if let output = options["--output"], URL(fileURLWithPath: output).standardizedFileURL == audioURL.standardizedFileURL {
            throw GraniteError.invalidBundle("output must differ from the input audio")
        }
        let directory = URL(fileURLWithPath: model)
        let metadata = try JSONSerialization.jsonObject(with: Data(contentsOf: directory.appendingPathComponent("metadata.json"))) as? [String: Any]
        if metadata?["format"] as? String == "nemotron3-diarization-coreai-v1" {
            #if canImport(CoreAI)
            guard json, compute == .ane, options["--vad"] == nil,
                  options["--chunk-seconds"] == nil, options["--language"] == nil else {
                throw GraniteError.invalidBundle("Diarization requires --json and its bundle's fixed streaming configuration")
            }
            let runtime = try NemotronDiarizer(bundle: NemotronDiarizationModelBundle(directory: directory))
            try await runtime.prepare()
            let destination = try openOutput(options["--output"])
            let encoder = JSONEncoder()
            let reader = try STTAudioFileReader(url: audioURL)
            while let pcm = try reader.read() {
                for update in try await runtime.process(pcm: pcm) {
                    try destination.write(contentsOf: encoder.encode(update) + Data([10]))
                }
            }
            for update in try await runtime.finish() {
                try destination.write(contentsOf: encoder.encode(update) + Data([10]))
            }
            #else
            throw GraniteError.invalidBundle("Diarization requires Core AI on a supported device")
            #endif
            return
        }
        if metadata?["format"] as? String == "nemotron-rnnt-streaming-coreai-v1" {
            #if canImport(CoreAI)
            guard compute == .ane, options["--vad"] == nil, options["--chunk-seconds"] == nil else {
                throw GraniteError.invalidBundle("Nemotron uses its fixed streaming configuration and ANE scheduling")
            }
            let runtime = try NemotronStreamingTranscriber(bundle: NemotronModelBundle(directory: directory),
                language: options["--language"] ?? "auto")
            try await runtime.prepare()
            let reader = try STTAudioFileReader(url: audioURL)
            while let pcm = try reader.read() { _ = try await runtime.process(pcm: pcm) }
            let result = try await runtime.finish()
            let destination = try openOutput(options["--output"])
            let data = json ? try JSONEncoder().encode(result) : Data(result.text.utf8)
            try destination.write(contentsOf: data + Data([10]))
            #else
            throw GraniteError.invalidBundle("Nemotron requires Core AI on a supported device")
            #endif
            return
        }
        let runtime: any GraniteTranscribing
        if metadata?["format"] as? String == "granite-turboctc-coreai-v1" {
            guard compute == .ane else { throw GraniteError.invalidBundle("TurboCTC currently supports ANE scheduling only") }
            runtime = try TurboCTCModelBundle(directory: directory).makeTranscriber()
        } else if metadata?["format"] as? String == "parakeet-tdt-coreai-v1" {
            guard compute == .ane else { throw GraniteError.invalidBundle("Parakeet uses its bundle scheduling profile") }
            runtime = try ParakeetModelBundle(directory: directory).makeTranscriber()
        } else if metadata?["format"] as? String == "cohere-transcribe-coreai-v1" {
            guard compute == .ane else { throw GraniteError.invalidBundle("Cohere uses ANE encoder and decoder scheduling") }
            runtime = try CohereModelBundle(directory: directory).makeTranscriber(language: options["--language"] ?? "en")
        } else {
            runtime = try GraniteModelBundle(directory: directory).makeTranscriber(computePolicy: compute)
        }
        let vad = try options["--vad"].map { try SileroVAD(directory: URL(fileURLWithPath: $0)) }
        let session = try STTRecordingTranscriber(runtime: runtime, vad: vad, maximumChunkSeconds: maximum)
        let destination = try openOutput(options["--output"])
        let asJSON = json
        try await session.transcribe(fileURL: audioURL) { segment in
            let data = asJSON ? try JSONEncoder().encode(segment) : Data(segment.text.utf8)
            try destination.write(contentsOf: data + Data([10]))
        }
    }

    private static func openOutput(_ path: String?) throws -> FileHandle {
        guard let path else { return .standardOutput }
        // Refuse overwrites, including aliases of the input file.
        let fd = open(path, O_WRONLY | O_CREAT | O_EXCL, 0o644)
        guard fd >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        return FileHandle(fileDescriptor: fd, closeOnDealloc: true)
    }
}
