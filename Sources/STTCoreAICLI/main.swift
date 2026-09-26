import Darwin
import Foundation
import STTCoreAI

@main struct STTCoreAICLI {
    static let usage = """
    Usage: sttcoreai --model BUNDLE [--vad SILERO_BUNDLE]
                    [--compute ane|hybrid|hybrid-attention]
                    [--chunk-seconds 60] [--language en] [--output FILE] [--json] AUDIO_FILE

    Transcribes using Granite 4.1 NAR, Granite 5.0 TurboCTC, Parakeet V2/V3 or Cohere Transcribe and Core AI.
    Default: prefer ANE, chunks bounded by model capacity, transcript on stdout.
    --language sets Cohere's language hint (default en).
    --vad selects boundaries using Silero; all audio is retained.
    --compute hybrid is experimental. JSON output is one segment per line.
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
        let destination: FileHandle
        if let output = options["--output"] {
            // Refuse overwrites, including aliases of the input file.
            let fd = open(output, O_WRONLY | O_CREAT | O_EXCL, 0o644)
            guard fd >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
            destination = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        } else { destination = .standardOutput }
        let asJSON = json
        try await session.transcribe(fileURL: audioURL) { segment in
            let data = asJSON ? try JSONEncoder().encode(segment) : Data(segment.text.utf8)
            try destination.write(contentsOf: data + Data([10]))
        }
    }
}
