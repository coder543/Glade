import Darwin
import Dispatch
import Foundation
import Glade
import GladeMOSS
import GladeMingTiny
import GladeTools
import MLX

@main struct GladeCLI {
  static let help = """
    Glade — native speech tools for Apple silicon

    glade models list|status|languages|download|update|delete|prepare|info [MODEL_ID] [--store DIR] [--languages en-US,ja]
    glade asr AUDIO --model ID_OR_BUNDLE [--output FILE] [--json]
    glade live AUDIO --model ID_OR_BUNDLE [--realtime] [--quality-only]
    glade tts --model ID_OR_BUNDLE (--text TEXT | --text-file FILE | --texts-json FILE)
              --output AUDIO.wav [--stream] [--memory phased|overlapped]
    glade align AUDIO --model ID_OR_BUNDLE --transcript FILE [--language en]
    glade diarize AUDIO --model ID_OR_BUNDLE [--output JSONL]
    glade vad AUDIO --model ID_OR_BUNDLE [--output JSONL]
    glade benchmark asr AUDIO --model ID_OR_BUNDLE [--runs 3] [--output JSON]
    glade benchmark tts --model ID_OR_BUNDLE --text-file FILE [--batches 1,2,4]
                         [--policies overlapped,phased] [--modes complete,streaming] [--runs 3] [--output JSON]
    glade cache inspect|clear --model ID_OR_BUNDLE
    glade voice encode --model MOSS_BUNDLE --voice-file AUDIO --voice-encoder DIR --output DIR
    glade phonemize --model KOKORO_OR_PARADEE_BUNDLE (--text TEXT | --text-file FILE)

    ASR: --language en|auto, --transcription-style verbatim|clean (Cohere 2), --decoding tdt|ctc, --chunk-seconds N,
         --compute ane|hybrid|hybrid-attention (STT) or cpu (Core ML),
         --qwen-decoder ane|gpu, --encoder-concurrency N,
         --coreml-concurrency N, --coreml-strategy default|fastPrediction,
         --scheduling automatic|interleaved|two-pass, --handoff memory|disk,
         --word-timings notRequested|requested|highQuality, --aligner ID_OR_BUNDLE,
         --vad ID_OR_BUNDLE. Set --word-timings requested for Cohere 2 native timings.
    TTS: --voice NAME, --language English, --speed 1, --seed 42, --phonemes,
         --device automatic|cpu|gpu (Kokoro, Paradee, Pocket, Ming),
         --mfa ID_OR_BUNDLE, --timings-output JSONL, --kv-mib 1024; MOSS: --prefill-size 128, --voice-file AUDIO and
         --voice-codes JSON or --voice-encoder DIR.
         Pocket and Ming accept --voice-file AUDIO directly; Ming also needs
         --voice-transcript TEXT. Ming controls (choose one task):
         --emotion happy|sad|angry|fearful|disgusted|surprised|neutral,
         --dialect cantonese|sichuanese, --voice-description TEXT, --instruction TEXT,
         or delivery attributes: --delivery-speed slow|medium|fast,
         --pitch low|medium|high, --volume low|medium|high.
         Optional speaker conditioning: --zero-speaker or --speaker-embedding JSON.
         Ming Tiny accepts a built-in preset or reference audio with its transcript.
         It also supports --ming-task paralinguistic|podcast.
         Podcast: --voice-references JSON (ordered [{audio, transcript}, ...]).
         Tiny's language model always runs on GPU; --device controls its audio networks.
         Built-in/example voices:
         'glade models voices MODEL_ID_OR_BUNDLE'.
    --store supplies independent model storage. Downloads use latest HF main,
    resolving one verified snapshot. Output files are never overwritten.
    Benchmarks warm up first and save the median measured pass. TTS compares
    identical submissions at each real lane cap, including phased cache reloads.
    All diagnostics go to stderr; transcript/JSON output goes to stdout or FILE.
    """
  static let valueOptions: Set<String> = [
    "--languages", "--model", "--store", "--output", "--language", "--decoding", "--chunk-seconds",
    "--transcription-style", "--word-timings", "--aligner", "--vad", "--transcript", "--text",
    "--text-file", "--texts-json",
    "--voice", "--speed", "--seed", "--memory", "--voice-file", "--voice-encoder",
    "--voice-codes", "--mfa", "--timings-output", "--kv-mib", "--prefill-size", "--runs",
    "--batches", "--policies", "--modes", "--device", "--compute", "--qwen-decoder",
    "--encoder-concurrency", "--coreml-concurrency", "--coreml-strategy", "--scheduling",
    "--handoff", "--voice-transcript", "--instruction", "--voice-description",
    "--emotion", "--dialect", "--delivery-speed", "--pitch", "--volume", "--speaker-embedding",
    "--ming-task", "--voice-references",
  ]
  static let flagOptions: Set<String> = [
    "--json", "--stream", "--realtime", "--quality-only", "--phonemes", "--zero-speaker",
  ]
  static func main() async {
    // CLI policy for MLX's process-wide reusable buffers; live allocations
    // are controlled separately by synthesis admission and phase settings.
    Memory.cacheLimit = 128 * 1024 * 1024
    let operation = Task { try await run(Array(CommandLine.arguments.dropFirst())) }
    signal(SIGINT, SIG_IGN)
    let interrupt = DispatchSource.makeSignalSource(signal: SIGINT, queue: .global())
    interrupt.setEventHandler { @Sendable in operation.cancel() }
    interrupt.resume()
    do {
      try await operation.value
      interrupt.cancel()
      await GladeDiagnostics.flushLogs()
    } catch {
      interrupt.cancel()
      let cancelled = operation.isCancelled || error is CancellationError
      diagnostic(cancelled ? "Cancelled" : error.localizedDescription)
      await GladeDiagnostics.flushLogs()
      exit(cancelled ? 130 : 1)
    }
  }
  static func diagnostic(_ message: String) {
    FileHandle.standardError.write(Data((message + "\n").utf8))
  }
  static func run(_ args: [String]) async throws {
    guard let command = args.first, !["--help", "-h", "help"].contains(command),
      !args.contains("--help")
    else {
      print(help)
      return
    }
    let arguments = try CommandArguments(
      Array(args.dropFirst()), values: valueOptions, flags: flagOptions)
    let root =
      arguments.values["--store"].map { URL(filePath: $0) }
      ?? FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
      .appending(path: "GladeCLI/Models")
    let store = GladeModelStore(root: root)
    switch command {
    case "models": try await models(arguments, store: store)
    case "asr":
      let directory = try await modelDirectory(arguments, store: store)
      let file = try inputFile(arguments)
      let output = try output(arguments, input: file)
      let json = arguments.flags.contains("--json")
      let result = try await ASRRuntime.transcribe(
        directory: directory, file: file, options: try asrOptions(arguments, store: store),
        modelStore: store,
        progress: { message, _ in diagnostic(message) }
      ) { segment in
        try output.write(
          contentsOf: (json ? JSONEncoder().encode(segment) : Data(segment.text.utf8)) + Data([10]))
      }
      diagnostic(
        String(
          format: "%.2f× RTFx · %.3fs inference · %.3fs preparation", result.rtfx,
          result.inferenceSeconds, result.preparationSeconds))
    case "live": try await live(arguments, store: store)
    case "tts": try await tts(arguments, store: store)
    case "align": try await align(arguments, store: store)
    case "diarize", "vad": try await analyze(command, arguments, store: store)
    case "benchmark": try await benchmark(arguments, store: store)
    case "cache": try await cache(arguments, store: store)
    case "voice":
      guard arguments.positionals == ["encode"] else {
        throw GladeCatalogError.invalid("Use 'voice encode'")
      }
      let directory = try await modelDirectory(arguments, store: store)
      let root = URL(filePath: try arguments.require("--output"))
      let encoder = URL(filePath: try arguments.require("--voice-encoder"))
      let reference = try TTSVoiceReference(
        audioURL: URL(filePath: try arguments.require("--voice-file")))
      switch try TTSRuntime.family(at: directory) {
      case .moss:
        _ = try await MOSSVoiceEncoder(
          encoderDirectory: encoder, codecDirectory: directory.appending(path: "codec")
        )
        .encodeVoice(reference, cacheDirectory: root)
      case .mossLocal:
        _ = try await MOSSLocalVoiceEncoder(
          encoderDirectory: encoder, codecDirectory: directory.appending(path: "codec")
        )
        .encode(reference, cacheDirectory: root)
      case .mossNano:
        _ = try await MOSSNanoVoiceEncoder(
          encoderDirectory: encoder, codecDirectory: directory.appending(path: "codec")
        )
        .encode(reference, cacheDirectory: root)
      default: throw GladeCatalogError.invalid("Choose a MOSS model for reference voice encoding")
      }
      diagnostic("Encoded voice saved to \(root.path)")
    case "phonemize":
      let directory = try await modelDirectory(arguments, store: store)
      let family = try TTSRuntime.family(at: directory)
      let frontend: URL
      switch family {
      case .kokoro: frontend = try KokoroModelBundle(directory: directory).frontendDirectory
      case .paradee: frontend = try ParadeeModelBundle(directory: directory).frontendDirectory
      default: throw GladeCatalogError.invalid("Choose a Kokoro or Paradee model")
      }
      let language =
        try arguments.values["--language"].map { try MisakiLanguage(identifier: $0) }
        ?? .americanEnglish
      let g2p = try MisakiPhonemizer(directory: frontend, language: language)
      for text in try texts(arguments) { print(try g2p.phonemize(text).phonemes) }
    default: throw GladeCatalogError.invalid("Unknown command: \(command)\n\(help)")
    }
  }
  static func models(_ args: CommandArguments, store: GladeModelStore) async throws {
    guard let action = args.positionals.first else {
      throw GladeCatalogError.invalid("Specify a models action")
    }
    let installed = await store.installed()
    if action == "list" || action == "status" {
      for model in GladeModelCatalog.models {
        print(
          "\(model.id)\t\(model.task.rawValue)\t\(installed.contains(model.id) ? "installed" : "available")\t\(model.name)"
        )
      }
      return
    }
    guard args.positionals.count == 2 else { throw GladeCatalogError.invalid("Specify one model ID") }
    if ["voices", "prepare", "info"].contains(action) {
      let directory = try await resolve(args.positionals[1], store: store)
      if action == "voices" {
        for voice in try TTSRuntime.voices(at: directory) { print(voice) }
      } else if action == "info" {
        print(try ModelPreparation.metadata(directory: directory))
      } else {
        let begin = ProcessInfo.processInfo.systemUptime
        let reports = try await ModelPreparation.prepare(directory: directory)
        print(String(decoding: try JSONEncoder().encode(reports), as: UTF8.self))
        diagnostic(
          String(format: "Prepared in %.3fs", ProcessInfo.processInfo.systemUptime - begin))
      }
      return
    }
    let model = try GladeModelCatalog.model(args.positionals[1])
    switch action {
    case "languages":
      if let catalog = try await store.languageCatalog(model) {
        let installed = try await store.installedLanguages(model)
        for language in catalog.languages {
          let bytes = try catalog.bytes(for: [language.id])
          print(
            "\(language.id)\t\(installed.contains(language.id) ? "installed" : "available")\t\(bytes) bytes including shared files\t\(language.name)"
          )
        }
      } else {
        print("This model has a single download")
      }
    case "download":
      let languages = args.values["--languages"].map {
        Set($0.split(separator: ",").map(String.init))
      }
      try await store.download(model, languages: languages) { update in
        diagnostic("\(model.name): \(Int(update.fraction*100))%")
      }
    case "update":
      guard installed.contains(model.id) else { throw GladeCatalogError.invalid("Model is not installed") }
      if try await store.checkUpdate(model) {
        try await store.download(model)
      } else {
        print("Already current")
      }
    case "delete":
      if let languages = args.values["--languages"] {
        for language in Set(languages.split(separator: ",").map(String.init)).sorted() {
          try await store.removeLanguage(language, from: model)
        }
      } else {
        try await store.delete(model)
      }
    default: throw GladeCatalogError.invalid("Unknown models action")
    }
  }
  static func resolve(_ value: String, store: GladeModelStore) async throws -> URL {
    if let model = GladeModelCatalog.models.first(where: { $0.id == value }) {
      let url = store.directory(for: model)
      try model.validateBundle(at: url)
      return url
    }
    let url = URL(filePath: value)
    guard FileManager.default.fileExists(atPath: url.path) else {
      throw GladeCatalogError.invalid("Model bundle does not exist; use 'models download MODEL_ID'")
    }
    return url
  }
  static func modelDirectory(_ args: CommandArguments, store: GladeModelStore) async throws -> URL {
    try await resolve(args.require("--model"), store: store)
  }
  static func inputFile(_ args: CommandArguments, skip: Int = 0) throws -> URL {
    guard args.positionals.count == skip + 1 else {
      throw GladeCatalogError.invalid("Specify one input audio file")
    }
    return URL(filePath: args.positionals[skip])
  }
  static func cliLanguage(_ args: CommandArguments) throws -> GladeLanguage {
    guard let raw = args.values["--language"] else { return .english }
    guard let language = GladeLanguage(identifier: raw) else {
      throw GladeCatalogError.invalid("Invalid --language: \(raw)")
    }
    return language
  }

  static func asrOptions(_ args: CommandArguments, store: GladeModelStore) async throws
    -> ASROptions
  {
    var value = ASROptions()
    if let rawLanguage = args.values["--language"] {
      guard let language = GladeLanguage(identifier: rawLanguage) else {
        throw GladeCatalogError.invalid("Invalid --language: \(rawLanguage)")
      }
      value.language = language
    }
    if let raw = args.values["--transcription-style"] {
      guard let style = SpeechTranscriptionStyle(rawValue: raw) else {
        throw GladeCatalogError.invalid("Transcription style must be verbatim or clean")
      }
      value.transcriptionStyle = style
    }
    guard
      let timing = STTWordTimingPolicy(rawValue: args.values["--word-timings"] ?? "notRequested"),
      let mode = ParakeetDecodingMode(rawValue: args.values["--decoding"] ?? "tdt")
    else { throw GladeCatalogError.invalid("Invalid ASR timing or decoding policy") }
    value.wordTimings = timing
    value.decoding = mode
    if let compute = args.values["--compute"] {
      if compute == "cpu" {
        value.cpuOnly = true
      } else if let policy = GraniteNARComputePolicy(rawValue: compute) {
        value.compute = policy
      } else {
        throw GladeCatalogError.invalid("Invalid compute policy")
      }
    }
    if let raw = args.values["--qwen-decoder"] {
      guard let placement = QwenASRDecoderPlacement(rawValue: raw) else {
        throw GladeCatalogError.invalid("Qwen decoder placement must be ane or gpu")
      }
      value.qwenDecoder = placement
    }
    if args.values["--encoder-concurrency"] != nil {
      value.encoderConcurrency = try args.integer("--encoder-concurrency", default: 2, range: 1...8)
    }
    if args.values["--coreml-concurrency"] != nil {
      value.coreMLConcurrency = try args.integer("--coreml-concurrency", default: 4, range: 1...8)
    }
    if let strategy = args.values["--coreml-strategy"] {
      guard ["default", "fastPrediction"].contains(strategy) else {
        throw GladeCatalogError.invalid("Invalid Core ML strategy")
      }
      value.fastPrediction = strategy == "fastPrediction"
    }
    switch args.values["--scheduling"] ?? "automatic" {
    case "automatic": value.scheduling = .automatic
    case "interleaved": value.scheduling = .interleaved
    case "two-pass": value.scheduling = .twoPass
    default: throw GladeCatalogError.invalid("Invalid recording scheduling")
    }
    switch args.values["--handoff"] ?? "memory" {
    case "memory": value.handoffStorage = .memory
    case "disk": value.handoffStorage = .disk
    default: throw GladeCatalogError.invalid("Invalid handoff storage")
    }
    value.maximumChunkSeconds = try args.number("--chunk-seconds", default: 300, range: 0.1...1200)
    if let source = args.values["--aligner"] {
      value.alignerDirectory = try await resolve(source, store: store)
    }
    if let source = args.values["--vad"] {
      value.vadDirectory = try await resolve(source, store: store)
    }
    return value
  }
  static func synthesisOptions(
    _ args: CommandArguments, store: GladeModelStore, family: ModelFamily? = nil
  ) async throws
    -> SynthesisOptions
  {
    var value = SynthesisOptions()
    value.voice = args.values["--voice"]
    value.language = try args.values["--language"].map { rawLanguage in
      guard let language = GladeLanguage(identifier: rawLanguage) else {
        throw GladeCatalogError.invalid("Invalid --language: \(rawLanguage)")
      }
      return language
    }
    value.speed = Float(try args.number("--speed", default: 1, range: 0.25...4))
    guard let seed = UInt64(args.values["--seed"] ?? "42"),
      let memory = SynthesisMemory(rawValue: args.values["--memory"] ?? "phased")
    else { throw GladeCatalogError.invalid("Invalid seed or memory policy") }
    value.seed = seed
    value.memory = memory
    value.maximumKVCacheBytes =
      try args.integer("--kv-mib", default: 1024, range: 64...16384) * 1024 * 1024
    value.prefillChunkSize = try args.integer("--prefill-size", default: 128, range: 1...128)
    value.referenceAudio = args.values["--voice-file"].map { URL(filePath: $0) }
    value.referenceEncoder = args.values["--voice-encoder"].map { URL(filePath: $0) }
    value.referenceCodes = args.values["--voice-codes"].map { URL(filePath: $0) }
    value.referenceTranscript = args.values["--voice-transcript"]
    value.mingTask = try mingTask(args)
    if family == .mingTiny {
      try configureMingTiny(args, options: &value)
    } else if args.values["--ming-task"] != nil || args.values["--voice-references"] != nil {
      throw GladeCatalogError.invalid("These task/reference options require Ming Tiny")
    }
    if args.flags.contains("--zero-speaker") {
      guard args.values["--speaker-embedding"] == nil else {
        throw GladeCatalogError.invalid("Choose zero speaker conditioning or a speaker embedding")
      }
      value.mingSpeaker = .zero
    } else if let path = args.values["--speaker-embedding"] {
      value.mingSpeaker = try MingTTSSpeakerConditioning(
        embedding: JSONDecoder().decode([Float].self, from: Data(contentsOf: URL(filePath: path))))
    }
    value.phonemes = args.flags.contains("--phonemes")
    guard let device = SynthesisDevice(rawValue: args.values["--device"] ?? "automatic") else {
      throw GladeCatalogError.invalid("Device must be automatic, cpu or gpu")
    }
    value.device = device
    if let source = args.values["--mfa"] {
      value.mfaDirectory = try await resolve(source, store: store)
    }
    return value
  }
  static func configureMingTiny(_ args: CommandArguments, options: inout SynthesisOptions) throws {
    let task = options.mingTask
    options.mingTask = .speech
    switch task {
    case .speech: options.mingTinyTask = .speech
    case .voice(let id): options.mingTinyTask = .voice(id)
    case .emotion(let value):
      options.mingTinyTask = .emotion(MingTinyTask.Emotion(rawValue: value.rawValue)!)
    case .dialect(let value):
      options.mingTinyTask = .dialect(value == .cantonese ? .cantonese : .sichuanese)
    case .attributes(let speed, let pitch, let volume):
      options.mingTinyTask = .attributes(
        speed: MingTinyTask.Speed(rawValue: (speed ?? .medium).rawValue)!,
        pitch: MingTinyTask.Level(rawValue: (pitch ?? .medium).rawValue)!,
        volume: MingTinyTask.Level(rawValue: (volume ?? .medium).rawValue)!)
    case .voiceDesign(let text): options.mingTinyTask = .voiceDesign(text)
    case .instruction(let text): options.mingTinyTask = .instruction(text)
    }
    if let mode = args.values["--ming-task"] {
      guard task == .speech else { throw GladeCatalogError.invalid("Choose one Ming Tiny control task") }
      switch mode {
      case "speech": options.mingTinyTask = .speech
      case "paralinguistic": options.mingTinyTask = .paralinguistic
      case "podcast": options.mingTinyTask = .podcast
      default: throw GladeCatalogError.invalid("Unknown Ming Tiny task")
      }
    }
    if let voice = options.voice,
      !ExampleVoices.forModel(.mingTiny).contains(where: { $0.id == voice })
    {
      guard options.mingTinyTask == .speech else {
        throw GladeCatalogError.invalid("Choose a native voice or a Ming Tiny control task")
      }
      options.mingTinyTask = .voice(voice)
      options.voice = nil
    }
    if args.values["--seed"] == nil {
      options.seed = options.mingTinyTask == .podcast ? 1235 : 1234
    }
    if let path = args.values["--voice-references"] {
      struct Reference: Decodable { let audio, transcript: String }
      let source = URL(filePath: path)
      let references = try JSONDecoder().decode([Reference].self, from: Data(contentsOf: source))
      guard (2...32).contains(references.count), options.mingTinyTask == .podcast else {
        throw GladeCatalogError.invalid(
          "Ordered voice references are for Podcast with two or more speakers")
      }
      options.mingTinyReferences = try references.map {
        MingTinyVoiceReference(
          audio: try TTSVoiceReference(
            audioURL: URL(filePath: $0.audio, relativeTo: source.deletingLastPathComponent())),
          transcript: $0.transcript)
      }
    }
  }
  static func mingTask(_ args: CommandArguments) throws -> MingTTSTask {
    var tasks: [MingTTSTask] = []
    if let emotion = args.values["--emotion"] {
      let choices: [String: MingTTSTask.Emotion] = [
        "happy": .happy, "sad": .sad, "angry": .angry, "fearful": .fearful,
        "disgusted": .disgusted, "surprised": .surprised, "neutral": .neutral,
      ]
      guard let choice = choices[emotion] else { throw GladeCatalogError.invalid("Invalid Ming emotion") }
      tasks.append(.emotion(choice))
    }
    if let dialect = args.values["--dialect"] {
      guard
        let choice: MingTTSTask.Dialect = [
          "cantonese": .cantonese, "sichuanese": .sichuanese,
        ][dialect]
      else { throw GladeCatalogError.invalid("Invalid Ming dialect") }
      tasks.append(.dialect(choice))
    }
    if let text = args.values["--voice-description"] { tasks.append(.voiceDesign(text)) }
    if let text = args.values["--instruction"] { tasks.append(.instruction(text)) }
    if ["--delivery-speed", "--pitch", "--volume"].contains(where: { args.values[$0] != nil }) {
      var speed: MingTTSTask.Speed?
      if let name = args.values["--delivery-speed"] {
        speed = ["slow": .slow, "medium": .medium, "fast": .fast][name]
        guard speed != nil else { throw GladeCatalogError.invalid("Invalid Ming delivery speed") }
      }
      func level(_ option: String) throws -> MingTTSTask.Level? {
        guard let name = args.values[option] else { return nil }
        guard let value: MingTTSTask.Level = ["low": .low, "medium": .medium, "high": .high][name]
        else { throw GladeCatalogError.invalid("Invalid Ming \(option) level") }
        return value
      }
      tasks.append(
        .attributes(speed: speed, pitch: try level("--pitch"), volume: try level("--volume")))
    }
    guard tasks.count <= 1 else { throw GladeCatalogError.invalid("Choose one Ming control task") }
    return tasks.first ?? .speech
  }
  static func texts(_ args: CommandArguments) throws -> [String] {
    let sources = ["--text", "--text-file", "--texts-json"].filter { args.values[$0] != nil }
    guard sources.count == 1 else {
      throw GladeCatalogError.invalid("Supply exactly one of --text, --text-file or --texts-json")
    }
    if let path = args.values["--texts-json"] {
      return try JSONDecoder().decode([String].self, from: Data(contentsOf: URL(filePath: path)))
    }
    let text =
      try args.values["--text-file"].map { try ToolText.load(URL(filePath: $0)) }
      ?? args.require("--text")
    return [text]
  }
  static func tts(_ args: CommandArguments, store: GladeModelStore) async throws {
    let destination = URL(filePath: try args.require("--output"))
    let writer = try AudioOutput(url: destination)
    let directory = try await modelDirectory(args, store: store)
    let configuration = try await synthesisOptions(
      args, store: store, family: TTSRuntime.family(at: directory))
    guard args.values["--timings-output"] == nil || configuration.mfaDirectory != nil else {
      throw GladeCatalogError.invalid("TTS word timing output requires --mfa")
    }
    let timings = try output(args, input: destination, key: "--timings-output", defaultOutput: nil)
    let streaming = args.flags.contains("--stream")
    let buffer = streaming ? try TTSPlaybackBuffer(lowWaterSeconds: 5, highWaterSeconds: 30) : nil
    // CLI file streaming consumes every packet immediately; it has no real
    // playback clock. Demand advances only after the writer accepts PCM.
    do {
      let metrics = try await TTSRuntime.synthesize(
        directory: directory, texts: texts(args),
        options: configuration, streaming: streaming,
        buffer: buffer,
        progress: { diagnostic($0) },
        wordTimings: { update in
          try timings?.write(contentsOf: JSONEncoder().encode(update) + Data([10]))
        }
      ) { audio in
        try await writer.append(audio)
        if let buffer { try await buffer.updatePlaybackPosition(seconds: await writer.duration) }
      }
      await writer.finish()
      diagnostic(
        String(
          format: "%.2f× RTFx · %.3fs audio · %.3fs generation",
          metrics.audioSeconds / metrics.wallSeconds, metrics.audioSeconds, metrics.wallSeconds))
      if let statistics = metrics.generationStatistics {
        diagnostic(
          "\(statistics.attempts) generation attempts · \(statistics.cappedAttempts) capped · \(statistics.retrySplits) recovery splits"
        )
        if let seconds = statistics.cappedGenerationSeconds, statistics.cappedAttempts > 0 {
          diagnostic(String(format: "%.2fs spent on capped generation attempts", seconds))
        }
      }
    } catch {
      await writer.finish()
      throw error
    }
  }
  static func live(_ args: CommandArguments, store: GladeModelStore) async throws {
    #if canImport(CoreAI)
      let runtime = try NemotronLiveTranscriber(
        bundle: NemotronModelBundle(directory: await modelDirectory(args, store: store)),
        language: try cliLanguage(args), wordTimings: .requested,
        lowLatencyPreview: !args.flags.contains("--quality-only"))
      let destination = try output(args, input: inputFile(args))
      do {
        try await runtime.prepare()
        let reader = try STTAudioFileReader(url: inputFile(args))
        let realtime = args.flags.contains("--realtime")
        while let pcm = try reader.readMono16k(seconds: 0.16) {
          if realtime { try await Task.sleep(for: .seconds(Double(pcm.count) / 16000)) }
          let update = try await runtime.process(pcm: pcm, policy: realtime ? .live : .catchUp)
          try destination.write(contentsOf: JSONEncoder().encode(update) + Data([10]))
        }
        try destination.write(
          contentsOf: JSONEncoder().encode(try await runtime.finish()) + Data([10]))
        try await runtime.unload()
      } catch {
        try? await runtime.unload()
        throw error
      }
    #else
      throw STTError.unsupportedPlatform
    #endif
  }
  static func align(_ args: CommandArguments, store: GladeModelStore) async throws {
    let file = try inputFile(args)
    let directory = try await modelDirectory(args, store: store)
    let alignment: any STTForcedAligning
    if FileManager.default.fileExists(atPath: directory.appending(path: "acoustic/meta.json").path)
    {
      alignment = MFAForcedAligner(bundle: try MFAForcedAlignerBundle(directory: directory))
    } else if let bundle = try? CohereModelBundle(directory: directory) {
      alignment = try bundle.makeForcedAligner()
    } else {
      #if canImport(CoreAI)
        alignment = try QwenForcedAligner(bundle: QwenForcedAlignerBundle(directory: directory))
      #else
        throw STTError.unsupportedPlatform
      #endif
    }
    let reader = try STTAudioFileReader(url: file)
    let maximum = await alignment.maximumAudioSeconds
    guard reader.duration <= maximum else {
      throw GladeCatalogError.invalid(
        "Standalone alignment requires an audio window of at most \(maximum)s; ASR alignment automatically works per segment"
      )
    }
    var pcm: [Float] = []
    while let part = try reader.read() { pcm += part }
    do {
      try await alignment.prepare()
      let words = try await alignment.wordTimings(
        pcm: try STTMono16kPCM(samples: pcm), transcript: ToolText.load(URL(filePath: args.require("--transcript"))),
        language: try cliLanguage(args))
      try output(args, input: file).write(contentsOf: JSONEncoder().encode(words) + Data([10]))
      try await alignment.unload()
    } catch {
      try? await alignment.unload()
      throw error
    }
  }
  static func analyze(_ command: String, _ args: CommandArguments, store: GladeModelStore)
    async throws
  {
    #if canImport(CoreAI)
      let directory = try await modelDirectory(args, store: store)
      let file = try inputFile(args)
      let destination = try output(args, input: file)
      let reader = try STTAudioFileReader(url: file)
      if command == "diarize" {
        let runtime = try NemotronDiarizer(
          bundle: NemotronDiarizationModelBundle(directory: directory))
        do {
          try await runtime.prepare()
          while let pcm = try reader.readMono16k(seconds: 2.56) {
            for update in try await runtime.process(pcm: pcm) {
              try destination.write(contentsOf: JSONEncoder().encode(update) + Data([10]))
            }
          }
          for update in try await runtime.finish() {
            try destination.write(contentsOf: JSONEncoder().encode(update) + Data([10]))
          }
          try await runtime.unload()
        } catch {
          try? await runtime.unload()
          throw error
        }
      } else {
        let runtime = try SileroVAD(directory: directory)
        do {
          try await runtime.prepare()
          while let pcm = try reader.readMono16k() {
            try writeProbabilities(try await runtime.analyze(pcm, final: false), to: destination)
          }
          try writeProbabilities(try await runtime.analyze(try STTMono16kPCM(samples: []), final: true), to: destination)
          await runtime.unload()
        } catch {
          await runtime.unload()
          throw error
        }
      }
    #else
      throw STTError.unsupportedPlatform
    #endif
  }
  static func writeProbabilities(_ values: [SpeechProbability], to output: FileHandle) throws {
    for value in values {
      try output.write(
        contentsOf: JSONSerialization.data(withJSONObject: [
          "start_sample": value.startSample, "sample_count": value.sampleCount,
          "probability": value.probability,
        ]) + Data([10]))
    }
  }
  static func benchmark(_ args: CommandArguments, store: GladeModelStore) async throws {
    guard let task = args.positionals.first else {
      throw GladeCatalogError.invalid("Specify benchmark asr or tts")
    }
    let directory = try await modelDirectory(args, store: store)
    let runs = try args.integer("--runs", default: 3, range: 1...20)
    let results: [BenchmarkMeasurement]
    if task == "asr" {
      results = [
        try await GladeBenchmarks.asr(
          model: args.require("--model"), directory: directory, file: inputFile(args, skip: 1),
          options: asrOptions(args, store: store), repetitions: runs, progress: { diagnostic($0) })
      ]
    } else if task == "tts" {
      let batches = try args.values["--batches"].map(csvIntegers)
      let policies = try (args.values["--policies"] ?? "overlapped,phased").split(separator: ",")
        .map {
          guard let value = SynthesisMemory(rawValue: String($0)) else {
            throw GladeCatalogError.invalid("Unknown memory policy")
          }
          return value
        }
      let modes = try (args.values["--modes"] ?? "complete,streaming").split(separator: ",").map {
        guard let mode = BenchmarkSynthesisMode(rawValue: String($0)) else {
          throw GladeCatalogError.invalid("Unknown delivery mode")
        }
        return mode
      }
      results = try await GladeBenchmarks.tts(
        model: args.require("--model"), directory: directory,
        texts: texts(args),
        options: synthesisOptions(args, store: store, family: TTSRuntime.family(at: directory)),
        batches: batches, policies: policies, modes: modes, repetitions: runs,
        progress: { diagnostic($0) }
      ) { result in
        diagnostic(String(format: "%@ batch %d: %.2f×", result.mode, result.batchSize, result.rtfx))
      }
    } else {
      throw GladeCatalogError.invalid("Specify benchmark asr or tts")
    }
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    encoder.dateEncodingStrategy = .iso8601
    try output(args).write(contentsOf: encoder.encode(results) + Data([10]))
  }
  static func csvIntegers(_ text: String) throws -> [Int] {
    try text.split(separator: ",", omittingEmptySubsequences: false).map {
      guard let n = Int($0), n > 0 else { throw GladeCatalogError.invalid("Invalid batch list") }
      return n
    }
  }
  static func cache(_ args: CommandArguments, store: GladeModelStore) async throws {
    #if canImport(CoreAI)
      let directory = try await modelDirectory(args, store: store)
      switch args.positionals {
      case ["clear"]:
        try STTModelCache.deleteEntries(in: directory)
        diagnostic("Cleared specializations for this bundle")
      case ["inspect"]:
        let reports = try await ModelPreparation.prepare(directory: directory)
        print(String(decoding: try JSONEncoder().encode(reports), as: UTF8.self))
        diagnostic(
          "Compiler placement reports cover successful loads in this process, not measured hardware utilization."
        )
      default: throw GladeCatalogError.invalid("Use cache inspect or clear")
      }
    #else
      throw STTError.unsupportedPlatform
    #endif
  }
  static func output(_ args: CommandArguments, input: URL? = nil) throws -> FileHandle {
    try output(args, input: input, key: "--output", defaultOutput: .standardOutput)!
  }
  static func output(_ args: CommandArguments, input: URL?, key: String, defaultOutput: FileHandle?)
    throws -> FileHandle?
  {
    guard let path = args.values[key] else { return defaultOutput }
    let url = URL(filePath: path)
    guard url.standardizedFileURL != input?.standardizedFileURL else {
      throw GladeCatalogError.invalid("Output must differ from input")
    }
    let descriptor = open(path, O_WRONLY | O_CREAT | O_EXCL, 0o644)
    guard descriptor >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
    return FileHandle(fileDescriptor: descriptor, closeOnDealloc: true)
  }
}
