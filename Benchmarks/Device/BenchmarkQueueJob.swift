import Foundation

/// File-based jobs for the disposable harness. The host owns model transfers;
/// the app only runs an allowlisted benchmark and writes new reports.
struct BenchmarkQueueJob: Codable, Sendable {
  let id: String
  let arguments: [String]

  static let flags: Set<String> = [
    "--prepare-only", "--verify-bundle", "--dual-preview", "--cpu-only", "--active-shapes",
    "--all-shapes", "--tts-streaming", "--tts-phonemes", "--tts-backend-only",
  ]
  static let values: Set<String> = [
    "--model", "--group-model", "--audio", "--warmup", "--runs", "--language", "--decoding",
    "--coreml-strategy", "--coreml-concurrency", "--encoder-concurrency", "--settle",
    "--verification-manifest", "--tts-family", "--tts-input", "--tts-memory", "--tts-batch",
    "--tts-voice", "--tts-language", "--tts-voice-audio", "--tts-voice-codes", "--tts-kv-mib",
    "--tts-prefill", "--tts-compute", "--tts-seed", "--qwen-decoder",
  ]
  static let paths: Set<String> = [
    "--model", "--group-model", "--audio", "--warmup", "--verification-manifest",
    "--tts-input", "--tts-voice-audio", "--tts-voice-codes",
  ]
  static let sidecars = [
    "", ".error.json", ".progress.json", ".preparation.json", ".stages.json",
    ".probabilities.f32", ".wav", ".warmup.json",
  ]

  struct Invalid: Error, LocalizedError {
    let message: String
    var errorDescription: String? { message }
  }

  static func requireRelativePath(_ path: String) throws {
    guard !path.isEmpty, !path.hasPrefix("/"),
      !path.split(separator: "/", omittingEmptySubsequences: false)
        .contains(where: { $0.isEmpty || $0 == "." || $0 == ".." })
    else {
      throw Invalid(message: "Qualification paths must stay inside their model/document root")
    }
  }

  static func identity(for source: URL) throws -> (id: String, status: URL) {
    let name = source.lastPathComponent
    guard name.range(of: "^[A-Za-z0-9_-]{1,80}\\.job\\.json$", options: .regularExpression) != nil
    else { throw Invalid(message: "Invalid qualification job filename") }
    return (String(name.dropLast(".job.json".count)), source.appendingPathExtension("status.json"))
  }

  static func load(from source: URL, queue: URL) throws -> Self {
    let identity = try identity(for: source)
    guard
      source.resolvingSymlinksInPath().standardizedFileURL.path.hasPrefix(
        queue.resolvingSymlinksInPath().standardizedFileURL.path + "/"),
      try source.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true
    else { throw Invalid(message: "Qualification job must be a regular file inside its queue") }
    let handle = try FileHandle(forReadingFrom: source)
    defer { try? handle.close() }
    let data = try handle.read(upToCount: 65537) ?? Data()
    guard data.count <= 65536 else { throw Invalid(message: "Qualification job is too large") }
    let job = try JSONDecoder().decode(Self.self, from: data)
    guard job.id == identity.id else {
      throw Invalid(message: "Qualification job identity does not match its filename")
    }
    return job
  }

  func invocation(documents: URL, queue: URL) throws -> (arguments: [String], report: URL) {
    guard id.range(of: "^[A-Za-z0-9_-]{1,80}$", options: .regularExpression) != nil,
      arguments.count <= 80
    else { throw Invalid(message: "Invalid qualification job identity or argument count") }
    var options: [String: String] = [:]
    var present: Set<String> = []
    var index = 0
    while index < arguments.count {
      let key = arguments[index]
      guard present.insert(key).inserted else {
        throw Invalid(message: "Duplicate benchmark option")
      }
      if Self.flags.contains(key) {
        index += 1
        continue
      }
      guard Self.values.contains(key), index + 1 < arguments.count,
        !arguments[index + 1].hasPrefix("--")
      else { throw Invalid(message: "Unsupported or incomplete benchmark option: \(key)") }
      let value = arguments[index + 1]
      if Self.paths.contains(key) { try Self.requireRelativePath(value) }
      options[key] = value
      index += 2
    }
    guard (options["--model"] != nil) != (options["--group-model"] != nil),
      options["--tts-family"] == nil ? options["--audio"] != nil : options["--tts-input"] != nil
    else { throw Invalid(message: "A job needs one model and the appropriate audio/text input") }
    guard let runs = Int(options["--runs"] ?? "3"), (1...20).contains(runs) else {
      throw Invalid(message: "Invalid benchmark repetition count")
    }
    if let value = options["--settle"] {
      guard let seconds = Double(value), seconds.isFinite, (0...600).contains(seconds) else {
        throw Invalid(message: "Invalid cooling interval")
      }
    }
    for (option, range) in [
      "--tts-kv-mib": 16...2048, "--tts-prefill": 1...128,
      "--tts-batch": 1...64, "--coreml-concurrency": 1...16, "--encoder-concurrency": 1...16,
    ] {
      if let value = options[option] {
        guard let number = Int(value), range.contains(number) else {
          throw Invalid(message: "Invalid numeric option: \(option)")
        }
      }
    }
    let common: Set<String> = [
      "--model", "--runs", "--prepare-only", "--verify-bundle", "--verification-manifest",
      "--settle",
    ]
    let tts: Set<String> = [
      "--tts-family", "--tts-input", "--tts-memory", "--tts-batch", "--tts-voice", "--tts-language",
      "--tts-voice-audio", "--tts-voice-codes", "--tts-kv-mib", "--tts-prefill", "--tts-compute",
      "--tts-seed",
      "--tts-streaming", "--tts-phonemes", "--tts-backend-only",
    ]
    let asr = Self.flags.union(Self.values).subtracting(tts)
    guard present.isSubset(of: common.union(options["--tts-family"] == nil ? asr : tts)),
      options["--verification-manifest"] == nil || present.contains("--verify-bundle")
    else { throw Invalid(message: "Benchmark options do not apply to the selected ASR/TTS task") }
    let root = documents.resolvingSymlinksInPath().standardizedFileURL
    let destination = queue.resolvingSymlinksInPath().standardizedFileURL
    guard destination.path.hasPrefix(root.path + "/") else {
      throw Invalid(message: "Qualification output directory escapes Documents")
    }
    let report = destination.appending(path: id + ".json")
    let outputs = Self.sidecars.map { report.path + $0 }
    func key(_ path: String) -> String { path.precomposedStringWithCanonicalMapping.lowercased() }
    let inputs = options.filter { Self.paths.contains($0.key) && $0.key != "--group-model" }
      .map { key(documents.appending(path: $0.value).resolvingSymlinksInPath().path) }
    guard
      outputs.allSatisfy({ output in
        let outputKey = key(output)
        return !inputs.contains(where: { outputKey == $0 || outputKey.hasPrefix($0 + "/") })
          && !FileManager.default.fileExists(atPath: output)
      })
    else {
      throw Invalid(message: "Qualification reports must be new and distinct from every input")
    }
    let relative = String(report.path.dropFirst(root.path.count + 1))
    return (arguments + ["--output", relative], report)
  }
}
