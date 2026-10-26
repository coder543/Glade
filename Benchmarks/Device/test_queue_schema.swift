import Foundation

@main struct QueueSchemaTests {
  static func main() throws {
    let root = URL.temporaryDirectory.appending(path: UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: root) }
    let queue = root.appending(path: "qualification")
    try FileManager.default.createDirectory(at: queue, withIntermediateDirectories: true)
    let asr = ["--model", "models/asr", "--audio", "speech.wav", "--runs", "3"]
    let source = queue.appending(path: "asr.job.json")
    let identity = try BenchmarkQueueJob.identity(for: source)
    precondition(identity.id == "asr")
    precondition(identity.status == queue.appending(path: "asr.job.json.status.json"))
    try JSONEncoder().encode(BenchmarkQueueJob(id: "asr", arguments: asr)).write(to: source)
    let loaded = try BenchmarkQueueJob.load(from: source, queue: queue)
    precondition(loaded.id == "asr")
    for data in [
      Data("not JSON".utf8),
      try JSONEncoder().encode(BenchmarkQueueJob(id: "different", arguments: asr)),
      Data(repeating: 32, count: 65537),
    ] {
      try data.write(to: source)
      var rejected = false
      do { _ = try BenchmarkQueueJob.load(from: source, queue: queue) } catch { rejected = true }
      precondition(rejected)
    }
    func invalid(_ args: [String], id: String = "bad", location: URL? = nil) throws {
      do {
        _ = try BenchmarkQueueJob(id: id, arguments: args).invocation(
          documents: root, queue: location ?? queue)
        throw NSError(domain: "Expected rejection", code: 1)
      } catch is BenchmarkQueueJob.Invalid {}
    }
    let value = try BenchmarkQueueJob(id: "asr", arguments: asr).invocation(
      documents: root, queue: queue)
    precondition(value.report == queue.appending(path: "asr.json"))
    precondition(value.arguments.suffix(2) == ["--output", "qualification/asr.json"])
    for path in ["", "/absolute", "models/../escape", "models//x", "./x"] {
      try invalid(["--model", path, "--audio", "speech.wav"])
    }
    try invalid(asr, id: "../escape")
    try invalid(asr + ["--output", "speech.wav"])
    try invalid(asr + ["--install-mfa", "model"])
    try invalid(asr + ["--benchmark-queue", "nested"])
    try invalid(asr + ["--runs", "1"])
    try invalid(asr + ["--tts-compute", "gpu"])
    for value in ["inf", "nan", "-1", "601", "invalid"] {
      try invalid(asr + ["--settle", value])
    }

    try invalid(asr + ["--verification-manifest", "verify.json"])
    try invalid(["--model", "models/asr", "--audio", "speech.wav", "--runs", "0"])
    try invalid(["--model", "models/asr", "--audio", "speech.wav", "--runs"])
    let tts = ["--model", "models/tts", "--tts-family", "kokoro", "--tts-input", "input.txt"]
    _ = try BenchmarkQueueJob(
      id: "tts", arguments: tts + ["--tts-compute", "gpu", "--tts-seed", "42"]
    ).invocation(documents: root, queue: queue)
    for extra in [
      ["--cpu-only"], ["--language", "en"], ["--encoder-concurrency", "2"], ["--decoding", "tdt"],
    ] {
      try invalid(tts + extra)
    }
    try invalid(["--group-model", "shared", "--tts-family", "pocket", "--tts-input", "input.txt"])
    try invalid(["--model", "qualification", "--audio", "speech.wav"])
    try invalid(asr, location: root.appendingPathExtension("outside"))
    try Data().write(to: queue.appending(path: "bad.json.wav"))
    try invalid(asr)
    let link = root.appending(path: "escape")
    try FileManager.default.createSymbolicLink(
      at: link, withDestinationURL: root.deletingLastPathComponent())
    try invalid(asr, location: link)
    print("Queue schema validation passed")
  }
}
