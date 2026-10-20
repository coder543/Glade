import Foundation
import Testing

@testable import Glade

private func withParadeeBundle(
  architecture: ParadeeModelBundle.Architecture,
  mutate: (inout [String: Any]) -> Void = { _ in }, body: (URL) throws -> Void
) throws {
  let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: directory) }
  let names =
    architecture == .istftPhaseCorrected
    ? ["text", "prosody", "acoustic", "vocoder"] : ["text", "prosody", "acoustic", "head"]
  let head: [String: Any]
  switch architecture {
  case .istftPhaseCorrected:
    head = [
      "architecture": architecture.rawValue, "source_hop": 300, "fft_size": 20, "hop_size": 5,
      "phase_lock": [
        "fft_size": 1024, "hop_size": 256, "smoothing_frames": 33, "lower_bin": 86,
        "upper_bin_exclusive": 342, "voiced_threshold": 60,
      ],
    ]
  case .sourceFilterV2:
    head = [
      "architecture": architecture.rawValue, "resource_layout": "signal.json",
      "resource_data": "signal.f32", "channels": 160, "blocks": 4, "kernel_size": 7,
      "expansion": 3, "parameter_channels": 1282, "burst_channels": 96,
      "parameter_groups": 80, "burst_groups": 24, "components": 8, "harmonics": 64,
      "noise_modulations": 2, "source_hop": 300, "fft_size": 600, "hop_size": 150,
      "burst_fft_size": 150, "burst_hop_size": 75, "harmonic_cutoff_hz": 11000,
      "voiced_threshold": 10, "gain_log_max": 6, "phase_norm_floor": 0.0001,
      "pitch_floor": 60, "pulse_shift_scale": 0.5,
    ]
    let buffers = [
      ("head.M", [301, 80]), ("head.Mb", [76, 24]), ("head.window", [600]), ("head.wb", [150]),
    ]
    var count = 0
    var layout: [String: [String: Any]] = [:]
    for (name, shape) in buffers {
      let size = shape.reduce(1, *)
      layout[name] = ["offset": count, "count": size, "shape": shape]
      count += size
    }
    try JSONSerialization.data(withJSONObject: layout).write(
      to: directory.appending(path: "signal.json"))
    var values = [Float](repeating: 0, count: count)
    for name in ["head.window", "head.wb"] {
      let offset = layout[name]!["offset"] as! Int
      let length = layout[name]!["count"] as! Int
      for index in offset..<(offset + length) { values[index] = 1 }
    }
    try values.withUnsafeBytes { try Data($0).write(to: directory.appending(path: "signal.f32")) }
  }
  var metadata: [String: Any] = [
    "schema_version": 2, "model_family": "paradee",
    "model_version": architecture == .istftPhaseCorrected ? "1.0" : "1.1",
    "sample_rate": 24000, "token_capacity": 512, "frame_capacity": 2048,
    "text_width": 192, "text_style_width": 32, "decoder_style_width": 16,
    "acoustic_channels": 128, "normalization": "masked_full_utterance",
    "cpu_storage": "float16", "vocabulary": ["a": 1], "model_names": names,
    "compute_units": Dictionary(uniqueKeysWithValues: names.map { ($0, "neural_engine") }),
    "head": head,
    "frontend": ["format": "misaki-v1", "directory": "frontend", "languages": ["en-US"]],
  ]
  mutate(&metadata)
  try JSONSerialization.data(withJSONObject: metadata).write(
    to: directory.appending(path: "metadata.json"))
  for name in names.map({ $0 + ".aimodel" }) + ["cpu.f16", "cpu.json"] {
    try Data().write(to: directory.appending(path: name))
  }
  let frontend = directory.appending(path: "frontend")
  try FileManager.default.createDirectory(at: frontend, withIntermediateDirectories: true)
  for name in MisakiFrontendReference.requiredFiles(for: .americanEnglish) {
    try Data().write(to: frontend.appending(path: name))
  }
  try body(directory)
}

@Test func paradeeReleasesSelectTheirOwnHeadWithFullUpstreamTextCapacity() throws {
  for architecture in [
    ParadeeModelBundle.Architecture.istftPhaseCorrected, .sourceFilterV2,
  ] {
    try withParadeeBundle(architecture: architecture) { directory in
      let bundle = try ParadeeModelBundle(directory: directory)
      #expect(bundle.architecture == architecture)
      #expect(bundle.modelVersion == (architecture == .istftPhaseCorrected ? "1.0" : "1.1"))
      #expect(bundle.modelNames.last == (architecture == .istftPhaseCorrected ? "vocoder" : "head"))
      #expect(bundle.spectrumCapacity == 245792)
      let ids = try bundle.tokens(for: String(repeating: "a", count: 510))
      #expect(ids.count == 512)
      #expect(ids.first == 0 && ids.last == 0)
      #expect(throws: KokoroError.self) {
        try bundle.tokens(for: String(repeating: "a", count: 511))
      }
    }
  }
}

@Test func paradeeRejectsMismatchedReleaseArchitectureAndObsoleteSchema() throws {
  for architecture in [
    ParadeeModelBundle.Architecture.istftPhaseCorrected, .sourceFilterV2,
  ] {
    let mutations: [(inout [String: Any]) -> Void] = [
      { $0["schema_version"] = 1 },
      { $0["model_version"] = architecture == .istftPhaseCorrected ? "1.1" : "1.0" },
      { $0["model_names"] = ["text", "prosody", "acoustic", "unrecognized"] },
      {
        var head = $0["head"] as! [String: Any]
        head["hop_size"] = 1
        $0["head"] = head
      },
    ]
    for mutate in mutations {
      try withParadeeBundle(architecture: architecture, mutate: mutate) { directory in
        #expect(throws: KokoroError.self) { try ParadeeModelBundle(directory: directory) }
      }
    }
  }
}

@Test func paradeeRequiresSignalBuffersOnlyForTheSourceFilterHead() throws {
  try withParadeeBundle(architecture: .sourceFilterV2) { directory in
    try FileManager.default.removeItem(at: directory.appending(path: "signal.f32"))
    #expect(throws: (any Error).self) { try ParadeeModelBundle(directory: directory) }
  }
  try withParadeeBundle(architecture: .istftPhaseCorrected) { directory in
    #expect(!FileManager.default.fileExists(atPath: directory.appending(path: "signal.f32").path))
    let bundle = try ParadeeModelBundle(directory: directory)
    #expect(bundle.architecture == .istftPhaseCorrected)
  }
}
