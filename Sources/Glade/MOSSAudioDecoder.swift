import Foundation
import os

public enum MOSSCodecComputePolicy: String, Codable, Sendable {
  case neuralEngine = "ane"
  case gpu, cpu
}
#if canImport(CoreAI)
  import CoreAI
  import STTAccelerate

  public enum MOSSCodecResidency: String, Sendable {
    case resident, whileRendering, perGroup
  }

  /// Identifies one independent causal codec history sharing the loaded weights.
  public struct MOSSCodecStreamID: Hashable, Sendable {
    fileprivate let value = UUID()
  }

  /// MOSS's stateful audio codec. Its Core AI groups prefer ANE;
  /// the small original FP32 codebook/projection operations run on the CPU.
  public actor MOSSAudioDecoder {
    private let signposter = OSSignposter(subsystem: "Glade", category: "MOSSCodec")
    private struct Group: Decodable, Sendable {
      let name: String
      let stage, group, layers, channels, heads, positions, window, cache_capacity: Int
    }
    private struct Metadata: Decodable, Sendable {
      let schema_version, sample_rate, codebooks, codebook_size, chunk_frames: Int
      let model_family: String
      let groups: [Group]
      let channels: Int?
      let downsample_rate: Int?
      let preferred_compute_unit_kind: MOSSCodecComputePolicy?
      let initial_patch_size: Int?
    }
    private struct Tensor: Decodable, Sendable {
      let offset, count: Int
      let shape: [Int]
    }
    private struct Cache {
      var keys, values: [Float16]
      var used = 0
    }
    private struct StreamState {
      var caches: [String: Cache]
      var offsets: [Int: Int] = [:]
    }
    private let directory: URL
    private let metadata: Metadata
    private let weights: [Float]
    private let tensors: [String: Tensor]
    private var functions: [String: InferenceFunction] = [:]
    private var busy = false
    private var prepared = false
    private let residency: MOSSCodecResidency
    private let computePolicy: MOSSCodecComputePolicy
    private var streams: [MOSSCodecStreamID: StreamState] = [:]
    private let maximumStreams: Int
    private let diagnosticOutput: (@Sendable (String, [Float]) throws -> Void)?
    public var maximumFramesPerChunk: Int { metadata.chunk_frames }
    public var sampleRate: Int { metadata.sample_rate }
    public var channels: Int { metadata.channels ?? 1 }
    public var codebooks: Int { metadata.codebooks }
    private var stages: [Int] { Array(Set(metadata.groups.map(\.stage))).sorted() }

    public init(
      directory: URL, residency: MOSSCodecResidency = .resident, maximumStreams: Int = 4,
      computePolicy: MOSSCodecComputePolicy? = nil,
      diagnosticOutput: (@Sendable (String, [Float]) throws -> Void)? = nil
    ) throws {
      guard (1...64).contains(maximumStreams) else {
        throw TTSError.invalidRequest("Invalid MOSS codec stream limit")
      }
      self.directory = directory
      self.residency = residency
      self.maximumStreams = maximumStreams
      self.diagnosticOutput = diagnosticOutput
      metadata = try JSONDecoder().decode(
        Metadata.self, from: Data(contentsOf: directory.appending(path: "metadata.json")))
      self.computePolicy = computePolicy ?? metadata.preferred_compute_unit_kind ?? .neuralEngine
      let original =
        metadata.schema_version == 1 && metadata.sample_rate == 24000 && metadata.codebooks == 32
        && metadata.groups.count == 17 && metadata.channels == nil
        && metadata.initial_patch_size == nil
      let stereo =
        metadata.schema_version == 2 && metadata.sample_rate == 48000 && metadata.codebooks == 12
        && metadata.channels == 2 && metadata.downsample_rate == 3840 && metadata.groups.count == 23
        && metadata.preferred_compute_unit_kind != nil && metadata.initial_patch_size == nil
      let nano =
        metadata.schema_version == 3 && metadata.sample_rate == 48000 && metadata.codebooks == 16
        && metadata.channels == 2 && metadata.downsample_rate == 3840 && metadata.groups.count == 4
        && metadata.initial_patch_size == 4 && metadata.preferred_compute_unit_kind != nil
      guard original || stereo || nano, metadata.model_family == "moss_audio_tokenizer_decoder",
        metadata.codebook_size == 1024, (1...125).contains(metadata.chunk_frames),
        Set(metadata.groups.map(\.name)).count == metadata.groups.count,
        !nano || Set(metadata.groups.map(\.stage)) == Set([1, 3, 5, 7])
      else {
        throw TTSError.invalidRequest("Unsupported MOSS codec metadata")
      }
      for g in metadata.groups {
        let allowedStages = nano ? [1, 3, 5, 7] : original ? [0, 2, 4, 6] : [0, 2, 4, 6, 8, 10]
        let windows =
          nano
          ? [500, 800, 1200, 1600]
          : original ? [125, 250, 500, 1000] : [125, 250, 400, 400, 400, 400]
        guard allowedStages.contains(g.stage) else {
          throw TTSError.invalidRequest("Invalid MOSS codec stage")
        }
        let layers = nano ? [4, 2, 2, 4][g.stage / 2] : 4
        guard allowedStages.contains(g.stage), g.layers == layers, g.channels == g.heads * 64,
          !nano || g.channels == 256 && g.group == 0,
          g.positions == metadata.chunk_frames * (nano ? 4 : 1) * (1 << (g.stage / 2)),
          g.cache_capacity >= g.window, g.window == windows[g.stage / 2],
          g.name == "codec-\(g.stage)-\(g.group)"
        else { throw TTSError.invalidRequest("Invalid MOSS codec group") }
        _ = try CoreAIModelAsset.required(in: directory, named: g.name)
      }
      tensors = try JSONDecoder().decode(
        [String: Tensor].self, from: Data(contentsOf: directory.appending(path: "boundary.json")))
      weights = try ParakeetFeatures.floats(directory.appending(path: "boundary.f32"))
      guard
        tensors.values.allSatisfy({
          $0.offset >= 0 && $0.count > 0 && $0.offset <= weights.count - $0.count
            && $0.shape.allSatisfy({ $0 > 0 && $0 < 100000 }) && $0.shape.reduce(1, *) == $0.count
        })
      else {
        throw TTSError.invalidRequest("Invalid MOSS boundary weight ranges")
      }
    }

    public func prepare() async throws {
      guard !busy else { throw TTSError.busy }
      busy = true
      defer { busy = false }
      if prepared && residency != .resident { return }
      try await load()
      prepared = true
      if residency != .resident { functions.removeAll() }
    }
    public func unload() async throws {
      guard !busy else { throw TTSError.busy }
      streams.removeAll()
      functions.removeAll()
    }
    /// Keeps small per-stream causal history while releasing the model weights.
    public func releaseWeights() throws {
      guard !busy else { throw TTSError.busy }
      functions.removeAll()
    }

    public func beginStream() throws -> MOSSCodecStreamID {
      guard !busy else { throw TTSError.busy }
      guard streams.count < maximumStreams else {
        throw TTSError.invalidRequest("MOSS codec stream limit reached")
      }
      let id = MOSSCodecStreamID()
      streams[id] = makeState()
      return id
    }

    /// Appends complete code frames and keeps attention caches/absolute positions.
    /// A failed or cancelled append invalidates this stream's partially updated state.
    public func append(codes: [Int32], to stream: MOSSCodecStreamID) async throws -> [Float] {
      guard !busy else { throw TTSError.busy }
      try validate(codes)
      guard codes.count / metadata.codebooks <= metadata.chunk_frames,
        var state = streams.removeValue(forKey: stream)
      else {
        throw TTSError.invalidRequest("Unknown MOSS codec stream or oversized block")
      }
      busy = true
      defer { busy = false }
      let pcm = try await render(codes: codes, state: &state)
      streams[stream] = state
      return pcm
    }

    public func endStream(_ stream: MOSSCodecStreamID) throws {
      guard !busy else { throw TTSError.busy }
      streams.removeValue(forKey: stream)
    }

    private func makeState() -> StreamState {
      var caches: [String: Cache] = [:]
      for group in metadata.groups {
        let zero = [Float16](
          repeating: 0, count: group.channels * group.layers * group.cache_capacity)
        caches[group.name] = Cache(keys: zero, values: zero)
      }
      return StreamState(caches: caches)
    }

    private func validate(_ codes: [Int32]) throws {
      guard !codes.isEmpty, codes.count.isMultiple(of: metadata.codebooks),
        codes.allSatisfy({ (0..<1024).contains($0) })
      else {
        throw TTSError.invalidRequest("Invalid MOSS audio code sequence")
      }
    }
    private func load() async throws {
      for group in metadata.groups where functions[group.name] == nil {
        try await load(group)
        if residency == .perGroup { functions.removeValue(forKey: group.name) }
      }
    }
    private func load(_ group: Group) async throws {
      guard functions[group.name] == nil else { return }
      try Task.checkCancellation()
      let options: SpecializationOptions
      switch computePolicy {
      case .neuralEngine: options = .init(preferredComputeUnitKind: .neuralEngine)
      case .gpu: options = .init(preferredComputeUnitKind: .gpu)
      case .cpu: options = .cpuOnly
      }
      let loaded = try await CoreAIModelAsset.loadFunctions(
        asset: CoreAIModelAsset.required(in: directory, named: group.name),
        options: options, names: ["main"], onRetry: { _ in })
      functions[group.name] = loaded["main"]
    }

    /// Codes are frame-major with the bundle's declared codebook count. Each
    /// call is independent; chunks retain the native attention windows.
    public func decode(codes: [Int32]) async throws -> [Float] {
      guard !busy else { throw TTSError.busy }
      try validate(codes)
      busy = true
      defer { busy = false }
      var state = makeState()
      return try await render(codes: codes, state: &state)
    }

    private func render(codes: [Int32], state: inout StreamState) async throws -> [Float] {
      defer { if residency != .resident { functions.removeAll() } }
      if residency != .perGroup { try await load() }
      var pcm: [Float] = []
      for begin in stride(from: 0, to: codes.count / metadata.codebooks, by: metadata.chunk_frames)
      {
        try Task.checkCancellation()
        let count = min(metadata.chunk_frames, codes.count / metadata.codebooks - begin)
        var hidden = try latent(
          Array(codes[begin * metadata.codebooks..<(begin + count) * metadata.codebooks]))
        var frames = count
        if let patch = metadata.initial_patch_size {
          hidden = try Self.unpatch(hidden, frames: frames, patch: patch)
          frames *= patch
        }
        for stage in stages {
          hidden = try project("decoder.\(stage).input_proj", hidden, frames: frames)
          try diagnosticOutput?("block-\(begin)-stage-\(stage)-input", hidden)
          let offset = state.offsets[stage, default: 0]
          for group in metadata.groups where group.stage == stage {
            if residency == .perGroup { try await load(group) }
            guard var cache = state.caches.removeValue(forKey: group.name),
              let function = functions[group.name]
            else {
              throw TTSError.invalidRequest("Missing MOSS codec state")
            }
            let t = group.positions
            let capacity = group.cache_capacity
            var packed = [Float16](repeating: 0, count: group.channels * t)
            for c in 0..<group.channels {
              for p in 0..<frames { packed[c * t + p] = Float16(hidden[c * frames + p]) }
            }
            var cosine = [Float16](repeating: 0, count: 64 * t)
            var sine = cosine
            for d in 0..<64 {
              for p in 0..<t {
                let angle = Float(p + offset) * Float(pow(10000, -Double(d % 32) / 32))
                cosine[d * t + p] = Float16(cosf(angle))
                sine[d * t + p] = Float16(sinf(angle))
              }
            }
            var mask = [Float16](repeating: -40000, count: (capacity + t) * t)
            for k in 0..<(capacity + t) {
              for q in 0..<t {
                let position = k < capacity ? offset - cache.used + k : offset + k - capacity
                let valid = k < capacity ? k < cache.used : k - capacity < frames
                let delta = offset + q - position
                if valid && delta >= 0 && delta < group.window { mask[k * t + q] = 0 }
              }
            }
            let interval = signposter.beginInterval(
              "MOSS codec group", id: signposter.makeSignpostID(), "\(group.name,privacy:.public)")
            defer { signposter.endInterval("MOSS codec group", interval) }
            var output = try await function.run(inputs: [
              "hidden": Self.array(packed, [1, group.channels, 1, t]),
              "cos": Self.array(cosine, [1, 64, 1, t]), "sin": Self.array(sine, [1, 64, 1, t]),
              "mask": Self.array(mask, [1, capacity + t, 1, t]),
              "keys": Self.array(cache.keys, [1, group.channels * group.layers, 1, capacity]),
              "values": Self.array(cache.values, [1, group.channels * group.layers, 1, capacity]),
            ])
            guard let h = output.remove("hidden")?.ndArray,
              let k = output.remove("next_keys")?.ndArray,
              let v = output.remove("next_values")?.ndArray
            else { throw TTSError.invalidRequest("Missing MOSS codec output") }
            let flat = Self.values(h)
            hidden = (0..<group.channels).flatMap { c in
              flat[c * t..<c * t + frames].map(Float.init)
            }
            try diagnosticOutput?("block-\(begin)-\(group.name)", hidden)
            let kept = min(group.window, cache.used + frames)
            Self.advance(
              &cache.keys, added: Self.values(k), channels: group.channels * group.layers,
              capacity: capacity, used: cache.used, stride: t, frames: frames, kept: kept)
            Self.advance(
              &cache.values, added: Self.values(v), channels: group.channels * group.layers,
              capacity: capacity, used: cache.used, stride: t, frames: frames, kept: kept)
            cache.used = kept
            state.caches[group.name] = cache
            if residency == .perGroup { functions.removeValue(forKey: group.name) }
          }
          hidden = try project("decoder.\(stage).output_proj", hidden, frames: frames)
          let patch = stage == stages.last ? 240 : 2
          hidden = try Self.unpatch(hidden, frames: frames, patch: patch)
          state.offsets[stage] = offset + frames
          frames *= patch
        }
        let samplesPerFrame = (metadata.downsample_rate ?? 1920) * channels
        guard hidden.count == count * samplesPerFrame, hidden.allSatisfy(\.isFinite) else {
          throw TTSError.invalidRequest("Invalid MOSS waveform")
        }
        pcm.append(contentsOf: hidden)
      }
      return pcm
    }

    private static func unpatch(_ input: [Float], frames: Int, patch: Int) throws -> [Float] {
      guard frames > 0, patch > 0, input.count.isMultiple(of: frames * patch) else {
        throw TTSError.invalidRequest("Invalid codec patch layout")
      }
      let channels = input.count / frames / patch
      var result = [Float](repeating: 0, count: input.count)
      for c in 0..<channels {
        for t in 0..<frames {
          for p in 0..<patch {
            result[c * frames * patch + t * patch + p] = input[(c * patch + p) * frames + t]
          }
        }
      }
      return result
    }

    private func tensor(_ name: String) throws -> Tensor {
      guard let result = tensors[name] else {
        throw TTSError.invalidRequest("Missing MOSS boundary tensor \(name)")
      }
      return result
    }
    private func project(_ name: String, _ input: [Float], frames: Int) throws -> [Float] {
      guard let matrix = tensors[name + ".weight"] else { return input }
      let columns = input.count / frames
      guard matrix.shape.count == 2, matrix.shape[1] == columns else {
        throw TTSError.invalidRequest("Invalid MOSS projection shape")
      }
      let rows = matrix.shape[0]
      var result = [Float](repeating: 0, count: rows * frames)
      weights.withUnsafeBufferPointer { w in
        stt_sgemm(
          false, false, Int32(rows), Int32(frames), Int32(columns), 1,
          w.baseAddress! + matrix.offset, Int32(columns), input, Int32(frames), 0, &result,
          Int32(frames))
      }
      if let bias = tensors[name + ".bias"] {
        for c in 0..<rows {
          for t in 0..<frames { result[c * frames + t] += weights[bias.offset + c] }
        }
      }
      return result
    }
    private func latent(_ codes: [Int32]) throws -> [Float] {
      let frames = codes.count / metadata.codebooks
      var hidden = [Float](repeating: 0, count: 512 * frames)
      for index in 0..<metadata.codebooks {
        let name = "quantizer.quantizers.\(index)"
        let book = try tensor(name + ".codebook.weight")
        let dimension = book.shape[1]
        var lookup = [Float](repeating: 0, count: dimension * frames)
        for d in 0..<dimension {
          for t in 0..<frames {
            lookup[d * frames + t] =
              weights[book.offset + Int(codes[t * metadata.codebooks + index]) * dimension + d]
          }
        }
        let projected = try project(name + ".out_proj", lookup, frames: frames)
        guard projected.count == hidden.count else {
          throw TTSError.invalidRequest("Invalid MOSS quantizer width")
        }
        for i in hidden.indices { hidden[i] += projected[i] }
      }
      return try project("quantizer.output_proj", hidden, frames: frames)
    }
    private static func advance(
      _ cache: inout [Float16], added: [Float16], channels: Int, capacity: Int,
      used: Int, stride: Int, frames: Int, kept: Int
    ) {
      let start = used + frames - kept
      for c in 0..<channels {
        for p in 0..<kept {
          let source = start + p
          cache[c * capacity + p] =
            source < used ? cache[c * capacity + source] : added[c * stride + source - used]
        }
      }
    }
    private static func array(_ values: [Float16], _ shape: [Int]) -> NDArray {
      var array = NDArray(shape: shape, scalarType: .float16)
      var view = array.mutableView(as: Float16.self)
      values.withUnsafeBufferPointer { view.copyElements(fromContentsOf: $0) }
      return array
    }
    private static func values(_ array: NDArray) -> [Float16] {
      array.view(as: Float16.self).withUnsafePointer { p, shape, stride in
        var values: [Float16] = []
        for b in 0..<shape[0] {
          for c in 0..<shape[1] {
            for h in 0..<shape[2] {
              for t in 0..<shape[3] {
                values.append(p[b * stride[0] + c * stride[1] + h * stride[2] + t * stride[3]])
              }
            }
          }
        }
        return values
      }
    }
  }
#endif
