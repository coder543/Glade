import Foundation
import Glade
import MLX
import MLXNN

/// Native Swift implementation of the qualified quantized Qwen3/MOSS path.
/// MLX arrays never cross this runtime's actor boundary.
final class MOSSLanguage {
  struct Configuration: Decodable {
    struct Language: Decodable {
      let hidden_size, intermediate_size, num_hidden_layers, num_attention_heads: Int
      let num_key_value_heads, head_dim, max_position_embeddings, vocab_size: Int
      let pad_token_id, eos_token_id: Int
      let rms_norm_eps, rope_theta: Float
    }
    let language_config: Language
    let n_vq, audio_vocab_size, audio_pad_code: Int
    var pad_token_id: Int { language_config.pad_token_id }
    var im_end_token_id: Int { language_config.eos_token_id }
    let audio_start_token_id, audio_end_token_id, audio_assistant_gen_slot_token_id,
      audio_assistant_delay_slot_token_id: Int
  }
  struct Quantization: Decodable {
    let group_size, bits: Int
    let mode: String
  }
  struct Packing: Decodable { let modules: [String: Quantization] }
  struct Linear {
    var weight, scales, biases: MLXArray
    let bits, group: Int
    func callAsFunction(_ x: MLXArray) -> MLXArray {
      quantizedMM(x, weight, scales: scales, biases: biases, groupSize: group, bits: bits)
    }
    func embedding(_ ids: MLXArray) -> MLXArray {
      dequantized(
        weight.take(ids, axis: 0), scales: scales.take(ids, axis: 0),
        biases: biases.take(ids, axis: 0), groupSize: group, bits: bits)
    }
    static func merged(_ values: [Linear]) -> Linear {
      precondition(values.allSatisfy { $0.bits == values[0].bits && $0.group == values[0].group })
      let result = Linear(
        weight: concatenated(values.map(\.weight)), scales: concatenated(values.map(\.scales)),
        biases: concatenated(values.map(\.biases)), bits: values[0].bits, group: values[0].group)
      eval(result.weight, result.scales, result.biases)
      return result
    }
  }
  struct Layer {
    let qkv, out, gateUp, down: Linear
    let norm1, norm2, qNorm, kNorm: MLXArray
  }
  struct LayerCache {
    var keys, values: MLXArray?
    mutating func append(keys newKeys: MLXArray, values newValues: MLXArray, at start: Int) {
      let end = start + newKeys.dim(2)
      if keys == nil || keys!.dim(2) < end {
        let capacity = (end + 255) / 256 * 256
        let addition = capacity - (keys?.dim(2) ?? 0)
        let shape = [newKeys.dim(0), newKeys.dim(1), addition, newKeys.dim(3)]
        // MLXArray is a mutable reference. K and V must own distinct
        // array objects, including before their first slice updates.
        let keyZeros = MLXArray.zeros(shape, dtype: newKeys.dtype)
        let valueZeros = MLXArray.zeros(shape, dtype: newValues.dtype)
        keys = keys.map { concatenated([$0, keyZeros], axis: 2) } ?? keyZeros
        values = values.map { concatenated([$0, valueZeros], axis: 2) } ?? valueZeros
      }
      keys![0..., 0..., start..<end, 0...] = newKeys
      values![0..., 0..., start..<end, 0...] = newValues
    }
    func fork(prefix: Int) -> LayerCache {
      LayerCache(
        keys: keys![0..., 0..., 0..<prefix, 0...], values: values![0..., 0..., 0..<prefix, 0...])
    }
  }
  struct Cache {
    var layers: [LayerCache]
    var length = 0
    var padding: [Int]
    var offset: MLXArray { MLXArray(padding.map { Int32(length - $0) }) }
  }
  struct Generated: Sendable {
    let codes: [Int32]
    let positions: Int
    let completed: Bool
  }
  struct GenerationState {
    var length = 0
    var delay: Int?
    var audio = false
    var rows: [[Int32]] = []
    var completed = false
  }
  let configuration: Configuration
  private let prefillChunkSize: Int
  private let embedding: Linear
  private let audioEmbeddings: [MLXArray]
  private let finalNorm: MLXArray
  private let layers: [Layer]
  private let textHead, controlHead, audioHead: Linear
  private var cachedPromptRows: [Int32] = []
  private var cachedPromptState: Cache?
  private var cachedPromptHidden: MLXArray?
  struct PromptState {
    let rows: [Int32]
    let cache: Cache?
    let hidden: MLXArray?
  }
  func savedPrompt() -> PromptState {
    PromptState(rows: cachedPromptRows, cache: cachedPromptState, hidden: cachedPromptHidden)
  }
  func restorePrompt(_ state: PromptState) {
    cachedPromptRows = state.rows
    cachedPromptState = state.cache
    cachedPromptHidden = state.hidden
  }

  var weightBytes: [String: UInt64] {
    func bytes(_ value: Linear) -> Int {
      value.weight.nbytes + value.scales.nbytes + value.biases.nbytes
    }
    let transformer =
      layers.reduce(0) { sum, layer in
        sum + [layer.qkv, layer.out, layer.gateUp, layer.down].reduce(0) { $0 + bytes($1) }
          + [layer.norm1, layer.norm2, layer.qNorm, layer.kNorm].reduce(0) { $0 + $1.nbytes }
      } + finalNorm.nbytes
    return [
      "weights_transformer_bytes": UInt64(transformer),
      "weights_text_embedding_bytes": UInt64(bytes(embedding)),
      "weights_text_head_bytes": UInt64(bytes(textHead)),
      "weights_audio_head_bytes": UInt64(bytes(audioHead)),
      "weights_control_head_bytes": UInt64(bytes(controlHead)),
      "weights_audio_embedding_bytes": UInt64(audioEmbeddings.reduce(0) { $0 + $1.nbytes }),
    ]
  }
  var sharedPromptBytes: Int {
    cachedPromptState?.layers.reduce(0) { $0 + ($1.keys?.nbytes ?? 0) + ($1.values?.nbytes ?? 0) }
      ?? 0
  }
  func discardSharedPrompt() {
    cachedPromptRows = []
    cachedPromptState = nil
    cachedPromptHidden = nil
  }

  init(directory: URL, prefillChunkSize: Int = 128) throws {
    guard (1...128).contains(prefillChunkSize) else {
      throw MOSSError.invalidBundle("Invalid prefill chunk size")
    }
    self.prefillChunkSize = prefillChunkSize
    let decoder = JSONDecoder()
    configuration = try decoder.decode(
      Configuration.self, from: Data(contentsOf: directory.appending(path: "config.json")))
    let c = configuration
    let a = c.language_config
    guard a.hidden_size == 4096, a.num_hidden_layers == 36, a.num_attention_heads == 32,
      a.num_key_value_heads == 8, a.head_dim == 128, a.intermediate_size == 12288,
      c.n_vq == 32, c.audio_vocab_size == 1024, c.audio_pad_code == 1024,
      a.max_position_embeddings == 40960
    else { throw MOSSError.invalidBundle("unsupported language architecture") }
    if FileManager.default.fileExists(
      atPath: directory.appending(path: MOSSMappedWeights.manifestName).path)
    {
      let mapped = try MOSSMappedWeights(directory: directory)
      func matrix(_ name: String, input: Int, output: Int, bits: Int = 4) throws -> Linear {
        guard mapped.manifest.linears[name] == bits else {
          throw MOSSError.invalidBundle("mapped quantization mismatch")
        }
        return try Linear(
          weight: mapped.array(
            name + ".weight", shape: [output, input * bits / 32], dtype: .uint32),
          scales: mapped.array(name + ".scales", shape: [output, input / 64], dtype: .float16),
          biases: mapped.array(name + ".biases", shape: [output, input / 64], dtype: .float16),
          bits: bits, group: 64)
      }
      embedding = try matrix("embedding", input: 4096, output: a.vocab_size)
      textHead = try matrix("textHead", input: 4096, output: a.vocab_size)
      controlHead = try matrix("controlHead", input: 4096, output: 2)
      audioHead = try matrix("audioHead", input: 4096, output: 32 * 1025, bits: 8)
      finalNorm = try mapped.array("finalNorm", shape: [4096], dtype: .float16)
      audioEmbeddings = try (0..<32).map {
        try mapped.array("audioEmbedding.\($0)", shape: [1025, 4096], dtype: .float16)
      }
      layers = try (0..<36).map { index in
        let p = "layer.\(index)."
        return try Layer(
          qkv: matrix(p + "qkv", input: 4096, output: 6144),
          out: matrix(p + "out", input: 4096, output: 4096),
          gateUp: matrix(p + "gateUp", input: 4096, output: 24576),
          down: matrix(p + "down", input: 12288, output: 4096),
          norm1: mapped.array(p + "norm1", shape: [4096], dtype: .float16),
          norm2: mapped.array(p + "norm2", shape: [4096], dtype: .float16),
          qNorm: mapped.array(p + "qNorm", shape: [128], dtype: .float16),
          kNorm: mapped.array(p + "kNorm", shape: [128], dtype: .float16))
      }
      return
    }
    let packing = try decoder.decode(
      Packing.self, from: Data(contentsOf: directory.appending(path: "packing.json")))
    var weights: [String: MLXArray] = [:]
    for file in try FileManager.default.contentsOfDirectory(
      at: directory, includingPropertiesForKeys: nil
    )
    .filter({ $0.lastPathComponent.hasPrefix("tensor-") && $0.pathExtension == "safetensors" })
    .sorted(by: { $0.path < $1.path }) {
      try Task.checkCancellation()
      let shard = try loadArrays(url: file)
      eval(Array(shard.values))  // Release lazy file readers before opening more shards.
      for (name, tensor) in shard { weights[name] = tensor }
    }
    func take(_ name: String) throws -> MLXArray {
      guard let value = weights.removeValue(forKey: name) else {
        throw MOSSError.invalidBundle("missing \(name)")
      }
      return value
    }
    func linear(_ name: String, scale: Float = 1) throws -> Linear {
      guard let q = packing.modules[name], [4, 8].contains(q.bits), q.group_size == 64,
        q.mode == "affine"
      else {
        throw MOSSError.invalidBundle("unsupported quantization for \(name)")
      }
      let result = try Linear(
        weight: take(name + ".weight"), scales: take(name + ".scales") * scale,
        biases: take(name + ".biases") * scale, bits: q.bits, group: q.group_size)
      eval(result.scales, result.biases)
      return result
    }
    embedding = try linear("language_model.embed_tokens")
    audioEmbeddings = try (0..<32).map { try take("emb_ext.\($0).weight") }
    finalNorm = try take("language_model.norm.weight")
    var blocks: [Layer] = []
    for index in 0..<36 {
      let p = "language_model.layers.\(index)."
      blocks.append(
        try Layer(
          qkv: .merged([
            linear(p + "self_attn.q_proj"), linear(p + "self_attn.k_proj"),
            linear(p + "self_attn.v_proj"),
          ]),
          out: linear(p + "self_attn.o_proj", scale: 1 / 8),
          gateUp: .merged([linear(p + "mlp.gate_proj"), linear(p + "mlp.up_proj")]),
          down: linear(p + "mlp.down_proj", scale: 32),
          norm1: take(p + "input_layernorm.weight"),
          norm2: take(p + "post_attention_layernorm.weight"),
          qNorm: take(p + "self_attn.q_norm.weight"), kNorm: take(p + "self_attn.k_norm.weight")))
      Memory.clearCache()
    }
    layers = blocks
    textHead = try linear("lm_heads.0")
    let ids = MLXArray([
      Int32(c.audio_assistant_gen_slot_token_id), Int32(c.audio_assistant_delay_slot_token_id),
    ])
    controlHead = Linear(
      weight: textHead.weight.take(ids, axis: 0), scales: textHead.scales.take(ids, axis: 0),
      biases: textHead.biases.take(ids, axis: 0), bits: textHead.bits, group: textHead.group)
    audioHead = try .merged((1...32).map { try linear("lm_heads.\($0)") })
    eval(audioEmbeddings, finalNorm, controlHead.weight, controlHead.scales, controlHead.biases)
  }

  func exportMapped(to directory: URL, source: URL) throws {
    var arrays: [(String, MLXArray)] = []
    var linears: [String: Int] = [:]
    func append(_ name: String, _ value: Linear) {
      linears[name] = value.bits
      arrays += [
        (name + ".weight", value.weight), (name + ".scales", value.scales),
        (name + ".biases", value.biases),
      ]
    }
    append("embedding", embedding)
    append("textHead", textHead)
    append("controlHead", controlHead)
    append("audioHead", audioHead)
    arrays.append(("finalNorm", finalNorm))
    for (i, value) in audioEmbeddings.enumerated() { arrays.append(("audioEmbedding.\(i)", value)) }
    for (i, layer) in layers.enumerated() {
      let p = "layer.\(i)."
      append(p + "qkv", layer.qkv)
      append(p + "out", layer.out)
      append(p + "gateUp", layer.gateUp)
      append(p + "down", layer.down)
      arrays += [
        (p + "norm1", layer.norm1), (p + "norm2", layer.norm2), (p + "qNorm", layer.qNorm),
        (p + "kNorm", layer.kNorm),
      ]
    }
    try MOSSMappedWeights.write(directory: directory, arrays: arrays, linears: linears)
    for name in ["config.json", "tokenizer.json"] {
      try FileManager.default.copyItem(
        at: source.appending(path: name), to: directory.appending(path: name))
    }
  }

  func emptyCache(batch: Int = 1) -> Cache {
    Cache(
      layers: (0..<layers.count).map { _ in LayerCache() },
      padding: Array(repeating: 0, count: batch))
  }

  func hidden(_ rows: MLXArray, cache: inout Cache) -> MLXArray {
    let batch = rows.dim(0)
    let count = rows.dim(1)
    let c = configuration.language_config
    let flatText = rows[0..., 0..., 0].reshaped(-1)
    var x = embedding.embedding(flatText).reshaped(batch, count, 4096)
    for index in 0..<32 {
      x =
        x
        + audioEmbeddings[index].take(rows[0..., 0..., index + 1].reshaped(-1), axis: 0).reshaped(
          batch, count, 4096)
    }
    x = x / 8
    let end = cache.length + count
    let queries = MLXArray(cache.length..<end).reshaped(1, 1, count, 1)
    let keys = MLXArray(0..<end).reshaped(1, 1, 1, end)
    let padding = MLXArray(cache.padding.map(Int32.init)).reshaped(batch, 1, 1, 1)
    let mask: MLXArray? =
      count == 1 && cache.padding.allSatisfy({ $0 == 0 }) ? nil : (keys .<= queries)
      .&& (keys .>= padding)
    let offset = cache.offset
    for (index, layer) in layers.enumerated() {
      let qkv = layer.qkv(rmsNorm(x, weight: layer.norm1, eps: c.rms_norm_eps / 64))
      var q = rmsNorm(
        qkv[0..., 0..., 0..<4096].reshaped(batch, count, 32, 128), weight: layer.qNorm,
        eps: c.rms_norm_eps
      ).transposed(0, 2, 1, 3)
      var k = rmsNorm(
        qkv[0..., 0..., 4096..<5120].reshaped(batch, count, 8, 128), weight: layer.kNorm,
        eps: c.rms_norm_eps
      ).transposed(0, 2, 1, 3)
      let v = qkv[0..., 0..., 5120..<6144].reshaped(batch, count, 8, 128).transposed(0, 2, 1, 3)
      q = MLXFast.RoPE(
        q, dimensions: 128, traditional: false, base: c.rope_theta, scale: 1, offset: offset)
      k = MLXFast.RoPE(
        k, dimensions: 128, traditional: false, base: c.rope_theta, scale: 1, offset: offset)
      var state = cache.layers[index]
      state.append(keys: k, values: v, at: cache.length)
      let attended = MLXFast.scaledDotProductAttention(
        queries: q, keys: state.keys![0..., 0..., 0..<end, 0...],
        values: state.values![0..., 0..., 0..<end, 0...], scale: 1 / sqrt(128), mask: mask)
      x = x + layer.out(attended.transposed(0, 2, 1, 3).reshaped(batch, count, 4096))
      let gu = layer.gateUp(rmsNorm(x, weight: layer.norm2, eps: c.rms_norm_eps / 64))
      x = x + layer.down(silu(gu[0..., 0..., 0..<12288]) * (gu[0..., 0..., 12288..<24576] / 256))
      cache.layers[index] = state
    }
    cache.length = end
    return rmsNorm(x, weight: finalNorm, eps: c.rms_norm_eps / 64)
  }

  func prefill(_ tokens: [Int32]) throws -> (MLXArray, Cache) {
    let rows = tokens.flatMap { [$0] + Array(repeating: Int32(1024), count: 32) }
    return try prefillRows(rows)
  }
  func prefillRows(_ rows: [Int32]) throws -> (MLXArray, Cache) {
    return try MOSSBackend.perform("Preparing speech prompt") {
      var cache = emptyCache()
      var last: MLXArray?
      let positions = rows.count / 33
      var matched = 0
      while matched < min(rows.count, cachedPromptRows.count),
        rows[matched] == cachedPromptRows[matched]
      { matched += 1 }
      var prefix = matched / 33
      if prefix == positions, rows.count == cachedPromptRows.count, let cachedPromptState,
        let cachedPromptHidden
      {
        return (
          cachedPromptHidden,
          Cache(
            layers: cachedPromptState.layers.map { $0.fork(prefix: prefix) }, length: prefix,
            padding: [0])
        )
      }
      if prefix == positions { prefix = max(0, prefix - 1) }
      if prefix > 0, let cachedPromptState {
        cache = Cache(
          layers: cachedPromptState.layers.map { $0.fork(prefix: prefix) }, length: prefix,
          padding: [0])
      }
      for start in stride(from: prefix, to: positions, by: prefillChunkSize) {
        try Task.checkCancellation()
        let count = min(prefillChunkSize, positions - start)
        last = try MOSSBackend.perform("Preparing speech prompt") {
          let result = hidden(
            MLXArray(Array(rows[start * 33..<(start + count) * 33]), [1, count, 33]), cache: &cache)
          let selected = result[0..., (count - 1)..<count, 0...]
          eval(selected, cache.layers.compactMap(\.keys), cache.layers.compactMap(\.values))
          return selected
        }
      }
      guard let last else { throw MOSSError.invalidBundle("empty prompt") }
      let retained = min(1024, positions)
      cachedPromptRows = Array(rows.prefix(retained * 33))
      cachedPromptState = Cache(
        layers: cache.layers.map { $0.fork(prefix: retained) }, length: retained, padding: [0])
      cachedPromptHidden = retained == positions ? last : nil
      return (last, cache)
    }
  }

  func merge(_ caches: [Cache]) throws -> Cache {
    var inputs = caches
    return try mergeReleasingInputs(&inputs)
  }
  private func mergeReleasingInputs(_ caches: inout [Cache]) throws -> Cache {
    if caches.count == 1 { return caches.removeFirst() }
    let length = caches.map(\.length).max()!
    let batch = caches.reduce(0) { $0 + $1.padding.count }
    var result = emptyCache(batch: batch)
    result.length = length
    result.padding = caches.flatMap { cache in cache.padding.map { $0 + length - cache.length } }
    for layer in layers.indices {
      let keys = MLXArray.zeros([batch, 8, (length + 255) / 256 * 256, 128], dtype: .float16)
      let values = MLXArray.zeros(keys.shape, dtype: .float16)
      var index = 0
      for cache in caches {
        let first = length - cache.length
        let next = index + cache.padding.count
        keys[index..<next, 0..., first..<length, 0...] =
          cache.layers[layer].keys![0..., 0..., 0..<cache.length, 0...]
        values[index..<next, 0..., first..<length, 0...] =
          cache.layers[layer].values![0..., 0..., 0..<cache.length, 0...]
        index = next
      }
      try MOSSBackend.perform("Combining speech histories") { eval(keys, values) }
      // Retire old per-layer buffers immediately. Keeping the complete
      // old rectangle until all 36 replacements exist doubles KV peaks.
      for index in caches.indices { caches[index].layers[layer] = LayerCache() }
      result.layers[layer] = LayerCache(keys: keys, values: values)
    }
    caches.removeAll()
    return result
  }

  private func compact(_ cache: inout Cache, keep: [Int]) {
    let ids = MLXArray(keep.map(Int32.init))
    cache.padding = keep.map { cache.padding[$0] }
    let removed = cache.padding.min()!
    for i in cache.layers.indices {
      cache.layers[i].keys = cache.layers[i].keys!.take(ids, axis: 0)[0..., 0..., removed..., 0...]
      cache.layers[i].values =
        cache.layers[i].values!.take(ids, axis: 0)[0..., 0..., removed..., 0...]
    }
    cache.length -= removed
    cache.padding = cache.padding.map { $0 - removed }
  }

  func raggedBatchError(_ prompt: [Int32]) throws -> Float {
    let prompts = [Array(prompt.prefix(min(70, prompt.count))), prompt]
    let prepared = try prompts.map(prefill)
    var merged = try merge(prepared.map(\.1))
    let row = [Int32(configuration.audio_start_token_id)] + Array(repeating: Int32(1024), count: 32)
    let actual = hidden(MLXArray(row + row, [2, 1, 33]), cache: &merged)
    eval(actual)
    var independent: [MLXArray] = []
    for (_, original) in prepared {
      var cache = original
      let value = hidden(MLXArray(row, [1, 1, 33]), cache: &cache)
      eval(value)
      independent.append(value)
    }
    let expected = concatenated(independent).asType(.float32)
    let difference = actual.asType(.float32) - expected
    return sqrt((difference * difference).sum() / (expected * expected).sum()).item(Float.self)
  }

  private func sample(_ logits: MLXArray, topK: Int, topP: Float, random: MLXRandom.RandomState)
    throws -> [Int32]
  {
    try MOSSBackend.perform("Sampling speech tokens") {
      let (sorted, retained) = MOSSSampling.filtered(logits, topK: topK, topP: topP)
      let sampled = MLXRandom.categorical(retained, key: random).reshaped(-1, 1)
      return takeAlong(sorted, sampled, axis: -1).reshaped(-1).asArray(Int32.self)
    }
  }

  /// A session admits requests between decoding steps. Its tensor batch size
  /// always equals the number of real active streams, including after retirement.
  final class Session {
    struct Lane {
      let id, promptPositions, limit: Int
      var state = GenerationState()
      var nextAudioFrame = 0
    }
    struct AudioUpdate: Sendable {
      let id: Int
      let codes: [Int32]
    }
    struct SavedState {
      let random: MLXRandom.RandomState
      let cache: Cache?
      let hidden: MLXArray?
      let lanes: [Lane]
    }
    private let model: MOSSLanguage
    private let random: MLXRandom.RandomState
    private var cache: Cache?
    private var h: MLXArray?
    private(set) var lanes: [Lane] = []
    private var audioUpdates: [AudioUpdate] = []
    func takeAudioUpdates() -> [AudioUpdate] {
      let updates = audioUpdates
      audioUpdates.removeAll(keepingCapacity: true)
      return updates
    }
    var activeCount: Int { lanes.count }
    var activeIDs: [Int] { lanes.map(\.id) }
    var contextPositions: [Int] { lanes.map { $0.promptPositions + $0.state.rows.count } }
    var remainingPositions: [Int] { lanes.map { $0.limit - $0.state.rows.count } }
    var cacheBytes: Int {
      cache?.layers.reduce(0) { $0 + ($1.keys?.nbytes ?? 0) + ($1.values?.nbytes ?? 0) } ?? 0
    }
    init(model: MOSSLanguage, seed: UInt64) {
      self.model = model
      random = MLXRandom.RandomState(seed: seed)
    }
    init(model: MOSSLanguage, saved: SavedState) {
      self.model = model
      random = saved.random
      cache = saved.cache
      h = saved.hidden
      lanes = saved.lanes
    }
    func savedState() -> SavedState {
      SavedState(random: random, cache: cache, hidden: h, lanes: lanes)
    }
    func admit(id: Int, prompt: MOSSPrompt, limit: Int) throws {
      try MOSSBackend.perform("Admitting speech sequence") {
        guard !activeIDs.contains(id), prompt.positions > 0, limit > 0,
          prompt.positions + limit <= model.configuration.language_config.max_position_embeddings
        else {
          throw MOSSError.invalidBundle("prompt plus generation exceeds native context")
        }
        let prepared = try model.prefillRows(prompt.rows)
        if let previous = h, cache != nil {
          var inputs: [Cache] = []
          if let existing = cache { inputs.append(existing) }
          cache = nil
          inputs.append(prepared.1)
          cache = try model.mergeReleasingInputs(&inputs)
          h = concatenated([previous, prepared.0])
        } else {
          cache = prepared.1
          h = prepared.0
        }
        try MOSSBackend.perform("Admitting speech sequence") { eval(h!) }
        lanes.append(Lane(id: id, promptPositions: prompt.positions, limit: limit))
      }
    }
    func step(emitAudio: Bool = false) throws -> [(Int, Generated)] {
      return try MOSSBackend.perform("Generating speech") {
        guard var cache, var h, !lanes.isEmpty else { return [] }
        try Task.checkCancellation()
        self.cache = nil
        self.h = nil
        let c = model.configuration
        var control: [Int] = []
        var ordinary: [Int] = []
        var next = Array(repeating: Int32(c.pad_token_id), count: lanes.count)
        for lane in lanes.indices {
          let state = lanes[lane].state
          if let delay = state.delay, delay < 32 {
            next[lane] = Int32(c.audio_assistant_delay_slot_token_id)
          } else if state.delay == 32 {
            next[lane] = Int32(c.audio_end_token_id)
            lanes[lane].state.audio = false
          } else if state.audio {
            control.append(lane)
          } else {
            ordinary.append(lane)
          }
        }
        if !control.isEmpty {
          let scores =
            model.controlHead(h.take(MLXArray(control.map(Int32.init)), axis: 0))[0..., 0] / 1.5
          let chosen = try model.sample(scores, topK: 2, topP: 1, random: random)
          for (lane, choice) in zip(control, chosen) {
            next[lane] = Int32(
              choice == 0
                ? c.audio_assistant_gen_slot_token_id : c.audio_assistant_delay_slot_token_id)
          }
        }
        if !ordinary.isEmpty {
          let scores =
            model.textHead(h.take(MLXArray(ordinary.map(Int32.init)), axis: 0))[0..., 0] / 1.5
          for token in [
            c.pad_token_id, c.audio_assistant_gen_slot_token_id,
            c.audio_assistant_delay_slot_token_id, c.audio_end_token_id,
          ] {
            scores[0..., token] = MLXArray(-Float.infinity).asType(scores.dtype)
          }
          for (row, lane) in ordinary.enumerated() where lanes[lane].state.rows.count <= 32 {
            scores[row, c.im_end_token_id] = MLXArray(-Float.infinity).asType(scores.dtype)
          }
          for (lane, token) in zip(
            ordinary, try model.sample(scores, topK: 50, topP: 1, random: random))
          { next[lane] = token }
        }
        var rows = Array(
          repeating: Array(repeating: Int32(c.audio_pad_code), count: 33), count: lanes.count)
        var audioIndices: [Int32] = []
        var destinations: [(Int, Int)] = []
        for lane in lanes.indices {
          rows[lane][0] = next[lane]
          for codebook in 0..<32
          where lanes[lane].state.length > codebook
            && (lanes[lane].state.delay == nil || codebook >= lanes[lane].state.delay!)
          {
            audioIndices.append(Int32(lane * 32 + codebook))
            destinations.append((lane, codebook + 1))
          }
        }
        if !audioIndices.isEmpty {
          let scores =
            model.audioHead(h).reshaped(lanes.count * 32, 1025).take(
              MLXArray(audioIndices), axis: 0)[
              0..., 0..<1024] / 1.7
          for (position, token) in zip(
            destinations, try model.sample(scores, topK: 25, topP: 0.8, random: random))
          { rows[position.0][position.1] = token }
        }
        var keep: [Int] = []
        for lane in lanes.indices {
          let token = Int(next[lane])
          lanes[lane].state.rows.append(rows[lane])
          if token == c.audio_start_token_id { lanes[lane].state.audio = true }
          if [
            c.audio_start_token_id, c.audio_assistant_gen_slot_token_id,
            c.audio_assistant_delay_slot_token_id,
          ].contains(token) {
            lanes[lane].state.length += 1
          }
          if token == c.audio_end_token_id { lanes[lane].state.length = 0 }
          if lanes[lane].state.delay == nil && token == c.audio_assistant_delay_slot_token_id {
            lanes[lane].state.delay = 0
          }
          if let delay = lanes[lane].state.delay {
            lanes[lane].state.delay = delay + 1 > 32 ? nil : delay + 1
          }
          lanes[lane].state.completed = token == c.im_end_token_id
          if !lanes[lane].state.completed && lanes[lane].state.rows.count < lanes[lane].limit {
            keep.append(lane)
          }
        }
        var finished: [(Int, Generated)] = []
        if emitAudio {
          audioUpdates.removeAll(keepingCapacity: true)
          for lane in lanes.indices {
            let update = try MOSSCodeFrames.completed(
              rows: lanes[lane].state.rows,
              audioStartToken: Int32(c.audio_start_token_id), from: lanes[lane].nextAudioFrame)
            lanes[lane].nextAudioFrame = update.nextFrame
            if !update.codes.isEmpty {
              audioUpdates.append(AudioUpdate(id: lanes[lane].id, codes: update.codes))
            }
          }
        }
        for lane in lanes.indices where !keep.contains(lane) {
          finished.append((lanes[lane].id, try model.result(lanes[lane].state)))
        }
        if !keep.isEmpty {
          if keep.count < lanes.count { model.compact(&cache, keep: keep) }
          let input = MLXArray(keep.flatMap { rows[$0] }, [keep.count, 1, 33])
          lanes = keep.map { lanes[$0] }
          h = try MOSSBackend.perform("Generating speech") {
            let hidden = model.hidden(input, cache: &cache)
            eval(hidden)
            return hidden
          }
        } else {
          lanes.removeAll()
          self.cache = nil
          self.h = nil
        }
        if !lanes.isEmpty {
          self.cache = cache
          self.h = h
        }
        return finished

      }
    }
  }

  private func result(_ state: GenerationState) throws -> Generated {
    let codes = try MOSSCodeFrames.completed(
      rows: state.rows,
      audioStartToken: Int32(configuration.audio_start_token_id)
    ).codes
    return Generated(codes: codes, positions: state.rows.count, completed: state.completed)
  }

  func generate(
    prompts: [MOSSPrompt], limits: [Int], seed: UInt64,
    progress: (@Sendable (Int, Int) -> Void)?
  ) throws -> [Generated] {
    guard !prompts.isEmpty, prompts.count == limits.count else {
      throw MOSSError.invalidBundle("invalid batch")
    }
    let session = Session(model: self, seed: seed)
    for id in prompts.indices { try session.admit(id: id, prompt: prompts[id], limit: limits[id]) }
    var results: [Int: Generated] = [:]
    var steps = 0
    while session.activeCount > 0 {
      for (id, result) in try session.step() { results[id] = result }
      steps += 1
      if steps.isMultiple(of: 100) || session.activeCount == 0 {
        progress?(steps, session.activeCount)
      }
    }
    return prompts.indices.map { results[$0]! }
  }
}

enum MOSSSampling {
  static func filtered(_ logits: MLXArray, topK: Int, topP: Float) -> (MLXArray, MLXArray) {
    // This model keeps exactly k IDs, unlike Local/Nano's threshold ties.
    let sorted = argSort(-logits, axis: -1)[0..., 0..<min(topK, logits.dim(-1))]
    var retained = takeAlong(logits, sorted, axis: -1)
    if topP < 1 {
      let probabilities = softmax(retained, axis: -1)
      let before = probabilities.cumsum(axis: -1) - probabilities
      retained = which(before .<= topP, retained, -Float.infinity)
    }
    return (sorted, retained)
  }
}
