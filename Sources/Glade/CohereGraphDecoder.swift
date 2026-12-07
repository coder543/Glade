#if canImport(CoreAI)
  import CoreAI
  import Foundation

  public enum CohereDecoderPlacement: String, Sendable { case cpu, ane, gpu }

  struct CohereGraphDecoder {
    struct Configuration: Decodable {
      let batches: [Int]
      let frames: Int
      let cache: Int
      let precision: String
      let cache_layout: String
      let cache_buckets: [Int]?
      let self_cache_channels: Int?
      let cross_cache_channels: Int?
      let rope_theta: Double?
      var selfChannels: Int { self_cache_channels ?? 8192 }
      var cacheBuckets: [Int] { cache_buckets ?? [cache] }
    }
    let reuseOutputs: Bool
    let config: Configuration
    let crosses: [Int: InferenceFunction]
    let steps: [String: InferenceFunction]

    init(
      bundle: CohereModelBundle, placement: CohereDecoderPlacement, reuseOutputs: Bool = false,
      completedAssets: Int = 0,
      progress: (@Sendable (GranitePreparationProgress) async -> Void)? = nil
    ) async throws {
      self.reuseOutputs = reuseOutputs
      let directory = bundle.directory
      let config = try JSONDecoder().decode(
        Configuration.self,
        from: Data(contentsOf: directory.appendingPathComponent("decoder-graph.json")))
      self.config = config
      guard config.cache_layout == "time_contiguous", !config.batches.isEmpty,
        config.batches == Array(Set(config.batches)).sorted(),
        config.batches.allSatisfy({ (1...32).contains($0) }),
        (1...448).contains(config.frames), (16...bundle.decoderMaxPositions).contains(config.cache),
        config.cacheBuckets.last == config.cache,
        bundle.isV2
          ? config.self_cache_channels == bundle.decoderLayers * 512
            && config.cross_cache_channels == bundle.decoderLayers * 1024
            && config.rope_theta == 10000
          : config.self_cache_channels == nil && config.cross_cache_channels == nil
            && config.rope_theta == nil,
        !config.cacheBuckets.isEmpty,
        config.cacheBuckets == Array(Set(config.cacheBuckets)).sorted(),
        config.cacheBuckets.allSatisfy({ $0 >= 16 && $0 <= 1024 && $0 % 32 == 0 })
      else { throw GraniteError.invalidBundle("invalid Cohere graph decoder") }
      let options = SpecializationOptions(
        preferredComputeUnitKind: placement == .gpu ? .gpu : .neuralEngine)
      let total = completedAssets + 2
      let crossEntries = config.batches.map { "batch_\($0)" }
      let stepEntries = config.batches.flatMap { b in
        config.cacheBuckets.map { cache in
          config.cache_buckets == nil ? "batch_\(b)" : "batch_\(b)_cache_\(cache)"
        }
      }
      var prepared: [[String: InferenceFunction]] = []
      for (index, item) in [("decoder_cross", crossEntries), ("decoder_step", stepEntries)]
        .enumerated()
      {
        let (name, entries) = item
        let begin = ProcessInfo.processInfo.systemUptime
        await progress?(
          .init(
            asset: name, completedAssets: completedAssets + index, totalAssets: total,
            functionCount: entries.count, phase: .starting, seconds: 0))
        let loaded = try await CoreAIModelAsset.loadFunctions(
          asset: CoreAIModelAsset.required(in: directory, named: name), options: options,
          names: entries,
          onRetry: { detail in
            await progress?(
              .init(
                asset: name, completedAssets: completedAssets + index, totalAssets: total,
                functionCount: entries.count, phase: .retrying,
                seconds: ProcessInfo.processInfo.systemUptime - begin, detail: detail))
          })
        prepared.append(loaded)
        await progress?(
          .init(
            asset: name, completedAssets: completedAssets + index + 1, totalAssets: total,
            functionCount: entries.count, phase: .ready,
            seconds: ProcessInfo.processInfo.systemUptime - begin))
      }
      var c: [Int: InferenceFunction] = [:]
      var steps: [String: InferenceFunction] = [:]
      for b in config.batches {
        c[b] = prepared[0]["batch_\(b)"]
        for cache in config.cacheBuckets {
          let name = config.cache_buckets == nil ? "batch_\(b)" : "batch_\(b)_cache_\(cache)"
          steps["\(b)/\(cache)"] = prepared[1][name]
        }
      }
      crosses = c
      self.steps = steps
    }

    /// Copy all existing states exactly; newly addressable positions are zero.
    /// Public NDArray strides may contain padding, so a flat memcpy is invalid.
    static func growCache(_ source: NDArray, to capacity: Int) throws -> NDArray {
      let shape = source.view(as: Float16.self).withUnsafePointer { _, shape, _ in
        (0..<shape.count).map { shape[$0] }
      }
      guard shape.count == 4, shape[0] == 1, capacity > shape[3], capacity <= 1024 else {
        throw GraniteError.invalidBundle("invalid Cohere cache growth")
      }
      var result = NDArray(shape: [1, shape[1], shape[2], capacity], scalarType: .float16)
      let zeros = [Float16](repeating: 0, count: shape[1] * shape[2] * capacity)
      do {
        var view = result.mutableView(as: Float16.self)
        zeros.withUnsafeBufferPointer { view.copyElements(fromContentsOf: $0) }
      }
      source.view(as: Float16.self).withUnsafePointer { src, _, ss in
        result.mutableView(as: Float16.self).withUnsafeMutablePointer { dst, _, ds in
          for channel in 0..<shape[1] {
            for lane in 0..<shape[2] {
              let input = src + channel * ss[1] + lane * ss[2]
              let output = dst + channel * ds[1] + lane * ds[2]
              if ss[3] == 1 && ds[3] == 1 {
                output.update(from: input, count: shape[3])
              } else {
                for i in 0..<shape[3] { output[i * ds[3]] = input[i * ss[3]] }
              }
            }
          }
        }
      }
      return result
    }

    func decode(_ inputs: [CohereEncodedChunk], weights: CohereCPUDecoder, language: String)
      async throws -> [[Int]]
    {
      guard (1...32).contains(inputs.count),
        let b = config.batches.first(where: { $0 >= inputs.count }),
        let prompt = weights.prompts[language],
        inputs.allSatisfy({
          $0.frames > 0 && $0.frames <= $0.capacity && $0.capacity <= 448
            && $0.frames <= config.frames && $0.sampleCount > 0
            && $0.values.count == 1024 * $0.capacity && $0.values.allSatisfy(\.isFinite)
        })
      else {
        throw GraniteError.invalidBundle("Cohere graph decoder capacity exceeded")
      }
      let s = config.frames
      var t = config.cacheBuckets[0]
      func array(_ shape: [Int], _ values: [Float16]? = nil) -> NDArray {
        var a = NDArray(shape: shape, scalarType: .float16)
        let data = values ?? [Float16](repeating: 0, count: shape.reduce(1, *))
        var view = a.mutableView(as: Float16.self)
        data.withUnsafeBufferPointer { view.copyElements(fromContentsOf: $0) }
        return a
      }
      var packed = [Float16](repeating: 0, count: 1024 * s * b)
      var crossMask = [Float16](repeating: -40000, count: s * b)
      for (lane, input) in inputs.enumerated() {
        for frame in 0..<input.frames {
          crossMask[frame * b + lane] = 0
          for channel in 0..<1024 {
            packed[(channel * b + lane) * s + frame] = Float16(
              input.values[channel * input.capacity + frame])
          }
        }
      }
      var cross = try await crosses[b]!.run(inputs: ["encoded": array([1, 1024, b, s], packed)])
      guard let crossK = cross.remove("keys")?.ndArray, let crossV = cross.remove("values")?.ndArray
      else {
        throw GraniteError.missingOutput("Cohere cross cache")
      }
      let mask = array([1, s, 1, b], crossMask)
      let channels = config.selfChannels
      var keys = array([1, channels, b, t])
      var values = array([1, channels, b, t])
      var nextKeys = array(reuseOutputs ? [1, channels, b, t] : [1, 1, 1, 1])
      var nextValues = array(reuseOutputs ? [1, channels, b, t] : [1, 1, 1, 1])
      var decisionBuffer = array([1, 16, 1, b])
      var tokens = [[Int]](repeating: [], count: inputs.count)
      var finished = [Bool](repeating: false, count: inputs.count)
      var previous = [Int](repeating: prompt[0], count: inputs.count)
      let table = weights.layout["embed_tokens.weight"]!.offset
      let position = weights.layout["pos_emb.weight"]?.offset
      let rotary = config.rope_theta.map { theta in
        (0..<64).map { pow(theta, -Double($0) / 64) }
      }
      func choose(_ decisions: NDArray) throws -> [Int] {
        try decisions.view(as: Float16.self).withUnsafePointer { p, _, stride in
          try inputs.indices.map { lane in
            var best = -Float.infinity
            var token = 0
            for partition in 0..<8 {
              let score = Float(p[partition * stride[1] + lane * stride[3]])
              let local = Float(p[(8 + partition) * stride[1] + lane * stride[3]])
              guard score.isFinite, local.isFinite, local >= 0, local < 2048,
                local.rounded() == local
              else { throw GraniteError.nonfiniteOutput }
              if score > best {
                best = score
                token = partition * 2048 + Int(local)
              }
            }
            return token
          }
        }
      }
      let maximumCache = config.cacheBuckets.last!
      for step in 0..<maximumCache {
        if step == t {
          let capacity = config.cacheBuckets.first { $0 > t }!
          keys = try Self.growCache(keys, to: capacity)
          values = try Self.growCache(values, to: capacity)
          t = capacity
          if reuseOutputs {
            nextKeys = array([1, channels, b, t])
            nextValues = array([1, channels, b, t])
          }
        }
        try Task.checkCancellation()
        var embedding = [Float16](repeating: 0, count: 1024 * b)
        for lane in inputs.indices {
          let token = step < prompt.count ? prompt[step] : previous[lane]
          for channel in 0..<1024 {
            embedding[channel * b + lane] = Float16(
              weights.weights[table + token * 1024 + channel]
                + (position.map { weights.weights[$0 + step * 1024 + channel] } ?? 0))
          }
        }
        var write = [Float16](repeating: 0, count: t)
        write[step] = 1
        let selfMask = (0..<t).map { Float16($0 <= step ? 0 : -40000) }
        var arguments: [String: NDArray] = [
          "embedding": array([1, 1024, 1, b], embedding),
          "keys": keys, "values": values, "cross_keys": crossK, "cross_values": crossV,
          "write": array([1, 1, 1, t], write), "self_mask": array([1, t, 1, 1], selfMask),
          "cross_mask": mask,
        ]
        if let rotary {
          arguments["rope_cos"] = array(
            [1, 64, 1, 1], rotary.map { Float16(cos(Double(step) * $0)) })
          arguments["rope_sin"] = array(
            [1, 64, 1, 1], rotary.map { Float16(sin(Double(step) * $0)) })
        }
        let choices: [Int]
        if reuseOutputs {
          var outputs = InferenceFunction.MutableViews()
          outputs.insert(&nextKeys, for: "keys")
          outputs.insert(&nextValues, for: "values")
          outputs.insert(&decisionBuffer, for: "decisions")
          _ = try await steps["\(b)/\(t)"]!.run(inputs: arguments, outputViews: consume outputs)
          swap(&keys, &nextKeys)
          swap(&values, &nextValues)
          choices = step + 1 < prompt.count ? [] : try choose(decisionBuffer)
        } else {
          var output = try await steps["\(b)/\(t)"]!.run(inputs: arguments)
          guard let newK = output.remove("keys")?.ndArray,
            let newV = output.remove("values")?.ndArray,
            let tokens = output.remove("decisions")?.ndArray
          else { throw GraniteError.missingOutput("Cohere decoder output") }
          keys = newK
          values = newV
          choices = step + 1 < prompt.count ? [] : try choose(tokens)
        }
        if step + 1 < prompt.count { continue }
        for lane in inputs.indices where !finished[lane] {
          let token = choices[lane]
          previous[lane] = token
          if token == 3 { finished[lane] = true } else { tokens[lane].append(token) }
        }
        if finished.allSatisfy({ $0 }) { return tokens }
      }
      throw GraniteError.decoderCacheExhausted(capacity: maximumCache)
    }
  }
#endif
