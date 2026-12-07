#if canImport(CoreAI)
  import CoreAI
  import Foundation

  public enum CohereDecoderPlacement: String, Sendable { case cpu, ane, gpu }

  struct CohereGraphDecoder {
    let reuseOutputs: Bool
    let config: CohereDecoderGraphConfiguration
    let crosses: [Int: InferenceFunction]
    let steps: [String: InferenceFunction]
    let batches: [Int]
    let prefill: InferenceFunction?

    init(
      bundle: CohereModelBundle, placement: CohereDecoderPlacement, reuseOutputs: Bool = false,
      maximumBatch: Int, completedAssets: Int = 0,
      progress: (@Sendable (GranitePreparationProgress) async -> Void)? = nil
    ) async throws {
      self.reuseOutputs = reuseOutputs
      let directory = bundle.directory
      let config =
        try bundle.decoderGraph
        ?? CohereDecoderGraphConfiguration(
          directory: directory, layers: bundle.decoderLayers,
          maximumPositions: bundle.decoderMaxPositions,
          isV2: bundle.isV2)
      self.config = config
      let options = SpecializationOptions(
        preferredComputeUnitKind: placement == .gpu ? .gpu : .neuralEngine)
      let total = completedAssets + 2
      let largest =
        (bundle.isV2 ? config.batches.first { $0 >= maximumBatch } : nil) ?? config.batches.last!
      let batches = config.batches.filter { $0 <= largest }
      self.batches = batches
      let crossEntries = batches.map { "batch_\($0)" }
      var stepEntries = batches.flatMap { b in
        config.cacheBuckets(for: b).map { cache in
          config.cacheBuckets == nil ? "batch_\(b)" : "batch_\(b)_cache_\(cache)"
        }
      }
      if config.prefillTokens != nil { stepEntries.append("prefill_1") }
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
      prefill = prepared[1]["prefill_1"]
      for b in batches {
        c[b] = prepared[0]["batch_\(b)"]
        for cache in config.cacheBuckets(for: b) {
          let name = config.cacheBuckets == nil ? "batch_\(b)" : "batch_\(b)_cache_\(cache)"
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

    func decode(
      _ inputs: [CohereEncodedChunk], weights: CohereCPUDecoder, language: String,
      stageTiming: (@Sendable (String, Double) -> Void)? = nil
    )
      async throws -> [[Int]]
    {
      guard (1...32).contains(inputs.count),
        let b = batches.first(where: { $0 >= inputs.count }),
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
      let cacheBuckets = config.cacheBuckets(for: b)
      var t = cacheBuckets[0]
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
        }
        for channel in 0..<1024 {
          for frame in 0..<input.frames {
            packed[(channel * b + lane) * s + frame] = Float16(
              input.values[channel * input.capacity + frame])
          }
        }
      }
      let crossStart = stageTiming == nil ? 0 : ProcessInfo.processInfo.systemUptime
      var cross = try await crosses[b]!.run(inputs: ["encoded": array([1, 1024, b, s], packed)])
      stageTiming?("decoder_cross", ProcessInfo.processInfo.systemUptime - crossStart)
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
      let rotary = config.ropeTheta.map { theta in
        (0..<64).map { pow(theta, -Double($0) / 64) }
      }
      func choose(_ decisions: NDArray) throws -> [Int] {
        guard decisions.shape == [1, 16, 1, b], decisions.scalarType == .float16 else {
          throw GraniteError.invalidBundle("invalid Cohere token decisions")
        }
        return try decisions.view(as: Float16.self).withUnsafePointer { p, _, stride in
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
      let maximumCache = cacheBuckets.last!
      var firstStep = 0
      if b == 1, let prefill, let rotary, prompt.count == config.prefillTokens {
        try Task.checkCancellation()
        let start = stageTiming == nil ? 0 : ProcessInfo.processInfo.systemUptime
        let n = prompt.count
        let embeddings = (0..<1024).flatMap { channel in
          prompt.map { Float16(weights.weights[table + $0 * 1024 + channel]) }
        }
        let angles = rotary.flatMap { frequency in (0..<n).map { Double($0) * frequency } }
        let causalMask = (0..<n).flatMap { key in (0..<n).map { Float16(key <= $0 ? 0 : -40000) } }
        var output = try await prefill.run(inputs: [
          "embedding": array([1, 1024, 1, n], embeddings),
          "cross_keys": crossK, "cross_values": crossV, "cross_mask": mask,
          "rope_cos": array([1, 64, 1, n], angles.map { Float16(cos($0)) }),
          "rope_sin": array([1, 64, 1, n], angles.map { Float16(sin($0)) }),
          "self_mask": array([1, n, 1, n], causalMask),
        ])
        guard let promptKeys = output.remove("keys")?.ndArray,
          let promptValues = output.remove("values")?.ndArray,
          promptKeys.shape == [1, channels, 1, n], promptValues.shape == promptKeys.shape,
          promptKeys.scalarType == .float16, promptValues.scalarType == .float16,
          let decisions = output.remove("decisions")?.ndArray
        else { throw GraniteError.missingOutput("Cohere prompt prefill") }
        let token = try choose(decisions)[0]
        stageTiming?("decoder_prefill", ProcessInfo.processInfo.systemUptime - start)
        if token == 3 { return [[]] }
        keys = try Self.growCache(promptKeys, to: t)
        values = try Self.growCache(promptValues, to: t)
        tokens[0].append(token)
        previous[0] = token
        firstStep = n
      }
      var stepSeconds = 0.0
      defer { stageTiming?("decoder_steps", stepSeconds) }
      for step in firstStep..<maximumCache {
        if step == t {
          let capacity = cacheBuckets.first { $0 > t }!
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
        let stepStart = stageTiming == nil ? 0 : ProcessInfo.processInfo.systemUptime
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
        if stageTiming != nil { stepSeconds += ProcessInfo.processInfo.systemUptime - stepStart }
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
