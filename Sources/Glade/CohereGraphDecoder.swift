#if canImport(CoreAI)
  import CoreAI
  import Foundation

  public enum CohereDecoderPlacement: String, Sendable { case cpu, ane, gpu }

  struct CohereGraphDecoder {
    let reuseOutputs: Bool
    let config: CohereDecoderGraphConfiguration
    let crosses: [String: InferenceFunction]
    let steps: [String: InferenceFunction]
    let batches: [Int]
    let prefills: [Int: InferenceFunction]
    let ropeCosTable: [Float16]
    let ropeSinTable: [Float16]

    private func crossFunction(_ key: String) throws -> InferenceFunction {
      guard let fn = crosses[key] else {
        throw STTError.missingOutput("Cohere decoder cross \(key)")
      }
      return fn
    }

    private func stepFunction(_ key: String) throws -> InferenceFunction {
      guard let fn = steps[key] else {
        throw STTError.missingOutput("Cohere decoder step \(key)")
      }
      return fn
    }

    struct PreparationSpec: Sendable {
      let config: CohereDecoderGraphConfiguration
      let options: SpecializationOptions
      let batches: [Int]
      let largestBatch: Int
      let crossEntries: [String]
      let stepEntries: [String]
    }

    static func preparationSpec(
      bundle: CohereModelBundle, placement: CohereDecoderPlacement, maximumBatch: Int
    ) throws -> PreparationSpec {
      let config =
        try bundle.decoderGraph
        ?? CohereDecoderGraphConfiguration(
          directory: bundle.directory, layers: bundle.decoderLayers,
          maximumPositions: bundle.decoderMaxPositions,
          isV2: bundle.isV2)
      let options = SpecializationOptions(
        preferredComputeUnitKind: placement == .gpu ? .gpu : .neuralEngine)
      let largest =
        (bundle.isV2 ? config.batches.first { $0 >= maximumBatch } : nil) ?? config.batches.last!
      let batches = config.batches.filter { $0 <= largest }
      var crossEntries: [String] = []
      var stepEntries: [String] = []
      for frameCap in config.supportedFrameBuckets {
        let prefix = config.entryPrefix(for: frameCap)
        let fBatches = config.batches(for: frameCap).filter { $0 <= largest }
        for b in fBatches {
          crossEntries.append("\(prefix)batch_\(b)")
          for cache in config.cacheBuckets(for: b, frames: frameCap) {
            let name =
              config.cacheBuckets == nil
              ? "\(prefix)batch_\(b)" : "\(prefix)batch_\(b)_cache_\(cache)"
            stepEntries.append(name)
          }
        }
        if config.prefillTokens != nil { stepEntries.append("\(prefix)prefill_1") }
      }
      return PreparationSpec(
        config: config, options: options, batches: batches, largestBatch: largest,
        crossEntries: crossEntries, stepEntries: stepEntries)
    }

    init(
      spec: PreparationSpec, reuseOutputs: Bool = false,
      loadedCross: [String: InferenceFunction], loadedStep: [String: InferenceFunction]
    ) {
      self.reuseOutputs = reuseOutputs
      config = spec.config
      batches = spec.batches
      var c: [String: InferenceFunction] = [:]
      var s: [String: InferenceFunction] = [:]
      var p: [Int: InferenceFunction] = [:]
      for frameCap in config.supportedFrameBuckets {
        let prefix = config.entryPrefix(for: frameCap)
        if let fn = loadedStep["\(prefix)prefill_1"] { p[frameCap] = fn }
        let fBatches = config.batches(for: frameCap).filter { $0 <= spec.largestBatch }
        for b in fBatches {
          c["\(frameCap)/\(b)"] = loadedCross["\(prefix)batch_\(b)"]
          for cache in config.cacheBuckets(for: b, frames: frameCap) {
            let name =
              config.cacheBuckets == nil
              ? "\(prefix)batch_\(b)" : "\(prefix)batch_\(b)_cache_\(cache)"
            s["\(frameCap)/\(b)/\(cache)"] = loadedStep[name]
          }
        }
      }
      crosses = c
      steps = s
      prefills = p
      if let theta = config.ropeTheta {
        let frequencies = (0..<64).map { pow(theta, -Double($0) / 64) }
        let positions = max(config.cache, 512)
        var cosTable = [Float16](repeating: 0, count: positions * 64)
        var sinTable = [Float16](repeating: 0, count: positions * 64)
        for pos in 0..<positions {
          let base = pos * 64
          for dim in 0..<64 {
            let angle = Double(pos) * frequencies[dim]
            cosTable[base + dim] = Float16(cos(angle))
            sinTable[base + dim] = Float16(sin(angle))
          }
        }
        ropeCosTable = cosTable
        ropeSinTable = sinTable
      } else {
        ropeCosTable = []
        ropeSinTable = []
      }
    }

    init(
      bundle: CohereModelBundle, placement: CohereDecoderPlacement, reuseOutputs: Bool = false,
      maximumBatch: Int, completedAssets: Int = 0,
      progress: (@Sendable (STTPreparationProgress) async -> Void)? = nil
    ) async throws {
      let spec = try Self.preparationSpec(
        bundle: bundle, placement: placement, maximumBatch: maximumBatch)
      let total = completedAssets + 2
      var prepared: [[String: InferenceFunction]] = []
      for (index, item) in [
        ("decoder_cross", spec.crossEntries), ("decoder_step", spec.stepEntries),
      ]
      .enumerated() {
        let (name, entries) = item
        let begin = ProcessInfo.processInfo.systemUptime
        await progress?(
          .init(
            asset: name, completedAssets: completedAssets + index, totalAssets: total,
            functionCount: entries.count, phase: .starting, seconds: 0))
        let loaded = try await CoreAIModelAsset.loadFunctions(
          asset: CoreAIModelAsset.required(in: bundle.directory, named: name),
          options: spec.options,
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
      self.init(
        spec: spec, reuseOutputs: reuseOutputs, loadedCross: prepared[0], loadedStep: prepared[1])
    }

    private static func allocate(
      descriptor: InferenceValue.Descriptor?, shape: [Int], fill: Float16? = 0
    ) -> NDArray {
      var array: NDArray
      if case .ndArray(let d) = descriptor {
        if let layout = d.interleaveLayout {
          array = NDArray(
            shape: d.shape, scalarType: d.scalarType, strides: d.preferredStrides,
            interleaveLayout: layout)
        } else {
          array = NDArray(
            shape: d.shape, scalarType: d.scalarType, strides: d.preferredStrides)
        }
      } else {
        array = NDArray(shape: shape, scalarType: .float16)
      }
      if let fill { Self.fill(&array, with: fill) }
      return array
    }

    private static func fill(_ array: inout NDArray, with value: Float16) {
      array.mutableView(as: Float16.self).withUnsafeMutablePointer { p, s, strides in
        let d0 = s.count > 0 ? s[0] : 1
        let d1 = s.count > 1 ? s[1] : 1
        let d2 = s.count > 2 ? s[2] : 1
        let d3 = s.count > 3 ? s[3] : 1
        let st0 = s.count > 0 ? strides[0] : 0
        let st1 = s.count > 1 ? strides[1] : 0
        let st2 = s.count > 2 ? strides[2] : 0
        let st3 = s.count > 3 ? strides[3] : 1
        for i0 in 0..<d0 {
          for i1 in 0..<d1 {
            for i2 in 0..<d2 {
              let row = p + i0 * st0 + i1 * st1 + i2 * st2
              if st3 == 1 {
                row.update(repeating: value, count: d3)
              } else {
                for i3 in 0..<d3 { row[i3 * st3] = value }
              }
            }
          }
        }
      }
    }

    /// Copy all existing states exactly; newly addressable positions are zero.
    /// Public NDArray strides may contain padding, so a flat memcpy is invalid.
    static func growCache(
      _ source: NDArray, to capacity: Int, descriptor: InferenceValue.Descriptor? = nil
    ) throws -> NDArray {
      let shape = source.view(as: Float16.self).withUnsafePointer { _, shape, _ in
        (0..<shape.count).map { shape[$0] }
      }
      guard shape.count == 4, shape[0] == 1, capacity > shape[3], capacity <= 1024 else {
        throw STTError.stageFailed("Cohere graph decoder", "invalid cache growth")
      }
      var result = allocate(
        descriptor: descriptor, shape: [1, shape[1], shape[2], capacity], fill: 0)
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

    private static func copyLane(
      from srcArray: NDArray, srcLane: Int, to dstArray: inout NDArray, dstLane: Int,
      length: Int? = nil
    ) {
      srcArray.view(as: Float16.self).withUnsafePointer { src, sShape, ss in
        dstArray.mutableView(as: Float16.self).withUnsafeMutablePointer { dst, _, ds in
          let channels = sShape[1]
          let cols = length ?? sShape[3]
          for c in 0..<channels {
            let input = src + c * ss[1] + srcLane * ss[2]
            let output = dst + c * ds[1] + dstLane * ds[2]
            if ss[3] == 1 && ds[3] == 1 {
              output.update(from: input, count: cols)
            } else {
              for t in 0..<cols { output[t * ds[3]] = input[t * ss[3]] }
            }
          }
        }
      }
    }

    private static func compactLanes(
      from srcArray: NDArray, lanes: [Int], newBatch: Int, newLength: Int,
      descriptor: InferenceValue.Descriptor?
    ) -> NDArray {
      let channels = srcArray.shape[1]
      let copyLength = min(srcArray.shape[3], newLength)
      var result = allocate(
        descriptor: descriptor, shape: [1, channels, newBatch, newLength], fill: 0)
      srcArray.view(as: Float16.self).withUnsafePointer { src, _, ss in
        result.mutableView(as: Float16.self).withUnsafeMutablePointer { dst, _, ds in
          for (dstLane, srcLane) in lanes.enumerated() {
            for c in 0..<channels {
              let input = src + c * ss[1] + srcLane * ss[2]
              let output = dst + c * ds[1] + dstLane * ds[2]
              if ss[3] == 1 && ds[3] == 1 {
                output.update(from: input, count: copyLength)
              } else {
                for t in 0..<copyLength { output[t * ds[3]] = input[t * ss[3]] }
              }
            }
          }
        }
      }
      return result
    }

    private static func packEncoded(
      _ inputs: [CohereEncodedChunk], batch: Int, frameCap: Int,
      descriptor: InferenceValue.Descriptor?
    ) -> NDArray {
      var array = allocate(descriptor: descriptor, shape: [1, 1024, batch, frameCap], fill: 0)
      array.mutableView(as: Float16.self).withUnsafeMutablePointer { dst, _, ds in
        for (lane, input) in inputs.enumerated() {
          if let half = input.halfStorage {
            half.withUnsafeBufferPointer { src in
              for c in 0..<1024 {
                let inPtr = src.baseAddress! + c * input.capacity
                let outPtr = dst + c * ds[1] + lane * ds[2]
                if ds[3] == 1 {
                  outPtr.update(from: inPtr, count: input.frames)
                } else {
                  for f in 0..<input.frames { outPtr[f * ds[3]] = inPtr[f] }
                }
              }
            }
          } else {
            let floats = input.values
            floats.withUnsafeBufferPointer { src in
              for c in 0..<1024 {
                let inPtr = src.baseAddress! + c * input.capacity
                let outPtr = dst + c * ds[1] + lane * ds[2]
                for f in 0..<input.frames { outPtr[f * ds[3]] = Float16(inPtr[f]) }
              }
            }
          }
        }
      }
      return array
    }

    private static func setCrossMaskLane(
      _ mask: inout NDArray, lane: Int, validFrames: Int, frameCap: Int
    ) {
      mask.mutableView(as: Float16.self).withUnsafeMutablePointer { dst, _, ds in
        let col = dst + lane * ds[3]
        for f in 0..<validFrames { col[f * ds[1]] = 0 }
        for f in validFrames..<frameCap { col[f * ds[1]] = -40000 }
      }
    }

    private static func fillEmbedding(
      _ embedding: inout NDArray, tokens: [Int], steps: [Int], weights: CohereCPUDecoder
    ) throws {
      guard let table = weights.layout["embed_tokens.weight"]?.offset else {
        throw STTError.invalidBundle("invalid Cohere embeddings: missing embed_tokens.weight")
      }
      let position = weights.layout["pos_emb.weight"]?.offset
      embedding.mutableView(as: Float16.self).withUnsafeMutablePointer { dst, _, ds in
        if !weights.halfEmbeddings.isEmpty && position == nil {
          weights.halfEmbeddings.withUnsafeBufferPointer { src in
            for lane in tokens.indices {
              let row = src.baseAddress! + table + tokens[lane] * 1024
              let col = dst + lane * ds[3]
              for c in 0..<1024 { col[c * ds[1]] = row[c] }
            }
          }
        } else {
          weights.weights.withUnsafeBufferPointer { src in
            for lane in tokens.indices {
              let row = src.baseAddress! + table + tokens[lane] * 1024
              let col = dst + lane * ds[3]
              if let position {
                let pos = src.baseAddress! + position + steps[lane] * 1024
                for c in 0..<1024 { col[c * ds[1]] = Float16(row[c] + pos[c]) }
              } else {
                for c in 0..<1024 { col[c * ds[1]] = Float16(row[c]) }
              }
            }
          }
        }
      }
    }

    private func fillRotary(_ cosArr: inout NDArray, _ sinArr: inout NDArray, steps: [Int]) {
      ropeCosTable.withUnsafeBufferPointer { cosSrc in
        cosArr.mutableView(as: Float16.self).withUnsafeMutablePointer { dst, _, ds in
          for lane in steps.indices {
            let row = cosSrc.baseAddress! + steps[lane] * 64
            let col = dst + lane * ds[3]
            for d in 0..<64 { col[d * ds[1]] = row[d] }
          }
        }
      }
      ropeSinTable.withUnsafeBufferPointer { sinSrc in
        sinArr.mutableView(as: Float16.self).withUnsafeMutablePointer { dst, _, ds in
          for lane in steps.indices {
            let row = sinSrc.baseAddress! + steps[lane] * 64
            let col = dst + lane * ds[3]
            for d in 0..<64 { col[d * ds[1]] = row[d] }
          }
        }
      }
    }

    private static func choose(_ decisions: NDArray, batch: Int, count: Int) throws -> [Int] {
      guard decisions.shape == [1, 16, 1, batch], decisions.scalarType == .float16 else {
        throw STTError.stageFailed("Cohere graph decoder", "invalid token decisions")
      }
      return try decisions.view(as: Float16.self).withUnsafePointer { p, _, stride in
        try (0..<count).map { lane in
          var best = -Float.infinity
          var token = 0
          for partition in 0..<8 {
            let score = Float(p[partition * stride[1] + lane * stride[3]])
            let local = Float(p[(8 + partition) * stride[1] + lane * stride[3]])
            guard score.isFinite, local.isFinite, local >= 0, local < 2048,
              local.rounded() == local
            else { throw STTError.nonfiniteOutput }
            if score > best {
              best = score
              token = partition * 2048 + Int(local)
            }
          }
          return token
        }
      }
    }

    func decode(
      _ inputs: [CohereEncodedChunk], weights: CohereCPUDecoder, language: String,
      stageTiming: (@Sendable (String, Double) -> Void)? = nil,
      onChunkCompleted: (@Sendable (Int) async -> Void)? = nil
    ) async throws -> [[Int]] {
      guard (1...128).contains(inputs.count) else {
        throw STTError.invalidInput("invalid Cohere encoded chunk batch")
      }
      guard let prompt = weights.prompts[language] else {
        throw STTError.unsupportedLanguage("unsupported Cohere decoder language \(language)")
      }
      guard
        inputs.allSatisfy({ chunk in
          chunk.frames > 0 && chunk.frames <= chunk.capacity && chunk.capacity <= 448
            && chunk.frames <= config.frames && chunk.sampleCount > 0
            && (chunk.halfStorage.map {
              $0.count == 1024 * chunk.capacity && $0.allSatisfy(\.isFinite)
            }
              ?? (chunk.values.count == 1024 * chunk.capacity
                && chunk.values.allSatisfy(\.isFinite)))
        })
      else {
        throw STTError.invalidInput("invalid Cohere encoded chunk")
      }
      if inputs.count == 1 {
        let result = try await decodeScalar(
          inputs[0], prompt: prompt, weights: weights, stageTiming: stageTiming)
        await onChunkCompleted?(0)
        return [result]
      }
      if config.usesPerLaneControls {
        return try await decodeContinuous(
          inputs, prompt: prompt, weights: weights, stageTiming: stageTiming,
          onChunkCompleted: onChunkCompleted)
      }
      let limit = batches.last!
      var decoded: [[Int]] = []
      var waveReportChain: Task<Void, Never>?
      for start in stride(from: 0, to: inputs.count, by: limit) {
        let wave = Array(inputs[start..<min(inputs.count, start + limit)])
        decoded += try await decodeWave(
          wave, prompt: prompt, weights: weights, stageTiming: stageTiming)
        if let onChunkCompleted {
          let previous = waveReportChain
          let indices = Array(start..<(start + wave.count))
          waveReportChain = Task {
            await previous?.value
            for index in indices { await onChunkCompleted(index) }
          }
        }
      }
      // Drain chained completion callbacks before returning.
      await waveReportChain?.value
      return decoded
    }

    private func decodeScalar(
      _ input: CohereEncodedChunk, prompt: [Int], weights: CohereCPUDecoder,
      stageTiming: (@Sendable (String, Double) -> Void)?
    ) async throws -> [Int] {
      let frameCap =
        config.supportedFrameBuckets.first { $0 >= input.frames } ?? config.frames
      let cacheBuckets = config.cacheBuckets(for: 1, frames: frameCap)
      var t = cacheBuckets[0]
      let crossFn = try crossFunction("\(frameCap)/1")
      let encoded = Self.packEncoded(
        [input], batch: 1, frameCap: frameCap,
        descriptor: crossFn.descriptor.inputDescriptor(of: "encoded"))
      let crossStart = stageTiming == nil ? 0 : ProcessInfo.processInfo.systemUptime
      var cross = try await crossFn.run(inputs: ["encoded": encoded])
      stageTiming?("decoder_cross", ProcessInfo.processInfo.systemUptime - crossStart)
      guard let crossK = cross.remove("keys")?.ndArray, let crossV = cross.remove("values")?.ndArray
      else { throw STTError.missingOutput("Cohere cross cache") }

      var stepFn = try stepFunction("\(frameCap)/1/\(t)")
      var crossMask = Self.allocate(
        descriptor: stepFn.descriptor.inputDescriptor(of: "cross_mask"),
        shape: [1, frameCap, 1, 1], fill: -40000)
      Self.setCrossMaskLane(&crossMask, lane: 0, validFrames: input.frames, frameCap: frameCap)

      let channels = config.selfChannels
      var keys = Self.allocate(
        descriptor: stepFn.descriptor.inputDescriptor(of: "keys"),
        shape: [1, channels, 1, t], fill: 0)
      var values = Self.allocate(
        descriptor: stepFn.descriptor.inputDescriptor(of: "values"),
        shape: [1, channels, 1, t], fill: 0)
      var nextKeys = Self.allocate(
        descriptor: stepFn.descriptor.outputDescriptor(of: "keys"),
        shape: reuseOutputs ? [1, channels, 1, t] : [1, 1, 1, 1], fill: nil)
      var nextValues = Self.allocate(
        descriptor: stepFn.descriptor.outputDescriptor(of: "values"),
        shape: reuseOutputs ? [1, channels, 1, t] : [1, 1, 1, 1], fill: nil)
      var decisionBuffer = Self.allocate(
        descriptor: stepFn.descriptor.outputDescriptor(of: "decisions"),
        shape: [1, 16, 1, 1], fill: nil)

      var tokens: [Int] = []
      var previous = prompt[0]
      var firstStep = 0
      if let prefill = prefills[frameCap], !ropeCosTable.isEmpty,
        prompt.count == config.prefillTokens
      {
        try Task.checkCancellation()
        let start = stageTiming == nil ? 0 : ProcessInfo.processInfo.systemUptime
        let n = prompt.count
        var emb = Self.allocate(
          descriptor: prefill.descriptor.inputDescriptor(of: "embedding"),
          shape: [1, 1024, 1, n], fill: nil)
        try Self.fillEmbedding(&emb, tokens: prompt, steps: Array(0..<n), weights: weights)
        var rCos = Self.allocate(
          descriptor: prefill.descriptor.inputDescriptor(of: "rope_cos"),
          shape: [1, 64, 1, n], fill: nil)
        var rSin = Self.allocate(
          descriptor: prefill.descriptor.inputDescriptor(of: "rope_sin"),
          shape: [1, 64, 1, n], fill: nil)
        fillRotary(&rCos, &rSin, steps: Array(0..<n))
        var causalMask = Self.allocate(
          descriptor: prefill.descriptor.inputDescriptor(of: "self_mask"),
          shape: [1, n, 1, n], fill: -40000)
        causalMask.mutableView(as: Float16.self).withUnsafeMutablePointer { dst, _, ds in
          for key in 0..<n {
            for query in key..<n { dst[key * ds[1] + query * ds[3]] = 0 }
          }
        }
        var output = try await prefill.run(inputs: [
          "embedding": emb, "cross_keys": crossK, "cross_values": crossV, "cross_mask": crossMask,
          "rope_cos": rCos, "rope_sin": rSin, "self_mask": causalMask,
        ])
        guard let promptKeys = output.remove("keys")?.ndArray,
          let promptValues = output.remove("values")?.ndArray,
          promptKeys.shape == [1, channels, 1, n], promptValues.shape == promptKeys.shape,
          promptKeys.scalarType == .float16, promptValues.scalarType == .float16,
          let decisions = output.remove("decisions")?.ndArray
        else { throw STTError.missingOutput("Cohere prompt prefill") }
        let token = try Self.choose(decisions, batch: 1, count: 1)[0]
        stageTiming?("decoder_prefill", ProcessInfo.processInfo.systemUptime - start)
        if token == 3 { return [] }
        keys = try Self.growCache(
          promptKeys, to: t, descriptor: stepFn.descriptor.inputDescriptor(of: "keys"))
        values = try Self.growCache(
          promptValues, to: t, descriptor: stepFn.descriptor.inputDescriptor(of: "values"))
        tokens.append(token)
        previous = token
        firstStep = n
      }

      var embedding = Self.allocate(
        descriptor: stepFn.descriptor.inputDescriptor(of: "embedding"),
        shape: [1, 1024, 1, 1], fill: nil)
      var write = Self.allocate(
        descriptor: stepFn.descriptor.inputDescriptor(of: "write"),
        shape: [1, 1, 1, t], fill: 0)
      var selfMask = Self.allocate(
        descriptor: stepFn.descriptor.inputDescriptor(of: "self_mask"),
        shape: [1, t, 1, 1], fill: -40000)
      if firstStep > 0 {
        selfMask.mutableView(as: Float16.self).withUnsafeMutablePointer { dst, _, ds in
          for pos in 0..<firstStep { dst[pos * ds[1]] = 0 }
        }
      }
      var ropeCos =
        ropeCosTable.isEmpty
        ? nil
        : Self.allocate(
          descriptor: stepFn.descriptor.inputDescriptor(of: "rope_cos"),
          shape: [1, 64, 1, 1], fill: nil)
      var ropeSin =
        ropeSinTable.isEmpty
        ? nil
        : Self.allocate(
          descriptor: stepFn.descriptor.inputDescriptor(of: "rope_sin"),
          shape: [1, 64, 1, 1], fill: nil)

      var lastWritePos = -1
      var stepSeconds = 0.0
      defer { stageTiming?("decoder_steps", stepSeconds) }
      let maximumCache = cacheBuckets.last!
      for step in firstStep..<maximumCache {
        if step == t {
          let capacity = cacheBuckets.first { $0 > t }!
          stepFn = try stepFunction("\(frameCap)/1/\(capacity)")
          keys = try Self.growCache(
            keys, to: capacity, descriptor: stepFn.descriptor.inputDescriptor(of: "keys"))
          values = try Self.growCache(
            values, to: capacity, descriptor: stepFn.descriptor.inputDescriptor(of: "values"))
          t = capacity
          write = Self.allocate(
            descriptor: stepFn.descriptor.inputDescriptor(of: "write"),
            shape: [1, 1, 1, t], fill: 0)
          lastWritePos = -1
          selfMask = Self.allocate(
            descriptor: stepFn.descriptor.inputDescriptor(of: "self_mask"),
            shape: [1, t, 1, 1], fill: -40000)
          selfMask.mutableView(as: Float16.self).withUnsafeMutablePointer { dst, _, ds in
            for pos in 0..<step { dst[pos * ds[1]] = 0 }
          }
          if reuseOutputs {
            nextKeys = Self.allocate(
              descriptor: stepFn.descriptor.outputDescriptor(of: "keys"),
              shape: [1, channels, 1, t], fill: nil)
            nextValues = Self.allocate(
              descriptor: stepFn.descriptor.outputDescriptor(of: "values"),
              shape: [1, channels, 1, t], fill: nil)
          }
        }
        try Task.checkCancellation()
        let tokenIn = step < prompt.count ? prompt[step] : previous
        try Self.fillEmbedding(&embedding, tokens: [tokenIn], steps: [step], weights: weights)
        write.mutableView(as: Float16.self).withUnsafeMutablePointer { dst, _, ds in
          if lastWritePos >= 0 { dst[lastWritePos * ds[3]] = 0 }
          dst[step * ds[3]] = 1
        }
        lastWritePos = step
        selfMask.mutableView(as: Float16.self).withUnsafeMutablePointer { dst, _, ds in
          dst[step * ds[1]] = 0
        }
        if ropeCos != nil {
          fillRotary(&ropeCos!, &ropeSin!, steps: [step])
        }
        let token: Int
        let stepStart = stageTiming == nil ? 0 : ProcessInfo.processInfo.systemUptime
        do {
          var arguments: [String: NDArray] = [
            "embedding": embedding, "keys": keys, "values": values,
            "cross_keys": crossK, "cross_values": crossV,
            "write": write, "self_mask": selfMask, "cross_mask": crossMask,
          ]
          if let ropeCos, let ropeSin {
            arguments["rope_cos"] = ropeCos
            arguments["rope_sin"] = ropeSin
          }
          if reuseOutputs {
            var outputs = InferenceFunction.MutableViews()
            outputs.insert(&nextKeys, for: "keys")
            outputs.insert(&nextValues, for: "values")
            outputs.insert(&decisionBuffer, for: "decisions")
            _ = try await stepFn.run(inputs: arguments, outputViews: consume outputs)
            swap(&keys, &nextKeys)
            swap(&values, &nextValues)
            token =
              step + 1 < prompt.count ? 0 : try Self.choose(decisionBuffer, batch: 1, count: 1)[0]
          } else {
            var output = try await stepFn.run(inputs: arguments)
            guard let newK = output.remove("keys")?.ndArray,
              let newV = output.remove("values")?.ndArray,
              let decisions = output.remove("decisions")?.ndArray
            else { throw STTError.missingOutput("Cohere decoder output") }
            keys = newK
            values = newV
            token = step + 1 < prompt.count ? 0 : try Self.choose(decisions, batch: 1, count: 1)[0]
          }
        }
        if stageTiming != nil { stepSeconds += ProcessInfo.processInfo.systemUptime - stepStart }
        if step + 1 < prompt.count { continue }
        previous = token
        if token == 3 { return tokens }
        tokens.append(token)
      }
      throw STTError.decoderCacheExhausted(capacity: maximumCache)
    }

    private func decodeContinuous(
      _ inputs: [CohereEncodedChunk], prompt: [Int], weights: CohereCPUDecoder,
      stageTiming: (@Sendable (String, Double) -> Void)?,
      onChunkCompleted: (@Sendable (Int) async -> Void)? = nil
    ) async throws -> [[Int]] {
      let maxFrames = inputs.map(\.frames).max()!
      let frameCap =
        config.supportedFrameBuckets.first(where: { bucket in
          bucket >= maxFrames && config.batches(for: bucket).contains(batches.last!)
        }) ?? config.frames
      let maxBatch = batches.last!
      var currentB = batches.first(where: { $0 >= min(inputs.count, maxBatch) }) ?? maxBatch
      var cacheBuckets = config.cacheBuckets(for: currentB, frames: frameCap)
      var t = cacheBuckets[0]
      var stepFn = try stepFunction("\(frameCap)/\(currentB)/\(t)")
      let channels = config.selfChannels

      // Initialize active crossK / crossV directly via group 0 outputViews when shapes match.
      var crossK = Self.allocate(
        descriptor: stepFn.descriptor.inputDescriptor(of: "cross_keys"),
        shape: [1, config.crossCacheChannels ?? 4096, currentB, frameCap], fill: nil)
      var crossV = Self.allocate(
        descriptor: stepFn.descriptor.inputDescriptor(of: "cross_values"),
        shape: [1, config.crossCacheChannels ?? 4096, currentB, frameCap], fill: nil)
      var crossMask = Self.allocate(
        descriptor: stepFn.descriptor.inputDescriptor(of: "cross_mask"),
        shape: [1, frameCap, 1, currentB], fill: -40000)

      // Precompute cross K/V for all chunks in batches of up to maxBatch.
      struct CrossGroup {
        let startIndex: Int
        let count: Int
        let keys: NDArray
        let values: NDArray
      }
      var crossGroups: [CrossGroup] = []
      var offset = 0
      while offset < inputs.count {
        let count = min(maxBatch, inputs.count - offset)
        let b = batches.first(where: { $0 >= count }) ?? maxBatch
        let crossFn = try crossFunction("\(frameCap)/\(b)")
        let slice = Array(inputs[offset..<(offset + count)])
        let encoded = Self.packEncoded(
          slice, batch: b, frameCap: frameCap,
          descriptor: crossFn.descriptor.inputDescriptor(of: "encoded"))
        let crossStart = stageTiming == nil ? 0 : ProcessInfo.processInfo.systemUptime
        if offset == 0 && b == currentB {
          var outputs = InferenceFunction.MutableViews()
          outputs.insert(&crossK, for: "keys")
          outputs.insert(&crossV, for: "values")
          _ = try await crossFn.run(inputs: ["encoded": encoded], outputViews: consume outputs)
          stageTiming?("decoder_cross", ProcessInfo.processInfo.systemUptime - crossStart)
        } else {
          var cross = try await crossFn.run(inputs: ["encoded": encoded])
          stageTiming?("decoder_cross", ProcessInfo.processInfo.systemUptime - crossStart)
          guard let k = cross.remove("keys")?.ndArray, let v = cross.remove("values")?.ndArray
          else {
            throw STTError.missingOutput("Cohere cross cache")
          }
          crossGroups.append(CrossGroup(startIndex: offset, count: count, keys: k, values: v))
        }
        offset += count
      }

      func loadChunkIntoLane(_ chunkIndex: Int, lane: Int) throws {
        guard
          let group = crossGroups.first(where: {
            chunkIndex >= $0.startIndex && chunkIndex < $0.startIndex + $0.count
          })
        else { throw STTError.invalidState("Cohere decoder lane chunk has no cross group") }
        let srcLane = chunkIndex - group.startIndex
        Self.copyLane(from: group.keys, srcLane: srcLane, to: &crossK, dstLane: lane)
        Self.copyLane(from: group.values, srcLane: srcLane, to: &crossV, dstLane: lane)
        Self.setCrossMaskLane(
          &crossMask, lane: lane, validFrames: inputs[chunkIndex].frames, frameCap: frameCap)
      }

      var laneChunk = [Int?](repeating: nil, count: currentB)
      var laneStep = [Int](repeating: 0, count: currentB)
      var lanePrevious = [Int](repeating: prompt[0], count: currentB)
      var laneTokens = [[Int]](repeating: [], count: currentB)
      var lastWritePos = [Int](repeating: -1, count: currentB)
      var nextChunk = 0
      for lane in 0..<min(currentB, inputs.count) {
        laneChunk[lane] = nextChunk
        Self.setCrossMaskLane(
          &crossMask, lane: lane, validFrames: inputs[nextChunk].frames, frameCap: frameCap)
        nextChunk += 1
      }

      var keys = Self.allocate(
        descriptor: stepFn.descriptor.inputDescriptor(of: "keys"),
        shape: [1, channels, currentB, t], fill: 0)
      var values = Self.allocate(
        descriptor: stepFn.descriptor.inputDescriptor(of: "values"),
        shape: [1, channels, currentB, t], fill: 0)
      var nextKeys = Self.allocate(
        descriptor: stepFn.descriptor.outputDescriptor(of: "keys"),
        shape: reuseOutputs ? [1, channels, currentB, t] : [1, 1, 1, 1], fill: nil)
      var nextValues = Self.allocate(
        descriptor: stepFn.descriptor.outputDescriptor(of: "values"),
        shape: reuseOutputs ? [1, channels, currentB, t] : [1, 1, 1, 1], fill: nil)
      var decisionBuffer = Self.allocate(
        descriptor: stepFn.descriptor.outputDescriptor(of: "decisions"),
        shape: [1, 16, 1, currentB], fill: nil)
      var embedding = Self.allocate(
        descriptor: stepFn.descriptor.inputDescriptor(of: "embedding"),
        shape: [1, 1024, 1, currentB], fill: nil)
      var write = Self.allocate(
        descriptor: stepFn.descriptor.inputDescriptor(of: "write"),
        shape: [1, 1, currentB, t], fill: 0)
      var selfMask = Self.allocate(
        descriptor: stepFn.descriptor.inputDescriptor(of: "self_mask"),
        shape: [1, t, 1, currentB], fill: -40000)
      var ropeCos = Self.allocate(
        descriptor: stepFn.descriptor.inputDescriptor(of: "rope_cos"),
        shape: [1, 64, 1, currentB], fill: nil)
      var ropeSin = Self.allocate(
        descriptor: stepFn.descriptor.inputDescriptor(of: "rope_sin"),
        shape: [1, 64, 1, currentB], fill: nil)

      var completedReportChain: Task<Void, Never>?
      var results = [[Int]](repeating: [], count: inputs.count)
      var stepTokens = [Int](repeating: prompt[0], count: currentB)
      var stepSeconds = 0.0
      defer { stageTiming?("decoder_steps", stepSeconds) }

      while true {
        try Task.checkCancellation()
        var maxActiveStep = -1
        for lane in 0..<currentB where laneChunk[lane] != nil {
          if laneStep[lane] > maxActiveStep { maxActiveStep = laneStep[lane] }
        }
        if maxActiveStep < 0 {
          // Drain chained completion callbacks before returning.
          await completedReportChain?.value
          return results
        }
        let maximumCache = cacheBuckets.last!
        if maxActiveStep >= maximumCache {
          throw STTError.decoderCacheExhausted(capacity: maximumCache)
        }
        if maxActiveStep >= t {
          let capacity = cacheBuckets.first { $0 > maxActiveStep }!
          stepFn = try stepFunction("\(frameCap)/\(currentB)/\(capacity)")
          keys = try Self.growCache(
            keys, to: capacity, descriptor: stepFn.descriptor.inputDescriptor(of: "keys"))
          values = try Self.growCache(
            values, to: capacity, descriptor: stepFn.descriptor.inputDescriptor(of: "values"))
          t = capacity
          write = Self.allocate(
            descriptor: stepFn.descriptor.inputDescriptor(of: "write"),
            shape: [1, 1, currentB, t], fill: 0)
          lastWritePos = [Int](repeating: -1, count: currentB)
          selfMask = Self.allocate(
            descriptor: stepFn.descriptor.inputDescriptor(of: "self_mask"),
            shape: [1, t, 1, currentB], fill: -40000)
          selfMask.mutableView(as: Float16.self).withUnsafeMutablePointer { dst, _, ds in
            for lane in 0..<currentB where laneChunk[lane] != nil {
              let col = dst + lane * ds[3]
              for pos in 0..<laneStep[lane] { col[pos * ds[1]] = 0 }
            }
          }
          if reuseOutputs {
            nextKeys = Self.allocate(
              descriptor: stepFn.descriptor.outputDescriptor(of: "keys"),
              shape: [1, channels, currentB, t], fill: nil)
            nextValues = Self.allocate(
              descriptor: stepFn.descriptor.outputDescriptor(of: "values"),
              shape: [1, channels, currentB, t], fill: nil)
          }
        }

        for lane in 0..<currentB {
          if laneChunk[lane] != nil {
            let s = laneStep[lane]
            stepTokens[lane] = s < prompt.count ? prompt[s] : lanePrevious[lane]
          } else {
            stepTokens[lane] = prompt[0]
          }
        }
        try Self.fillEmbedding(&embedding, tokens: stepTokens, steps: laneStep, weights: weights)
        fillRotary(&ropeCos, &ropeSin, steps: laneStep)
        write.mutableView(as: Float16.self).withUnsafeMutablePointer { dst, _, ds in
          for lane in 0..<currentB {
            let row = dst + lane * ds[2]
            if lastWritePos[lane] >= 0 { row[lastWritePos[lane] * ds[3]] = 0 }
            if laneChunk[lane] != nil {
              let s = laneStep[lane]
              row[s * ds[3]] = 1
              lastWritePos[lane] = s
            } else {
              lastWritePos[lane] = -1
            }
          }
        }
        selfMask.mutableView(as: Float16.self).withUnsafeMutablePointer { dst, _, ds in
          for lane in 0..<currentB where laneChunk[lane] != nil {
            dst[laneStep[lane] * ds[1] + lane * ds[3]] = 0
          }
        }

        let choices: [Int]
        let stepStart = stageTiming == nil ? 0 : ProcessInfo.processInfo.systemUptime
        do {
          let arguments: [String: NDArray] = [
            "embedding": embedding, "keys": keys, "values": values,
            "cross_keys": crossK, "cross_values": crossV,
            "write": write, "self_mask": selfMask, "cross_mask": crossMask,
            "rope_cos": ropeCos, "rope_sin": ropeSin,
          ]
          if reuseOutputs {
            var outputs = InferenceFunction.MutableViews()
            outputs.insert(&nextKeys, for: "keys")
            outputs.insert(&nextValues, for: "values")
            outputs.insert(&decisionBuffer, for: "decisions")
            _ = try await stepFn.run(inputs: arguments, outputViews: consume outputs)
            swap(&keys, &nextKeys)
            swap(&values, &nextValues)
            choices = try Self.choose(decisionBuffer, batch: currentB, count: currentB)
          } else {
            var output = try await stepFn.run(inputs: arguments)
            guard let newK = output.remove("keys")?.ndArray,
              let newV = output.remove("values")?.ndArray,
              let decisions = output.remove("decisions")?.ndArray
            else { throw STTError.missingOutput("Cohere decoder output") }
            keys = newK
            values = newV
            choices = try Self.choose(decisions, batch: currentB, count: currentB)
          }
        }
        if stageTiming != nil { stepSeconds += ProcessInfo.processInfo.systemUptime - stepStart }

        var refilledLanes: [Int] = []
        var finishedChunks: [Int] = []
        for lane in 0..<currentB {
          guard let chunkIndex = laneChunk[lane] else { continue }
          let s = laneStep[lane]
          laneStep[lane] = s + 1
          if s + 1 < prompt.count { continue }
          let token = choices[lane]
          if token == 3 {
            results[chunkIndex] = laneTokens[lane]
            finishedChunks.append(chunkIndex)
            if nextChunk < inputs.count {
              let assigned = nextChunk
              nextChunk += 1
              laneChunk[lane] = assigned
              laneStep[lane] = 0
              lanePrevious[lane] = prompt[0]
              laneTokens[lane].removeAll(keepingCapacity: true)
              try loadChunkIntoLane(assigned, lane: lane)
              refilledLanes.append(lane)
            } else {
              laneChunk[lane] = nil
              laneStep[lane] = 0
              laneTokens[lane].removeAll(keepingCapacity: false)
            }
          } else {
            lanePrevious[lane] = token
            laneTokens[lane].append(token)
          }
        }
        if let onChunkCompleted, !finishedChunks.isEmpty {
          // Chained, never awaited in the step loop: consumer
          // latency must not insert gaps between decoder steps.
          let previous = completedReportChain
          let finished = finishedChunks
          completedReportChain = Task {
            await previous?.value
            for index in finished { await onChunkCompleted(index) }
          }
        }
        if !refilledLanes.isEmpty {
          selfMask.mutableView(as: Float16.self).withUnsafeMutablePointer { dst, _, ds in
            for lane in refilledLanes {
              let col = dst + lane * ds[3]
              for pos in 0..<t { col[pos * ds[1]] = -40000 }
            }
          }
          // If a long chunk just finished and all remaining lanes fit in a smaller cache bucket, shrink back!
          let activeMax =
            (0..<currentB).compactMap { laneChunk[$0] != nil ? laneStep[$0] : nil }.max() ?? 0
          if let smallerT = cacheBuckets.first(where: { $0 > activeMax }), smallerT < t {
            let newFn = try stepFunction("\(frameCap)/\(currentB)/\(smallerT)")
            let allLanes = Array(0..<currentB)
            keys = Self.compactLanes(
              from: keys, lanes: allLanes, newBatch: currentB, newLength: smallerT,
              descriptor: newFn.descriptor.inputDescriptor(of: "keys"))
            values = Self.compactLanes(
              from: values, lanes: allLanes, newBatch: currentB, newLength: smallerT,
              descriptor: newFn.descriptor.inputDescriptor(of: "values"))
            t = smallerT
            stepFn = newFn
            write = Self.allocate(
              descriptor: stepFn.descriptor.inputDescriptor(of: "write"),
              shape: [1, 1, currentB, t], fill: 0)
            lastWritePos = [Int](repeating: -1, count: currentB)
            selfMask = Self.allocate(
              descriptor: stepFn.descriptor.inputDescriptor(of: "self_mask"),
              shape: [1, t, 1, currentB], fill: -40000)
            selfMask.mutableView(as: Float16.self).withUnsafeMutablePointer { dst, _, ds in
              for lane in 0..<currentB where laneChunk[lane] != nil {
                let col = dst + lane * ds[3]
                for pos in 0..<laneStep[lane] { col[pos * ds[1]] = 0 }
              }
            }
            if reuseOutputs {
              nextKeys = Self.allocate(
                descriptor: stepFn.descriptor.outputDescriptor(of: "keys"),
                shape: [1, channels, currentB, t], fill: nil)
              nextValues = Self.allocate(
                descriptor: stepFn.descriptor.outputDescriptor(of: "values"),
                shape: [1, channels, currentB, t], fill: nil)
            }
          }
        }

        // Tail compaction: once the queue is empty, shrink to the smallest exported batch width.
        if nextChunk == inputs.count {
          let activeLanes = (0..<currentB).filter { laneChunk[$0] != nil }
          if activeLanes.isEmpty {
            await completedReportChain?.value
            return results
          }
          if let smallerB = batches.first(where: { $0 >= activeLanes.count }), smallerB < currentB {
            let maxRemStep = activeLanes.map { laneStep[$0] }.max() ?? 0
            let newBuckets = config.cacheBuckets(for: smallerB, frames: frameCap)
            guard let newT = newBuckets.first(where: { $0 > maxRemStep }) else {
              throw STTError.decoderCacheExhausted(capacity: newBuckets.last!)
            }
            let newFn = try stepFunction("\(frameCap)/\(smallerB)/\(newT)")
            keys = Self.compactLanes(
              from: keys, lanes: activeLanes, newBatch: smallerB, newLength: newT,
              descriptor: newFn.descriptor.inputDescriptor(of: "keys"))
            values = Self.compactLanes(
              from: values, lanes: activeLanes, newBatch: smallerB, newLength: newT,
              descriptor: newFn.descriptor.inputDescriptor(of: "values"))
            crossK = Self.compactLanes(
              from: crossK, lanes: activeLanes, newBatch: smallerB, newLength: frameCap,
              descriptor: newFn.descriptor.inputDescriptor(of: "cross_keys"))
            crossV = Self.compactLanes(
              from: crossV, lanes: activeLanes, newBatch: smallerB, newLength: frameCap,
              descriptor: newFn.descriptor.inputDescriptor(of: "cross_values"))
            crossMask = Self.allocate(
              descriptor: newFn.descriptor.inputDescriptor(of: "cross_mask"),
              shape: [1, frameCap, 1, smallerB], fill: -40000)
            var newChunk = [Int?](repeating: nil, count: smallerB)
            var newStep = [Int](repeating: 0, count: smallerB)
            var newPrev = [Int](repeating: prompt[0], count: smallerB)
            var newToks = [[Int]](repeating: [], count: smallerB)
            for (newLane, oldLane) in activeLanes.enumerated() {
              guard let cIdx = laneChunk[oldLane] else {
                throw STTError.invalidState("Cohere decoder active lane lost its chunk")
              }
              newChunk[newLane] = cIdx
              newStep[newLane] = laneStep[oldLane]
              newPrev[newLane] = lanePrevious[oldLane]
              newToks[newLane] = laneTokens[oldLane]
              Self.setCrossMaskLane(
                &crossMask, lane: newLane, validFrames: inputs[cIdx].frames, frameCap: frameCap)
            }
            currentB = smallerB
            cacheBuckets = newBuckets
            t = newT
            stepFn = newFn
            laneChunk = newChunk
            laneStep = newStep
            lanePrevious = newPrev
            laneTokens = newToks
            lastWritePos = [Int](repeating: -1, count: currentB)
            stepTokens = [Int](repeating: prompt[0], count: currentB)
            embedding = Self.allocate(
              descriptor: stepFn.descriptor.inputDescriptor(of: "embedding"),
              shape: [1, 1024, 1, currentB], fill: nil)
            write = Self.allocate(
              descriptor: stepFn.descriptor.inputDescriptor(of: "write"),
              shape: [1, 1, currentB, t], fill: 0)
            selfMask = Self.allocate(
              descriptor: stepFn.descriptor.inputDescriptor(of: "self_mask"),
              shape: [1, t, 1, currentB], fill: -40000)
            selfMask.mutableView(as: Float16.self).withUnsafeMutablePointer { dst, _, ds in
              for lane in 0..<currentB where laneChunk[lane] != nil {
                let col = dst + lane * ds[3]
                for pos in 0..<laneStep[lane] { col[pos * ds[1]] = 0 }
              }
            }
            ropeCos = Self.allocate(
              descriptor: stepFn.descriptor.inputDescriptor(of: "rope_cos"),
              shape: [1, 64, 1, currentB], fill: nil)
            ropeSin = Self.allocate(
              descriptor: stepFn.descriptor.inputDescriptor(of: "rope_sin"),
              shape: [1, 64, 1, currentB], fill: nil)
            decisionBuffer = Self.allocate(
              descriptor: stepFn.descriptor.outputDescriptor(of: "decisions"),
              shape: [1, 16, 1, currentB], fill: nil)
            if reuseOutputs {
              nextKeys = Self.allocate(
                descriptor: stepFn.descriptor.outputDescriptor(of: "keys"),
                shape: [1, channels, currentB, t], fill: nil)
              nextValues = Self.allocate(
                descriptor: stepFn.descriptor.outputDescriptor(of: "values"),
                shape: [1, channels, currentB, t], fill: nil)
            }
          }
        }
      }
    }

    private func decodeWave(
      _ inputs: [CohereEncodedChunk], prompt: [Int], weights: CohereCPUDecoder,
      stageTiming: (@Sendable (String, Double) -> Void)?
    ) async throws -> [[Int]] {
      guard let b = batches.first(where: { $0 >= inputs.count }) else {
        throw STTError.editorCapacityExceeded(required: inputs.count, capacity: batches.last ?? 0)
      }
      let frameCap = config.frames
      let cacheBuckets = config.cacheBuckets(for: b, frames: frameCap)
      var t = cacheBuckets[0]
      let crossFn = try crossFunction("\(frameCap)/\(b)")
      let encoded = Self.packEncoded(
        inputs, batch: b, frameCap: frameCap,
        descriptor: crossFn.descriptor.inputDescriptor(of: "encoded"))
      let crossStart = stageTiming == nil ? 0 : ProcessInfo.processInfo.systemUptime
      var cross = try await crossFn.run(inputs: ["encoded": encoded])
      stageTiming?("decoder_cross", ProcessInfo.processInfo.systemUptime - crossStart)
      guard let crossK = cross.remove("keys")?.ndArray, let crossV = cross.remove("values")?.ndArray
      else { throw STTError.missingOutput("Cohere cross cache") }

      var stepFn = try stepFunction("\(frameCap)/\(b)/\(t)")
      var crossMask = Self.allocate(
        descriptor: stepFn.descriptor.inputDescriptor(of: "cross_mask"),
        shape: [1, frameCap, 1, b], fill: -40000)
      for (lane, input) in inputs.enumerated() {
        Self.setCrossMaskLane(&crossMask, lane: lane, validFrames: input.frames, frameCap: frameCap)
      }
      let channels = config.selfChannels
      var keys = Self.allocate(
        descriptor: stepFn.descriptor.inputDescriptor(of: "keys"),
        shape: [1, channels, b, t], fill: 0)
      var values = Self.allocate(
        descriptor: stepFn.descriptor.inputDescriptor(of: "values"),
        shape: [1, channels, b, t], fill: 0)
      var nextKeys = Self.allocate(
        descriptor: stepFn.descriptor.outputDescriptor(of: "keys"),
        shape: reuseOutputs ? [1, channels, b, t] : [1, 1, 1, 1], fill: nil)
      var nextValues = Self.allocate(
        descriptor: stepFn.descriptor.outputDescriptor(of: "values"),
        shape: reuseOutputs ? [1, channels, b, t] : [1, 1, 1, 1], fill: nil)
      var decisionBuffer = Self.allocate(
        descriptor: stepFn.descriptor.outputDescriptor(of: "decisions"),
        shape: [1, 16, 1, b], fill: nil)
      var embedding = Self.allocate(
        descriptor: stepFn.descriptor.inputDescriptor(of: "embedding"),
        shape: [1, 1024, 1, b], fill: nil)
      var write = Self.allocate(
        descriptor: stepFn.descriptor.inputDescriptor(of: "write"),
        shape: [1, 1, 1, t], fill: 0)
      var selfMask = Self.allocate(
        descriptor: stepFn.descriptor.inputDescriptor(of: "self_mask"),
        shape: [1, t, 1, 1], fill: -40000)
      var ropeCos =
        ropeCosTable.isEmpty
        ? nil
        : Self.allocate(
          descriptor: stepFn.descriptor.inputDescriptor(of: "rope_cos"),
          shape: [1, 64, 1, 1], fill: nil)
      var ropeSin =
        ropeSinTable.isEmpty
        ? nil
        : Self.allocate(
          descriptor: stepFn.descriptor.inputDescriptor(of: "rope_sin"),
          shape: [1, 64, 1, 1], fill: nil)

      var tokens = [[Int]](repeating: [], count: inputs.count)
      var finished = [Bool](repeating: false, count: inputs.count)
      var previous = [Int](repeating: prompt[0], count: inputs.count)
      var stepTokens = [Int](repeating: prompt[0], count: b)
      var lastWritePos = -1
      var stepSeconds = 0.0
      defer { stageTiming?("decoder_steps", stepSeconds) }
      let maximumCache = cacheBuckets.last!
      for step in 0..<maximumCache {
        if step == t {
          let capacity = cacheBuckets.first { $0 > t }!
          stepFn = try stepFunction("\(frameCap)/\(b)/\(capacity)")
          keys = try Self.growCache(
            keys, to: capacity, descriptor: stepFn.descriptor.inputDescriptor(of: "keys"))
          values = try Self.growCache(
            values, to: capacity, descriptor: stepFn.descriptor.inputDescriptor(of: "values"))
          t = capacity
          write = Self.allocate(
            descriptor: stepFn.descriptor.inputDescriptor(of: "write"),
            shape: [1, 1, 1, t], fill: 0)
          lastWritePos = -1
          selfMask = Self.allocate(
            descriptor: stepFn.descriptor.inputDescriptor(of: "self_mask"),
            shape: [1, t, 1, 1], fill: -40000)
          selfMask.mutableView(as: Float16.self).withUnsafeMutablePointer { dst, _, ds in
            for pos in 0..<step { dst[pos * ds[1]] = 0 }
          }
          if reuseOutputs {
            nextKeys = Self.allocate(
              descriptor: stepFn.descriptor.outputDescriptor(of: "keys"),
              shape: [1, channels, b, t], fill: nil)
            nextValues = Self.allocate(
              descriptor: stepFn.descriptor.outputDescriptor(of: "values"),
              shape: [1, channels, b, t], fill: nil)
          }
        }
        try Task.checkCancellation()
        for lane in 0..<b {
          if lane < inputs.count {
            stepTokens[lane] = step < prompt.count ? prompt[step] : previous[lane]
          } else {
            stepTokens[lane] = prompt[0]
          }
        }
        try Self.fillEmbedding(
          &embedding, tokens: stepTokens, steps: [Int](repeating: step, count: b), weights: weights)
        write.mutableView(as: Float16.self).withUnsafeMutablePointer { dst, _, ds in
          if lastWritePos >= 0 { dst[lastWritePos * ds[3]] = 0 }
          dst[step * ds[3]] = 1
        }
        lastWritePos = step
        selfMask.mutableView(as: Float16.self).withUnsafeMutablePointer { dst, _, ds in
          dst[step * ds[1]] = 0
        }
        if ropeCos != nil { fillRotary(&ropeCos!, &ropeSin!, steps: [step]) }
        let choices: [Int]
        let stepStart = stageTiming == nil ? 0 : ProcessInfo.processInfo.systemUptime
        do {
          var arguments: [String: NDArray] = [
            "embedding": embedding, "keys": keys, "values": values,
            "cross_keys": crossK, "cross_values": crossV,
            "write": write, "self_mask": selfMask, "cross_mask": crossMask,
          ]
          if let ropeCos, let ropeSin {
            arguments["rope_cos"] = ropeCos
            arguments["rope_sin"] = ropeSin
          }
          if reuseOutputs {
            var outputs = InferenceFunction.MutableViews()
            outputs.insert(&nextKeys, for: "keys")
            outputs.insert(&nextValues, for: "values")
            outputs.insert(&decisionBuffer, for: "decisions")
            _ = try await stepFn.run(inputs: arguments, outputViews: consume outputs)
            swap(&keys, &nextKeys)
            swap(&values, &nextValues)
            choices =
              step + 1 < prompt.count
              ? [] : try Self.choose(decisionBuffer, batch: b, count: inputs.count)
          } else {
            var output = try await stepFn.run(inputs: arguments)
            guard let newK = output.remove("keys")?.ndArray,
              let newV = output.remove("values")?.ndArray,
              let decisions = output.remove("decisions")?.ndArray
            else { throw STTError.missingOutput("Cohere decoder output") }
            keys = newK
            values = newV
            choices =
              step + 1 < prompt.count
              ? [] : try Self.choose(decisions, batch: b, count: inputs.count)
          }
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
      throw STTError.decoderCacheExhausted(capacity: maximumCache)
    }
  }
#endif
