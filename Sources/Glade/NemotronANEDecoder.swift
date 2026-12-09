#if canImport(CoreAI)
  import CoreAI
  import Foundation
  import os

  /// Host controls the greedy token loop; all predictor and vocabulary arithmetic
  /// runs in the ANE-preferred graph. State never resets between audio updates.
  actor NemotronANEDecoder {
    private let bundle: NemotronModelBundle
    private let geometry: NemotronStreamingGeometry
    private let embeddings: [Float16]
    private let vocabulary: [String]
    private var step: InferenceFunction?
    private var suspendedState: State?
    private var joint: InferenceFunction?
    private var hidden: NDArray
    private var cell: NDArray
    private var prediction: NDArray
    private var spareHidden: NDArray?
    private var spareCell: NDArray?
    private var sparePrediction: NDArray?
    private var stepTokens: NDArray?
    private var jointTokens: NDArray?
    private let reuseOutputs: Bool
    private var previous: Int
    private var initial = true
    private var framesProcessed = 0
    private var tokenIDs: [Int] = []
    private var tokenFrames: [Int] = []
    private let signposter = OSSignposter(subsystem: "Glade", category: "Nemotron")

    init(bundle: NemotronModelBundle, geometry: NemotronStreamingGeometry, reuseOutputs: Bool)
      throws
    {
      self.bundle = bundle
      self.geometry = geometry
      self.reuseOutputs = reuseOutputs
      let data = try Data(contentsOf: bundle.directory.appendingPathComponent("embeddings.f16"))
      guard data.count == bundle.vocabularySize * 640 * 2 else {
        throw STTError.invalidBundle("invalid Nemotron embeddings")
      }
      embeddings = data.withUnsafeBytes { Array($0.bindMemory(to: Float16.self)) }
      vocabulary = try JSONDecoder().decode(
        [String].self,
        from: Data(contentsOf: bundle.directory.appendingPathComponent("vocabulary.json")))
      guard vocabulary.count == bundle.vocabularySize else {
        throw STTError.invalidBundle("invalid Nemotron vocabulary")
      }
      previous = bundle.blankID
      hidden = Self.tensor(channels: 1280, positions: 1)
      cell = Self.tensor(channels: 1280, positions: 1)
      prediction = Self.tensor(channels: 640, positions: 1)
    }

    func prepare() async throws -> Double? {
      guard step == nil || joint == nil else { return nil }
      let start = ProcessInfo.processInfo.systemUptime
      let asset = try CoreAIModelAsset.required(in: bundle.directory, named: "decoder")
      let functions = try await CoreAIModelAsset.loadFunctions(
        asset: asset,
        options: SpecializationOptions(preferredComputeUnitKind: .neuralEngine),
        names: [geometry.decoder_step_function, geometry.decoder_joint_function], onRetry: { _ in })
      step = functions[geometry.decoder_step_function]
      joint = functions[geometry.decoder_joint_function]
      if let suspendedState {
        restore(suspendedState)
        self.suspendedState = nil
      } else {
        try reset()
      }
      return ProcessInfo.processInfo.systemUptime - start
    }

    func reset() throws {
      if reuseOutputs, let step, let joint {
        hidden = try Self.output(step, "hidden", zeroed: true)
        cell = try Self.output(step, "cell", zeroed: true)
        prediction = try Self.output(step, "prediction", zeroed: true)
        spareHidden = try Self.output(step, "hidden")
        spareCell = try Self.output(step, "cell")
        sparePrediction = try Self.output(step, "prediction")
        stepTokens = try Self.output(step, "token")
        jointTokens = try Self.output(joint, "token")
      } else {
        hidden = Self.tensor(channels: 1280, positions: 1)
        cell = Self.tensor(channels: 1280, positions: 1)
        prediction = Self.tensor(channels: 640, positions: 1)
        spareHidden = nil
        spareCell = nil
        sparePrediction = nil
        stepTokens = nil
        jointTokens = nil
      }
      previous = bundle.blankID
      initial = true
      framesProcessed = 0
      tokenIDs.removeAll(keepingCapacity: true)
      tokenFrames.removeAll(keepingCapacity: true)
    }

    func unload() throws {
      step = nil
      joint = nil
      suspendedState = nil
      try reset()
    }

    /// Snapshots decoder state and releases the loaded functions;
    /// `prepare()` restores the snapshot instead of resetting, so a
    /// suspended stream resumes mid-utterance. Spare output buffers are
    /// retained (they are small and reused on resume).
    func suspend() {
      suspendedState = checkpoint()
      step = nil
      joint = nil
    }

    func snapshot() -> (text: String, ids: [Int], frames: [Int]) {
      (
        tokenIDs.map { vocabulary[$0] }.joined().replacingOccurrences(of: "▁", with: " ")
          .trimmingCharacters(in: .whitespaces), tokenIDs, tokenFrames
      )
    }

    struct State: Sendable {
      let hidden: [Float16], cell: [Float16], prediction: [Float16]
      let previous: Int, initial: Bool, framesProcessed: Int
      let tokenIDs: [Int], tokenFrames: [Int]
    }

    func checkpoint() -> State {
      State(
        hidden: NemotronStateCopy.elements(hidden), cell: NemotronStateCopy.elements(cell),
        prediction: NemotronStateCopy.elements(prediction), previous: previous, initial: initial,
        framesProcessed: framesProcessed, tokenIDs: tokenIDs, tokenFrames: tokenFrames)
    }

    func restore(_ state: State) {
      NemotronStateCopy.overwrite(state.hidden, in: &hidden)
      NemotronStateCopy.overwrite(state.cell, in: &cell)
      NemotronStateCopy.overwrite(state.prediction, in: &prediction)
      previous = state.previous
      initial = state.initial
      framesProcessed = state.framesProcessed
      tokenIDs = state.tokenIDs
      tokenFrames = state.tokenFrames
    }

    func decode(_ encoded: [Float]) async throws {
      let positions = geometry.query_positions
      guard let step, let joint else {
        throw STTError.invalidState("Nemotron ANE decoder is not prepared")
      }
      guard encoded.count == 640 * positions, encoded.allSatisfy(\.isFinite) else {
        throw STTError.invalidInput("invalid Nemotron ANE decoder input")
      }
      var decisions: [Int] = []
      var firstDecision = 0
      var decisionEnd = 0
      for frame in 0..<positions {
        for _ in 0..<bundle.maximumSymbols {
          try Task.checkCancellation()
          let needsPredictor = initial || previous != bundle.blankID
          if needsPredictor || frame >= decisionEnd {
            // Speculative decisions are valid only while the predictor
            // is unchanged. A nonblank invalidates the remainder.
            var features = [Float16](repeating: 0, count: 640 * positions)
            for c in 0..<640 {
              for t in frame..<positions {
                features[c * positions + t - frame] = Float16(encoded[c * positions + t])
              }
            }
            var inputs = [
              "encoder": Self.tensor(channels: 640, positions: positions, values: features)
            ]
            if needsPredictor {
              inputs["embedding"] = Self.tensor(
                channels: 640, positions: 1,
                values: Array(embeddings[previous * 640..<(previous + 1) * 640]))
              inputs["hidden"] = hidden
              inputs["cell"] = cell
            } else {
              inputs["prediction"] = prediction
            }
            let name: StaticString =
              needsPredictor ? "Nemotron decoder step" : "Nemotron decoder joint"
            let token: NDArray
            do {
              let interval = signposter.beginInterval(name, id: signposter.makeSignpostID())
              defer { signposter.endInterval(name, interval) }
            if reuseOutputs {
              var nextTokens = needsPredictor ? stepTokens! : jointTokens!
              if needsPredictor { stepTokens = nil } else { jointTokens = nil }
              var outputViews = InferenceFunction.MutableViews()
              outputViews.insert(&nextTokens, for: "token")
              if needsPredictor {
                var nextHidden = spareHidden!
                var nextCell = spareCell!
                var nextPrediction = sparePrediction!
                spareHidden = nil
                spareCell = nil
                sparePrediction = nil
                outputViews.insert(&nextHidden, for: "hidden")
                outputViews.insert(&nextCell, for: "cell")
                outputViews.insert(&nextPrediction, for: "prediction")
                _ = try await step.run(inputs: inputs, outputViews: consume outputViews)
                spareHidden = hidden
                spareCell = cell
                sparePrediction = prediction
                hidden = nextHidden
                cell = nextCell
                prediction = nextPrediction
                stepTokens = nextTokens
                initial = false
              } else {
                _ = try await joint.run(inputs: inputs, outputViews: consume outputViews)
                jointTokens = nextTokens
              }
              token = nextTokens
            } else {
              var result = try await (needsPredictor ? step : joint).run(inputs: inputs)
              guard let output = result.remove("token")?.ndArray else {
                throw STTError.missingOutput("Nemotron token")
              }
              token = output
              if needsPredictor {
                guard let h = result.remove("hidden")?.ndArray,
                  let c = result.remove("cell")?.ndArray,
                  let p = result.remove("prediction")?.ndArray
                else { throw STTError.missingOutput("Nemotron predictor") }
                hidden = h
                cell = c
                prediction = p
                initial = false
              }
            }
              decisions = try Self.decisions(
                token, count: positions - frame, vocabularySize: bundle.vocabularySize,
                positions: positions)
            }
            firstDecision = frame
            decisionEnd = positions
          }
          previous = decisions[frame - firstDecision]
          if previous == bundle.blankID { break }
          tokenIDs.append(previous)
          tokenFrames.append(framesProcessed + frame)
        }
      }
      framesProcessed += positions
    }

    private static func decisions(_ token: NDArray, count: Int, vocabularySize: Int, positions: Int)
      throws -> [Int]
    {
      try token.view(as: Float16.self).withUnsafePointer { p, shape, s in
        guard shape[0] == 1, shape[1] == 2, shape[2] == 1, shape[3] == positions else {
          throw STTError.stageFailed("Nemotron ANE decoder", "invalid token output shape")
        }
        return try (0..<count).map { t in
          let part = Float(p[t * s[3]])
          let local = Float(p[s[1] + t * s[3]])
          guard part.isFinite, local.isFinite, part >= 0, part.rounded() == part,
            local >= 0, local < 2048, local.rounded() == local,
            part < Float((vocabularySize + 2047) / 2048)
          else { throw STTError.nonfiniteOutput }
          let id = Int(part) * 2048 + Int(local)
          guard id < vocabularySize else {
            throw STTError.stageFailed("Nemotron ANE decoder", "invalid token ID")
          }
          return id
        }
      }
    }

    private static func tensor(channels: Int, positions: Int, values: [Float16]? = nil) -> NDArray {
      var array = NDArray(shape: [1, channels, 1, positions], scalarType: .float16)
      let values = values ?? [Float16](repeating: 0, count: channels * positions)
      var view = array.mutableView(as: Float16.self)
      values.withUnsafeBufferPointer { view.copyElements(fromContentsOf: $0) }
      return array
    }

    private static func output(_ function: InferenceFunction, _ name: String, zeroed: Bool = false)
      throws -> NDArray
    {
      guard case .ndArray(let descriptor) = function.descriptor.outputDescriptor(of: name) else {
        throw STTError.missingOutput(name)
      }
      var array: NDArray
      if let layout = descriptor.interleaveLayout {
        array = NDArray(
          shape: descriptor.shape, scalarType: descriptor.scalarType,
          strides: descriptor.preferredStrides, interleaveLayout: layout)
      } else {
        array = NDArray(
          shape: descriptor.shape, scalarType: descriptor.scalarType,
          strides: descriptor.preferredStrides)
      }
      if zeroed {
        let zeros = [Float16](repeating: 0, count: descriptor.shape.reduce(1, *))
        var view = array.mutableView(as: Float16.self)
        zeros.withUnsafeBufferPointer { view.copyElements(fromContentsOf: $0) }
      }
      return array
    }
  }
#endif
