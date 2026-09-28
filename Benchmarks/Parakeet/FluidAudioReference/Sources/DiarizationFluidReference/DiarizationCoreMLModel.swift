@preconcurrency import CoreML

/// FluidAudio 0.17.1 hardcodes FP16 output backings. Nemotron's exported output
/// descriptions specify FP32, which Core ML requires when it falls back to GPU.
/// Keep reusable buffers, but allocate their types and shapes from the model.
/// Prediction is forwarded to the already-loaded model without changing its
/// compute units; the Neural Engine remains eligible with `.all`.
/// The owning diarization actor serializes prediction calls.
nonisolated final class DiarizationCoreMLModel: MLModel {
    private let wrapped: MLModel
    private let outputBackings: [String: MLMultiArray]

    init(wrapping model: MLModel) throws {
        wrapped = model
        outputBackings = try model.modelDescription.outputDescriptionsByName
            .filter { ["speaker_preds", "speaker_preds_10ms", "chunk_pre_encode_embs"].contains($0.key) }
            .reduce(into: [:]) { result, output in
                guard let constraint = output.value.multiArrayConstraint else { return }
                result[output.key] = try MLMultiArray(shape: constraint.shape, dataType: constraint.dataType)
            }
        super.init()
    }

    override func prediction(from input: any MLFeatureProvider,
                             options: MLPredictionOptions) throws -> any MLFeatureProvider {
        options.outputBackings = outputBackings
        return try wrapped.prediction(from: input, options: options)
    }
}
