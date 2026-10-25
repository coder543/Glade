import CoreML
import Foundation

/// Core ML does not expose a separate on-device specialization clock. Retain
/// slow load intervals as such, rather than claiming compiler-only timings.
enum CoreMLModelLoading {
  private static func attempt(_ url: URL, _ configuration: MLModelConfiguration)
    -> ModelPreparationLog.Attempt
  {
    ModelPreparationLog.begin(
      asset: url, backend: "coreml", operation: "load",
      options: [
        "computeUnits": String(describing: configuration.computeUnits),
        "specializationStrategy": configuration.optimizationHints.specializationStrategy
          == .fastPrediction
          ? "fastPrediction" : "default",
      ], logFastUnknownLoads: true)
  }

  static func load(contentsOf url: URL, configuration: MLModelConfiguration) throws -> MLModel {
    let history = attempt(url, configuration)
    do {
      let model = try MLModel(contentsOf: url, configuration: configuration)
      history.finish()
      return model
    } catch {
      history.finish(error: error, cancelled: Task.isCancelled)
      throw error
    }
  }

  static func loadAsync(contentsOf url: URL, configuration: MLModelConfiguration) async throws
    -> MLModel
  {
    let history = attempt(url, configuration)
    do {
      let model = try await MLModel.load(contentsOf: url, configuration: configuration)
      history.finish()
      return model
    } catch {
      history.finish(error: error, cancelled: Task.isCancelled)
      throw error
    }
  }
}
