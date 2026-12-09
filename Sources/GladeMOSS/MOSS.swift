import Foundation
import Glade
import MLX

public enum MOSSError: Error, LocalizedError, Sendable {
  case invalidBundle(String)
  case invalidInput(String)
  case backendFailure(stage: String, detail: String)
  case numericalFailure, streamingRecoveryUnavailable
  public var errorDescription: String? {
    switch self {
    case .invalidBundle(let detail): "Invalid MOSS bundle: \(detail)"
    case .invalidInput(let detail): detail
    case .backendFailure(let stage, let detail): "\(stage) failed: \(detail)"
    case .numericalFailure: "MOSS produced invalid numerical output."
    case .streamingRecoveryUnavailable:
      "MOSS reached its generation limit without a verified cut in the retained audio. Previously delivered audio is preserved."
    }
  }
}

/// MLX's default error handler traps. Keep GPU failures inside Swift's error
/// path so hosts can preserve their UI and display the actual backend message.
enum MOSSBackend {
  static func perform<Result>(_ stage: String, _ body: () throws -> Result) throws -> Result {
    do {
      return try MLX.withError(body)
    } catch let error as MLXError {
      throw MOSSError.backendFailure(stage: stage, detail: error.localizedDescription)
    }
  }
}
