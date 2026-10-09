import Foundation
import Glade
import MLX

public enum MOSSError: Error, LocalizedError, Sendable {
    case invalidBundle(String), numericalFailure, streamingRecoveryUnavailable
    public var errorDescription: String? {
        switch self {
        case .invalidBundle(let detail): "Invalid MOSS bundle: \(detail)"
        case .numericalFailure: "MOSS produced invalid numerical output."
        case .streamingRecoveryUnavailable:
            "MOSS reached its generation limit without a verified cut in the retained audio. Previously delivered audio is preserved."
        }
    }
}
