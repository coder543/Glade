import Foundation

public enum GraniteComputePolicy: String, Sendable {
    /// Prefer the Neural Engine for every graph. Core AI may still fall back.
    case ane
    /// Experimental: run roughly one of each four independent encoder tiles on the GPU
    /// concurrently with the remaining tiles on ANE (one of two for two-tile inputs).
    /// Requires tiled assets.
    case hybrid
}
