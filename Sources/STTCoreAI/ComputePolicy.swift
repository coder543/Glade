import Foundation

public enum GraniteComputePolicy: String, Sendable {
    /// Prefer the Neural Engine for every graph. Core AI may still fall back.
    case ane
    /// Experimental: run roughly one of each four independent encoder tiles on the GPU
    /// concurrently with the remaining tiles on ANE (one of two for two-tile inputs).
    /// Requires tiled assets.
    case hybrid
    /// Also overlap the first editor key tile on GPU with remaining key tiles
    /// on ANE. Full attention and the original softmax merge order are retained.
    case hybridAttention = "hybrid-attention"
}
