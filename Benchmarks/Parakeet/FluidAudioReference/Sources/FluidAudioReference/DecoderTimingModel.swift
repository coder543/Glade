@preconcurrency import CoreML
import Foundation

/// Research-only timing of FluidAudio's synchronous decoder calls. The loaded
/// model, inputs, prediction options and outputs are forwarded unchanged.
final class DecoderTiming: @unchecked Sendable {
    private let lock = NSLock()
    private var rows: [String: [String: Double]] = [:]

    func record(_ name: String, seconds: Double) {
        lock.lock(); defer { lock.unlock() }
        rows[name, default: [:]]["calls", default: 0] += 1
        rows[name, default: [:]]["seconds", default: 0] += seconds
    }

    func reset() {
        lock.lock(); defer { lock.unlock() }
        rows.removeAll(keepingCapacity: true)
    }

    func snapshot() -> [String: [String: Double]] {
        lock.lock(); defer { lock.unlock() }
        return rows
    }
}

nonisolated final class DecoderTimingModel: MLModel {
    private let wrapped: MLModel
    private let name: String
    private let timing: DecoderTiming

    init(wrapping model: MLModel, name: String, timing: DecoderTiming) {
        wrapped = model; self.name = name; self.timing = timing
        super.init()
    }

    override var modelDescription: MLModelDescription { wrapped.modelDescription }

    override func prediction(from input: any MLFeatureProvider,
                             options: MLPredictionOptions) throws -> any MLFeatureProvider {
        let start = ProcessInfo.processInfo.systemUptime
        defer { timing.record(name, seconds: ProcessInfo.processInfo.systemUptime-start) }
        return try wrapped.prediction(from: input, options: options)
    }
}
