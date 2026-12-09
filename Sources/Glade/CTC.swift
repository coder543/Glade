import Foundation

public enum STTError: Error, LocalizedError, Sendable {
  case unsupportedPlatform
  case invalidBundle(String)
  case unsupportedConfiguration(String)
  case busy
  case invalidState(String)
  case invalidInput(String)
  case unsupportedLanguage(String)
  case audioConversionFailed(String)
  case inputTooLong
  case editorCapacityExceeded(required: Int, capacity: Int)
  case decoderCacheExhausted(capacity: Int)
  case missingOutput(String)
  case nonfiniteOutput
  case stageFailed(String, String)

  public var errorDescription: String? {
    switch self {
    case .unsupportedPlatform:
      "This speech model is unavailable on this platform (Core AI models require a physical Apple device)."
    case .invalidBundle(let reason): "Invalid speech model: \(reason)"
    case .unsupportedConfiguration(let reason): "Unsupported speech model configuration: \(reason)"
    case .busy: "The speech model is already busy with another operation."
    case .invalidState(let detail): detail
    case .invalidInput(let detail): detail
    case .unsupportedLanguage(let detail): detail
    case .audioConversionFailed(let detail): detail
    case .inputTooLong:
      "This recording or its draft exceeds the installed model’s supported input capacity."
    case .editorCapacityExceeded(let required, let capacity):
      "The STT draft needs \(required) editor positions; this graph supports \(capacity). Split the audio chunk and retry."
    case .decoderCacheExhausted(let capacity):
      "The speech decoder exhausted its \(capacity)-position token cache."
    case .missingOutput(let name): "The speech model did not produce \(name)."
    case .nonfiniteOutput: "The speech model produced an invalid numerical result."
    case .stageFailed(let stage, let detail): "Speech model \(stage) failed: \(detail)"
    }
  }
}

public enum STTCTC {
  /// Collapse repeats while retaining each nonblank run's acoustic interval.
  /// Blank-separated repeated labels remain separate tokens.
  static func alignedCollapse(_ ids: [Int], blank: Int) -> (
    tokens: [Int], starts: [Int], ends: [Int]
  ) {
    var tokens: [Int] = []
    var starts: [Int] = []
    var ends: [Int] = []
    var previous: Int?
    for (frame, id) in ids.enumerated() {
      if id != blank {
        if id != previous {
          tokens.append(id)
          starts.append(frame)
          ends.append(frame + 1)
        } else {
          ends[ends.count - 1] = frame + 1
        }
      }
      previous = id
    }
    return (tokens, starts, ends)
  }
  public static func collapse(_ ids: [Int], blank: Int) -> [Int] {
    var result: [Int] = []
    var previous: Int?
    for id in ids {
      if id != previous, id != blank { result.append(id) }
      previous = id
    }
    return result
  }

  public static func editSlots(_ ids: [Int], blank: Int, minimum: Int = 8) -> [Int] {
    var result = [Int](repeating: blank, count: max(2 * ids.count + 1, minimum))
    for (i, id) in ids.enumerated() { result[2 * i + 1] = id }
    return result
  }

  /// Partition maxima are in vocabulary order. Keep the first index on ties.
  static func winners(
    scores: [Float16], indices: [Float16], positions: Int,
    partitionSize: Int, vocabularySize: Int
  ) throws -> [Int] {
    guard positions > 0, scores.count == indices.count, scores.count % positions == 0 else {
      throw STTError.stageFailed("CTC decode", "invalid vocabulary output shape")
    }
    let partitions = scores.count / positions
    var result = [Int](repeating: 0, count: positions)
    for position in 0..<positions {
      var best = -Float16.infinity
      for partition in 0..<partitions {
        let offset = partition * positions + position
        guard scores[offset].isFinite, indices[offset].isFinite else {
          throw STTError.nonfiniteOutput
        }
        let local = Int(indices[offset])
        guard indices[offset] == Float16(local), local >= 0, local < partitionSize,
          partition * partitionSize + local < vocabularySize
        else {
          throw STTError.stageFailed("CTC decode", "invalid vocabulary index")
        }
        if scores[offset] > best {
          best = scores[offset]
          result[position] = partition * partitionSize + local
        }
      }
    }
    return result
  }
}
