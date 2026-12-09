import Foundation

/// Preserve every scalar and split only at character boundaries. Prefer a
/// sentence ending, then whitespace, within each native phoneme token budget.
enum TTSPhonemePlan {
  static func split(_ input: String, capacity: Int) throws -> [String] {
    guard capacity > 0 else { throw TTSError.invalidRequest("Invalid phoneme capacity") }
    var result: [String] = []
    var start = input.startIndex
    while start < input.endIndex {
      var end = start
      var count = 0
      var sentence: String.Index?
      var space: String.Index?
      while end < input.endIndex {
        let character = input[end]
        let size = character.unicodeScalars.count
        if count + size > capacity { break }
        count += size
        end = input.index(after: end)
        if ".!?;".contains(character) { sentence = end }
        if character.isWhitespace { space = end }
      }
      guard end > start else {
        throw TTSError.invalidRequest("A phoneme character exceeds the native token capacity")
      }
      let cut = end == input.endIndex ? end : sentence ?? space ?? end
      result.append(String(input[start..<cut]))
      start = cut
    }
    return result
  }
  static func units(
    _ requests: [TTSRequest], capacity: Int, model: String,
    phonemize: (TTSRequest, Int) throws -> [MisakiPhonemizer.Unit],
    validate: (TTSRequest) throws -> Void
  ) throws -> [TTSWorkUnit] {
    try requests.enumerated().flatMap { index, request in
      try validate(request)
      if case .text = request.input {
        return try phonemize(request, capacity).enumerated().map { part, unit in
          var piece = request
          piece.input = .text(unit.text)
          piece.seed = request.seed &+ UInt64(part)
          piece.preparedPhonemes = unit.phonemes
          return TTSWorkUnit(order: [index, part], request: piece)
        }
      }
      guard case .phonemes(let value) = request.input else {
        throw TTSError.unsupportedInput("Invalid \(model) input")
      }
      return try split(value, capacity: capacity).enumerated().map { part, text in
        var piece = request
        piece.input = .phonemes(text)
        piece.seed = request.seed &+ UInt64(part)
        return TTSWorkUnit(order: [index, part], request: piece)
      }
    }
  }
}

#if canImport(CoreAI)
  extension KokoroSynthesizer: TTSBatchSessionBackend {
    package nonisolated var synthesisCapabilities: TTSSynthesisCapabilities {
      TTSSynthesisCapabilities(
        maximumBatchSize: maximumBatchSize, supportsVoiceSelection: true,
        supportsLanguageSelection: true, supportsSpeedControl: true, supportsSeed: true,
        supportsPhonemeInput: true)
    }
    package func planRequests(_ requests: [TTSRequest]) throws -> [TTSWorkUnit] {
      return try TTSPhonemePlan.units(
        requests, capacity: bundle.tokenCapacity - 2, model: "Kokoro",
        phonemize: { request, capacity in
          guard case .text(let text) = request.input else {
            throw TTSError.invalidRequest("Expected synthesis text")
          }
          return try ensureTextFrontend(language: requestLanguage(request)).plan(
            text, capacity: capacity)
        }
      ) { request in
        _ = try requestVoice(request)
      }
    }
    package func batchCount(for units: ArraySlice<TTSWorkUnit>) -> Int {
      guard let first = units.first else { return 0 }
      return units.prefix(maximumBatchSize).prefix {
        (try? requestVoice($0.request)) == (try? requestVoice(first.request))
          && $0.request.speed == first.request.speed
      }.count
    }
    package func renderBatch(_ units: [TTSWorkUnit]) async throws -> [TTSOutputChunk] {
      let phonemes = try units.map { unit in
        if let prepared = unit.request.preparedPhonemes { return prepared }
        let frontend = try ensureTextFrontend(language: requestLanguage(unit.request))
        return try MisakiTTSInput.phonemes(unit.request, frontend: frontend)
      }
      do {
        let results = try await synthesizeBatch(
          phonemes: phonemes, voice: try requestVoice(units[0].request),
          speed: units[0].request.speed, seeds: units.map { $0.request.seed })
        return try zip(units, results).map { unit, result in
          TTSOutputChunk(
            order: unit.order, input: unit.request.input,
            audio: try TTSAudio(pcm: result.pcm, sampleRate: result.sampleRate))
        }
      } catch {
        guard TTSBoundedRenderer.isCapacityError(error) else { throw error }
        var results: [TTSOutputChunk] = []
        for unit in units {
          results.append(
            TTSOutputChunk(
              order: unit.order, input: unit.request.input,
              audio: try await synthesize(unit.request)))
        }
        return results
      }
    }
  }

  extension ParadeeSynthesizer: TTSBatchSessionBackend {
    package nonisolated var synthesisCapabilities: TTSSynthesisCapabilities {
      // Voice/language are honored within the built-in American-English
      // constraint; the plan guards reject anything else.
      TTSSynthesisCapabilities(
        supportsVoiceSelection: true, supportsLanguageSelection: true,
        supportsSpeedControl: true, supportsSeed: true, supportsPhonemeInput: true)
    }
    package func planRequests(_ requests: [TTSRequest]) throws -> [TTSWorkUnit] {
      let frontend = try ensureTextFrontend()
      return try TTSPhonemePlan.units(
        requests, capacity: bundle.tokenCapacity - 2, model: "Paradee",
        phonemize: { request, capacity in
          guard case .text(let text) = request.input,
            try MisakiTTSInput.language(request) == .americanEnglish
          else { throw TTSError.unsupportedInput("Paradee provides American English") }
          return try frontend.planParadee(text, capacity: capacity)
        }
      ) { request in
        guard request.voice == nil || request.voice == "af_heart" else {
          throw TTSError.invalidRequest("Paradee supports its built-in voice only")
        }
        // Phoneme input never reaches the phonemizer closure below,
        // so enforce the language constraint here for all inputs.
        guard try MisakiTTSInput.language(request) == .americanEnglish else {
          throw TTSError.unsupportedInput("Paradee provides American English")
        }
      }
    }
    package func batchCount(for units: ArraySlice<TTSWorkUnit>) -> Int { min(1, units.count) }
    package func renderBatch(_ units: [TTSWorkUnit]) async throws -> [TTSOutputChunk] {
      let unit = units[0]
      return [
        TTSOutputChunk(
          order: unit.order, input: unit.request.input, audio: try await synthesize(unit.request))
      ]
    }
  }

  extension PocketSynthesizer: TTSBatchSessionBackend, TTSIncrementalUnitBackend {
    package nonisolated var synthesisCapabilities: TTSSynthesisCapabilities {
      TTSSynthesisCapabilities(
        incrementalAudio: true, supportsVoiceSelection: true,
        supportsLanguageSelection: true, supportsSeed: true)
    }
    package func planRequests(_ requests: [TTSRequest]) throws -> [TTSWorkUnit] {
      try requests.enumerated().flatMap { index, request in
        guard case .text(let text) = request.input else {
          throw TTSError.unsupportedInput("Pocket requires text")
        }
        guard request.speed == 1 else {
          throw TTSError.invalidRequest("Pocket supports native speed")
        }
        let planned = try plannedRequest(request)
        return try textChunks(text, language: planned.language, voice: planned.voice).enumerated()
          .map { part, text in
            var piece = planned
            piece.input = .text(text)
            piece.seed = request.seed &+ UInt64(part)
            return TTSWorkUnit(order: [index, part], request: piece)
          }
      }
    }
    package func batchCount(for units: ArraySlice<TTSWorkUnit>) -> Int { min(1, units.count) }
    package func renderBatch(_ units: [TTSWorkUnit]) async throws -> [TTSOutputChunk] {
      let unit = units[0]
      return [
        TTSOutputChunk(
          order: unit.order, input: unit.request.input, audio: try await synthesize(unit.request))
      ]
    }
    package func streamUnit(
      _ request: TTSRequest,
      receive: @escaping @Sendable (TTSAudio) async throws -> Void
    ) async throws {
      guard case .text(let text) = request.input else {
        throw TTSError.unsupportedInput("Pocket requires text")
      }
      _ = try await synthesize(
        text: text, language: request.language, voice: request.voice, seed: request.seed
      ) { pcm in
        try await receive(try TTSAudio(pcm: pcm, sampleRate: 24000))
      }
    }
  }
#endif
