#if canImport(CoreAI)
  import Foundation

  /// Display policy only. The decoder retains its original tokens and state.
  /// Sentence punctuation in the speculative suffix waits for the quality stream;
  /// otherwise each quality rebase can remove and immediately re-predict it.
  struct NemotronPreviewPunctuation: Sendable {
    private let pieces: [String]
    private let punctuation: Set<Int>

    init(pieces: [String]) {
      self.pieces = pieces.map { $0.replacingOccurrences(of: "▁", with: " ") }
      // Preserve word-internal apostrophes and hyphens. The qualified English
      // vocabulary encodes these sentence marks as standalone tokens.
      let deferred: Set<String> = [".", "..", "...", "…", "?", "!", ",", ":", ";", "\""]
      punctuation = Set(pieces.indices.filter { deferred.contains(pieces[$0]) })
    }

    func display(preview: NemotronStreamingUpdate, quality: NemotronStreamingUpdate) throws
      -> NemotronStreamingUpdate
    {
      let ids = preview.tokenIDs
      guard ids.count == preview.tokenFrames.count, ids.starts(with: quality.tokenIDs),
        ids.allSatisfy({ pieces.indices.contains($0) })
      else {
        throw GraniteError.invalidBundle("invalid Nemotron preview token history")
      }
      let removed = Set(
        ids.indices.dropFirst(quality.tokenIDs.count).filter { index in
          guard punctuation.contains(ids[index]) else { return false }
          let mark = pieces[ids[index]]
          let before = index > 0 ? pieces[ids[index - 1]].last : nil
          let after = index + 1 < ids.count ? pieces[ids[index + 1]].first : nil
          // Keep numerical separators and interior dots in abbreviations or
          // domains. Whitespace before the next word distinguishes a sentence
          // boundary; no lexical character is withheld.
          if mark == ".", let after, after.isNumber { return false }
          if [".", ",", ":"].contains(mark), let before, let after,
            before.isNumber && after.isNumber
          {
            return false
          }
          if mark == ".", let before, let after, before.isLetter && after.isLetter { return false }
          return true
        })
      guard !removed.isEmpty else { return preview }
      let kept = ids.indices.filter { !removed.contains($0) }
      let visibleIDs = kept.map { ids[$0] }
      let frames = kept.map { preview.tokenFrames[$0] }
      let text = visibleIDs.map { pieces[$0] }.joined().trimmingCharacters(in: .whitespaces)
      let words: [STTWordTiming]?
      if preview.wordTimings != nil {
        let tokens = try STTWordAlignment.tokens(
          ids: visibleIDs, starts: frames, ends: frames.map { $0 + 1 },
          frameSeconds: 0.08, audioSeconds: Double(preview.samplesReceived) / 16000)
        words = try STTWordAlignment.words(
          pieces: visibleIDs.map { Array(pieces[$0].utf8) }, timings: tokens)
      } else {
        words = nil
      }
      return NemotronStreamingUpdate(
        text: text, tokenIDs: visibleIDs, tokenFrames: frames,
        samplesReceived: preview.samplesReceived, encoderUpdates: preview.encoderUpdates,
        wordTimings: words)
    }
  }
#endif
