import Foundation

/// License texts for library components not covered by `MingTTSNotices` or
/// `MisakiPhonemizer`: the vendored Kaldi alignment and feature code in
/// STTMFA (OpenFst's text is bundled with the Ming set, which also executes
/// normalization transducers) and the Swift SentencePiece BPE port with its
/// Darts-clone normalization-map reader. Canonical copies live in the
/// repository `Notices/` directory; model-bundle licenses travel with the
/// bundles themselves.
public enum GladeNotices {
  public static func licenseText() -> String {
    [
      "Kaldi-LICENSE", "SentencePiece-NOTICE", "SentencePiece-LICENSE", "DartsClone-LICENSE",
    ].compactMap { name in
      Bundle.module.url(forResource: name, withExtension: "txt").flatMap {
        try? String(contentsOf: $0, encoding: .utf8)
      }
    }.joined(separator: "\n\n")
  }
}
