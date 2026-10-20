import Foundation

/// Licenses for Ming's native runtime and text frontend, available without weights.
public enum MingTTSNotices {
  public static func licenseText() -> String {
    [
      "MingTTS-NOTICE", "MingTTS-LICENSE", "MingTTSTokenParser-LICENSE", "OpenFst-LICENSE",
      "TorchAudio-LICENSE", "FLA-LICENSE", "CAMPPlus-LICENSE",
    ].compactMap { name in
      Bundle.module.url(forResource: name, withExtension: "txt").flatMap {
        try? String(contentsOf: $0, encoding: .utf8)
      }
    }.joined(separator: "\n\n")
  }
}
