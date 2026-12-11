import Foundation
import Testing

@testable import Glade

private func canonicalNotice(_ name: String) throws -> String {
  let notices = URL(filePath: #filePath)
    .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    .appending(path: "Notices")
  return try String(contentsOf: notices.appending(path: name), encoding: .utf8)
}

@Test func mingCodeLicensesAreBundledWithoutDownloadingAModel() throws {
  let bundled = MingTTSNotices.licenseText()
  for name in [
    "MingTTS-NOTICE.txt", "MingTTS-LICENSE.txt", "MingTTSTokenParser-LICENSE.txt",
    "OpenFst-LICENSE.txt", "TorchAudio-LICENSE.txt", "FLA-LICENSE.txt",
  ] {
    let canonical = try canonicalNotice(name)
    #expect(!canonical.isEmpty)
    #expect(bundled.contains(canonical), "Bundled notice is missing or altered: \(name)")
  }
}

@Test func libraryNoticesAreBundledWithoutDownloadingAModel() throws {
  let bundled = GladeNotices.licenseText()
  for name in [
    "Kaldi-LICENSE.txt", "SentencePiece-NOTICE.txt", "SentencePiece-LICENSE.txt",
    "DartsClone-LICENSE.txt",
  ] {
    let canonical = try canonicalNotice(name)
    #expect(!canonical.isEmpty)
    #expect(bundled.contains(canonical), "Bundled notice is missing or altered: \(name)")
  }
}
