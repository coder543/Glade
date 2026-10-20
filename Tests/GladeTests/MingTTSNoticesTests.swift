import Foundation
import Testing

@testable import Glade

@Test func mingCodeLicensesAreBundledWithoutDownloadingAModel() throws {
  let notices = URL(filePath: #filePath)
    .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    .appending(path: "Notices")
  let bundled = MingTTSNotices.licenseText()
  for name in [
    "MingTTS-NOTICE.txt", "MingTTS-LICENSE.txt", "MingTTSTokenParser-LICENSE.txt",
    "OpenFst-LICENSE.txt",
  ] {
    let canonical = try String(contentsOf: notices.appending(path: name), encoding: .utf8)
    #expect(!canonical.isEmpty)
    #expect(bundled.contains(canonical), "Bundled notice is missing or altered: \(name)")
  }
}
