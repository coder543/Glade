import Foundation
import Glade

public struct ExampleVoice: Identifiable, Codable, Sendable {
  private struct MingReference: Codable, Sendable {
    let audioFile, transcript: String
  }
  public let id, name, audioFile, attribution, license, source: String
  public let codesFiles: [String: String]
  public let transcript: String?
  private let mingReference: MingReference?

  fileprivate var forMing: Self {
    guard let reference = mingReference else { return self }
    return Self(
      id: id, name: name, audioFile: reference.audioFile, attribution: attribution,
      license: license, source: source, codesFiles: [:], transcript: reference.transcript,
      mingReference: nil)
  }

  public var audioURL: URL? { resource(audioFile) }
  public func codesURL(for family: ModelFamily) -> URL? {
    codesFiles[family.rawValue].flatMap(resource)
  }
  private func resource(_ filename: String) -> URL? {
    Bundle.module.url(
      forResource: (filename as NSString).deletingPathExtension,
      withExtension: (filename as NSString).pathExtension)
  }
}

public enum ExampleVoices {
  public static let all: [ExampleVoice] = {
    guard let url = Bundle.module.url(forResource: "examples", withExtension: "json"),
      let data = try? Data(contentsOf: url)
    else { return [] }
    return (try? JSONDecoder().decode([ExampleVoice].self, from: data)) ?? []
  }()

  public static func forModel(_ family: ModelFamily) -> [ExampleVoice] {
    if [.mingTTS, .mingTiny].contains(family) {
      return all.map(\.forMing).filter {
        !($0.transcript?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true)
      }
    }
    if family == .pocket { return all }
    return all.filter { $0.codesFiles[family.rawValue] != nil }
  }
}
