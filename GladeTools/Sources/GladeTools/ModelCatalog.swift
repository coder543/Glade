import Foundation
import Glade
import GladeMOSS
import GladeMingTiny

extension GladeCatalogModel {
  public func validateBundle(at directory: URL) throws {
    if isCoreAISpeechModel {
      let files = try speechModelFiles(at: directory)
      guard
        files.allSatisfy({
          FileManager.default.fileExists(atPath: directory.appending(path: $0).path)
        })
      else {
        throw GladeCatalogError.invalid("Incomplete speech bundle")
      }
      return
    }
    switch family {
    case .granite: _ = try GraniteNARModelBundle(directory: directory)
    case .turboCTC: _ = try TurboCTCModelBundle(directory: directory)
    case .parakeet: _ = try ParakeetModelBundle(directory: directory)
    case .hybrid: _ = try ParakeetHybridModelBundle(directory: directory)
    case .hybridCoreML: _ = try CoreMLHybridModelBundle(directory: directory)
    case .cohere: _ = try CohereModelBundle(directory: directory)
    case .qwenASR: _ = try QwenASRModelBundle(directory: directory)
    case .nemotron: _ = try NemotronModelBundle(directory: directory)
    case .qwenAligner: _ = try QwenForcedAlignerBundle(directory: directory)
    case .mfa: _ = try MFAForcedAlignerBundle(directory: directory)
    case .diarizer: _ = try NemotronDiarizationModelBundle(directory: directory)
    case .silero:
      guard
        FileManager.default.fileExists(
          atPath: directory.appending(path: "silero.aimodel/main.mlirb").path)
      else {
        throw GladeCatalogError.invalid("Incomplete Silero bundle")
      }
    case .kokoro: _ = try KokoroModelBundle(directory: directory)
    case .paradee: _ = try ParadeeModelBundle(directory: directory)
    case .pocket: _ = try PocketModelBundle(directory: directory)
    case .moss:
      _ = try MOSSModelBundle(
        languageDirectory: directory.appending(path: "language"),
        codecDirectory: directory.appending(path: "codec"))
    case .mossLocal:
      _ = try MOSSLocalModelBundle(
        languageDirectory: directory.appending(path: "language"),
        codecDirectory: directory.appending(path: "codec"))
    case .mossNano: _ = try MOSSNanoModelBundle(directory: directory)
    case .mingTTS: _ = try MingTTSModelBundle(directory: directory)
    case .mingTiny: _ = try MingTinyModelBundle(directory: directory)
    }
  }
}
