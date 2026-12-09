import Foundation

extension Array where Element == Int {
  /// True when strictly increasing (sorted with no duplicates). Cheaper
  /// and clearer than comparing against `Array(Set(self)).sorted()`.
  var isStrictlyIncreasing: Bool {
    zip(self, dropFirst()).allSatisfy(<)
  }
}

/// Shared bundle-JSON decoding: file and decode failures surface as
/// `STTError.invalidBundle` instead of leaking CocoaError/DecodingError
/// inconsistently across bundle families.
enum BundleJSON {
  static func decode<T: Decodable>(
    _ type: T.Type, directory: URL, file: String = "metadata.json",
    convertFromSnakeCase: Bool = false
  ) throws -> T {
    let decoder = JSONDecoder()
    if convertFromSnakeCase { decoder.keyDecodingStrategy = .convertFromSnakeCase }
    do {
      return try decoder.decode(
        type, from: Data(contentsOf: directory.appendingPathComponent(file)))
    } catch let error as STTError {
      throw error
    } catch let decodingError as DecodingError {
      throw STTError.invalidBundle(
        "missing or invalid \(file): \(decodingError.localizedDescription)")
    } catch let cocoa as CocoaError {
      throw STTError.invalidBundle(
        "missing or invalid \(file): \(cocoa.localizedDescription)")
    }
  }
}
