import Foundation
import Glade

public struct CommandArguments: Sendable {
  public let positionals: [String]
  public let values: [String: String]
  public let flags: Set<String>
  public init(
    _ arguments: [String], values allowedValues: Set<String>, flags allowedFlags: Set<String> = []
  ) throws {
    var positions: [String] = []
    var values: [String: String] = [:]
    var flags = Set<String>()
    var index = 0
    var literal = false
    while index < arguments.count {
      let argument = arguments[index]
      if argument == "--" {
        literal = true
      } else if !literal && allowedFlags.contains(argument) {
        guard flags.insert(argument).inserted else {
          throw GladeCatalogError.invalid("Repeated option: \(argument)")
        }
      } else if !literal && allowedValues.contains(argument) {
        index += 1
        guard index < arguments.count, !arguments[index].hasPrefix("--"), values[argument] == nil
        else { throw GladeCatalogError.invalid("Missing or repeated option: \(argument)") }
        values[argument] = arguments[index]
      } else if !literal && argument.hasPrefix("-") {
        throw GladeCatalogError.invalid("Unknown option: \(argument)")
      } else {
        positions.append(argument)
      }
      index += 1
    }
    positionals = positions
    self.values = values
    self.flags = flags
  }
  public func require(_ key: String) throws -> String {
    guard let value = values[key], !value.isEmpty else { throw GladeCatalogError.invalid("Missing \(key)") }
    return value
  }
  public func integer(_ key: String, default fallback: Int, range: ClosedRange<Int>) throws -> Int {
    guard let value = Int(values[key] ?? String(fallback)), range.contains(value) else {
      throw GladeCatalogError.invalid("Invalid \(key); expected \(range)")
    }
    return value
  }
  public func number(_ key: String, default fallback: Double, range: ClosedRange<Double>) throws
    -> Double
  {
    guard let value = Double(values[key] ?? String(fallback)), value.isFinite, range.contains(value)
    else { throw GladeCatalogError.invalid("Invalid \(key)") }
    return value
  }
}
