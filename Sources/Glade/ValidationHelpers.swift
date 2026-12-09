import Foundation

extension Array where Element == Int {
  /// True when strictly increasing (sorted with no duplicates). Cheaper
  /// and clearer than comparing against `Array(Set(self)).sorted()`.
  var isStrictlyIncreasing: Bool {
    zip(self, dropFirst()).allSatisfy(<)
  }
}
