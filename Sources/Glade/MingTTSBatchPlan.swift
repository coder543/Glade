/// Preserve source identity while packing only supported, occupied lane counts.
enum MingTTSBatchPlan {
  static func groups(_ indices: [Int], sizes: [Int]) -> [[Int]] {
    precondition(sizes.first == 1 && sizes == Set(sizes).sorted())
    var result: [[Int]] = []
    var start = 0
    while start < indices.count {
      let count = sizes.last { $0 <= indices.count - start }!
      result.append(Array(indices[start..<start + count]))
      start += count
    }
    return result
  }
}
