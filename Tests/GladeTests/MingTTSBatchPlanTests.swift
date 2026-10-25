import Testing

@testable import Glade

@Test func mingCompletedLanesKeepTheirOriginalSourceIdentity() {
  #expect(MingTTSBatchPlan.groups([0, 2, 3], sizes: [1, 2, 4]) == [[0, 2], [3]])
  #expect(MingTTSBatchPlan.groups([3], sizes: [1, 2, 4]) == [[3]])
  #expect(MingTTSBatchPlan.groups([], sizes: [1, 2, 4]).isEmpty)
}

@Test func mingBatchesNeverAddEmptyLanesOrDropWork() {
  for sizes in [[1], [1, 2], [1, 4], [1, 2, 4, 8]] {
    for count in 0...65 {
      let source = (0..<count).map { $0 * 3 + 1 }
      let groups = MingTTSBatchPlan.groups(source, sizes: sizes)
      #expect(groups.flatMap { $0 } == source)
      #expect(groups.allSatisfy { !$0.isEmpty && sizes.contains($0.count) })
    }
  }
}

#if canImport(CoreAI)
  import CoreAI

  @Test func mingCompactionPreservesUnequalCachePrefixesAndPositions() {
    func tensor() -> NDArray {
      var value = NDArray(shape: [1, 4, 4, 8], scalarType: .float16)
      value.mutableView(as: Float16.self).withUnsafeMutablePointer { p, _, s in
        for c in 0..<4 {
          for lane in 0..<4 {
            for t in 0..<8 {
              p[c * s[1] + lane * s[2] + t * s[3]] = Float16(c * 100 + lane * 10 + t)
            }
          }
        }
      }
      return value
    }
    let source = MingTTSSynthesizer.Cache(
      keys: tensor(), values: tensor(),
      position: [12, 24, 37, 48], retained: [3, 4, 7, 8])
    // Survivors 0,2,3 split to two lanes and one; then the first surviving
    // lane finishes too. Its peers must retain their own absolute positions.
    let pair = MingTTSSynthesizer.repack([(source, 0), (source, 2)])
    let third = MingTTSSynthesizer.repack([(source, 3)])
    let last = MingTTSSynthesizer.repack([(pair, 1)])
    #expect(pair.position == [12, 37])
    #expect(pair.retained == [3, 7])
    #expect(third.position == [48])
    #expect(last.position == [37] && last.retained == [7])
    for (cache, originals) in [(pair, [0, 2]), (third, [3]), (last, [2])] {
      for tensor in [cache.keys, cache.values] {
        tensor.view(as: Float16.self).withUnsafePointer { p, shape, strides in
          #expect(shape.count == 4)
          #expect(shape[0] == 1 && shape[1] == 4 && shape[2] == originals.count && shape[3] == 8)
          for c in 0..<4 {
            for (lane, original) in originals.enumerated() {
              for t in 0..<8 {
                let expected: Float16 =
                  t < cache.retained[lane] ? Float16(c * 100 + original * 10 + t) : 0
                #expect(p[c * strides[1] + lane * strides[2] + t * strides[3]] == expected)
              }
            }
          }
        }
      }
    }
  }
#endif
