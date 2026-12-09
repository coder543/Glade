#if canImport(CoreAI)
  import CoreAI
  import Foundation

  extension NDArray {
    /// Shared Float16 writer (was copy-pasted into nine synthesizer/transcriber types).
    package static func float16Array(_ values: [Float16], shape: [Int]) -> NDArray {
      var array = NDArray(shape: shape, scalarType: .float16)
      var view = array.mutableView(as: Float16.self)
      values.withUnsafeBufferPointer { view.copyElements(fromContentsOf: $0) }
      return array
    }

    /// Shared Float16 reader in logical row-major order for any rank.
    /// Throws instead of trapping when shape/stride ranks disagree,
    /// which the previous rank-4-only loops did with subscript traps.
    package func float16Values() throws -> [Float] {
      let shape = self.shape
      let strides = self.strides
      guard shape.count == strides.count else {
        throw STTError.missingOutput("tensor rank")
      }
      return try view(as: Float16.self).withUnsafePointer { pointer, _, _ in
        var output: [Float] = []
        output.reserveCapacity(shape.reduce(1, *))
        var coordinates = [Int](repeating: 0, count: shape.count)
        for _ in 0..<shape.reduce(1, *) {
          var offset = 0
          for dimension in shape.indices {
            offset += coordinates[dimension] * strides[dimension]
          }
          output.append(Float(pointer[offset]))
          for dimension in stride(from: shape.count - 1, through: 0, by: -1) {
            coordinates[dimension] += 1
            if coordinates[dimension] < shape[dimension] { break }
            coordinates[dimension] = 0
          }
        }
        return output
      }
    }
  }
#endif
