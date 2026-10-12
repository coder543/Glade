#if canImport(CoreAI)
  import CoreAI

  enum NemotronStateCopy {
    /// Preserve compiler-preferred strides and reuse the destination's existing
    /// bank. Restoring packed NDArrays would force staging copies on later calls.
    static func overwrite(_ elements: [Float16], in array: inout NDArray) {
      let view = array.mutableView(as: Float16.self)
      view.withUnsafeMutablePointer { destination, shape, strides in
        precondition(
          shape.count == 4 && elements.count == shape[0] * shape[1] * shape[2] * shape[3])
        elements.withUnsafeBufferPointer { source in
          var index = 0
          for b in 0..<shape[0] {
            for c in 0..<shape[1] {
              for h in 0..<shape[2] {
                let row = destination + b * strides[0] + c * strides[1] + h * strides[2]
                if strides[3] == 1 {
                  row.update(from: source.baseAddress! + index, count: shape[3])
                  index += shape[3]
                } else {
                  for w in 0..<shape[3] {
                    row[w * strides[3]] = source[index]
                    index += 1
                  }
                }
              }
            }
          }
        }
      }
    }

    static func overwrite(_ elements: [Float16], in array: inout NDArray?) {
      var owned = array!
      array = nil
      overwrite(elements, in: &owned)
      array = owned
    }

    /// Copy logical elements, respecting the compiler's physical strides.
    /// Checkpoints must not retain views of an actor's mutable output buffers.
    static func elements(_ array: NDArray) -> [Float16] {
      array.view(as: Float16.self).withUnsafePointer { p, shape, s in
        precondition(shape.count == 4)
        let count = shape[0] * shape[1] * shape[2] * shape[3]
        return Array(unsafeUninitializedCapacity: count) { result, initialized in
          var index = 0
          for b in 0..<shape[0] {
            for c in 0..<shape[1] {
              for h in 0..<shape[2] {
                let row = p + b * s[0] + c * s[1] + h * s[2]
                if s[3] == 1 {
                  (result.baseAddress! + index).initialize(from: row, count: shape[3])
                  index += shape[3]
                } else {
                  for w in 0..<shape[3] {
                    result[index] = row[w * s[3]]
                    index += 1
                  }
                }
              }
            }
          }
          initialized = count
        }
      }
    }
  }
#endif
