import Accelerate

/// Vector conversions for the host's attention accumulator. Preserve IEEE
/// half values and round-to-nearest; no clipping or additional quantization.
enum GraniteFloatPacking {
    static func promote(_ values: [Float16]) -> [Float] {
        guard !values.isEmpty else { return [] }
        return values.withUnsafeBufferPointer { source in
            [Float](unsafeUninitializedCapacity: values.count) { target, count in
                var input = vImage_Buffer(data: UnsafeMutableRawPointer(mutating: source.baseAddress!),
                    height: 1, width: vImagePixelCount(values.count), rowBytes: values.count * 2)
                var output = vImage_Buffer(data: target.baseAddress!, height: 1,
                    width: vImagePixelCount(values.count), rowBytes: values.count * 4)
                precondition(vImageConvert_Planar16FtoPlanarF(&input, &output, vImage_Flags(kvImageDoNotTile)) == kvImageNoError)
                count = values.count
            }
        }
    }

    static func demote(_ values: [Float]) -> [Float16] {
        guard !values.isEmpty else { return [] }
        return values.withUnsafeBufferPointer { source in
            [Float16](unsafeUninitializedCapacity: values.count) { target, count in
                var input = vImage_Buffer(data: UnsafeMutableRawPointer(mutating: source.baseAddress!),
                    height: 1, width: vImagePixelCount(values.count), rowBytes: values.count * 4)
                var output = vImage_Buffer(data: target.baseAddress!, height: 1,
                    width: vImagePixelCount(values.count), rowBytes: values.count * 2)
                precondition(vImageConvert_PlanarFtoPlanar16F(&input, &output, vImage_Flags(kvImageDoNotTile)) == kvImageNoError)
                count = values.count
            }
        }
    }
}
