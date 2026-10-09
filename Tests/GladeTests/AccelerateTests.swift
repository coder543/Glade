import STTAccelerate
import Testing

struct AccelerateTests {
    @Test func matrixMultiplyPreservesTransposeStridesAndAccumulation() {
        for transposeA in [false, true] {
            for transposeB in [false, true] {
                let a: [Float] = transposeA ? [1, 4, 99, 2, 5, 99, 3, 6, 99] : [1, 2, 3, 99, 4, 5, 6, 99]
                let b: [Float] = transposeB ? [7, 8, 9, 99, 10, 11, 12, 99] : [7, 10, 99, 8, 11, 99, 9, 12, 99]
                var result: [Float] = [1, 2, 99, 3, 4, 99]
                stt_sgemm(transposeA, transposeB, 2, 2, 3, 2,
                          a, transposeA ? 3 : 4, b, transposeB ? 4 : 3, 3, &result, 3)
                #expect(result == [103, 142, 99, 253, 346, 99])
            }
        }
    }

    @Test func matrixVectorPreservesTransposeStridesAndAccumulation() {
        let a: [Float] = [1, 2, 3, 99, 4, 5, 6, 99]
        var forward: [Float] = [5, 99, 6]
        stt_sgemv(false, 2, 3, 2, a, 4, [2, 99, 3, 99, 4], 2, 3, &forward, 2)
        #expect(forward == [55, 99, 112])
        var transposed: [Float] = [5, 99, 6, 99, 7]
        stt_sgemv(true, 2, 3, 2, a, 4, [2, 99, 3], 2, 3, &transposed, 2)
        #expect(transposed == [43, 99, 56, 99, 69])
    }
}
