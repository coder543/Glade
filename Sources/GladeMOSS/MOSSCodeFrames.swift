import Foundation

enum MOSSCodeFrames {
    /// Delayed codebook j completes frame f on row start + 1 + f + j.
    /// Nothing is exposed until every codebook for that frame is available.
    static func completed(rows: [[Int32]], audioStartToken: Int32, from firstFrame: Int = 0) throws
        -> (nextFrame: Int, codes: [Int32]) {
        guard let start = rows.firstIndex(where: { $0.first == audioStartToken }) else { return (0, []) }
        let end = max(0, rows.count-start-32)
        guard firstFrame >= 0, firstFrame <= end else { throw MOSSError.numericalFailure }
        var codes: [Int32] = []
        for frame in firstFrame..<end {
            var values: [Int32] = []
            for book in 0..<32 {
                let row = rows[start+1+frame+book]
                guard row.count == 33 else { throw MOSSError.numericalFailure }
                values.append(row[book+1])
            }
            if values.allSatisfy({ $0 == 1024 }) { continue }
            guard values.allSatisfy({ (0..<1024).contains($0) }) else { throw MOSSError.numericalFailure }
            codes.append(contentsOf: values)
        }
        return (end, codes)
    }
}
