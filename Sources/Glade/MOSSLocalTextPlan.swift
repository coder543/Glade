import Foundation

/// Count silence requested by native pause markup without modifying the text
/// sent to the model. Inline controls remain indivisible when planning units.
public enum MOSSLocalTextPlan {
    private static let pause = try! NSRegularExpression(pattern:#"\[pause\s+([0-9]+(?:\.[0-9]+)?)s\]"#)
    private static let controls = try! NSRegularExpression(pattern:#"\[[^\[\]\r\n]*\]|/[^/\r\n]+/"#)
    package static func validateAlignment(_ request: TTSRequest, budget: MOSSGenerationBudget) throws {
        guard case .text(let text) = request.input,
              controls.firstMatch(in:text,range:NSRange(location:0,length:text.utf16.count)) != nil else { return }
        guard let spoken = request.spokenText, !spoken.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty,
              try units(text,budget:budget).count == 1 else {
            throw TTSError.unsupportedInput("Word alignment of Local inline controls requires spokenText and one synthesis unit per request")
        }
    }
    private static func estimate(_ text:String, budget:MOSSGenerationBudget) throws -> (speech:MOSSSpeechEstimate, pauses:Int) {
        let source = text as NSString, range = NSRange(location:0,length:source.length)
        var frames = 0
        for match in pause.matches(in:text,range:range) {
            guard let seconds = Double(source.substring(with:match.range(at:1))), seconds.isFinite,
                  seconds*12.5 < Double(budget.maximumGeneratedPositions-1) else {
                throw TTSError.invalidRequest("A requested pause exceeds the configured generation budget")
            }
            let count = Int(ceil(seconds*12.5))
            let sum = frames.addingReportingOverflow(count)
            guard !sum.overflow else { throw TTSError.invalidRequest("Pause budget overflow") }
            frames = sum.partialValue
        }
        let speech = pause.stringByReplacingMatches(in:text,range:range,withTemplate:" ")
        return (MOSSSpeechEstimate(text:speech),frames)
    }
    public static func generationLimit(_ text:String,budget:MOSSGenerationBudget) throws -> Int {
        let e = try estimate(text,budget:budget)
        guard e.pauses < budget.maximumGeneratedPositions else { throw TTSError.invalidRequest("Split the requested pauses into smaller units") }
        return min(budget.maximumGeneratedPositions,max(128,25*e.speech.spokenWords+e.pauses+1))
    }
    public static func partition(_ text:String,count:Int) throws -> [String] {
        guard count > 0 else { throw TTSError.invalidRequest("Partition count must be positive") }
        let protected = controls.matches(in:text,range:NSRange(location:0,length:text.utf16.count)).map(\.range)
        return try MOSSSynthesisPlan.partition(text,count:count,excluding:protected)
    }
    public static func units(_ text:String,budget:MOSSGenerationBudget = .standard) throws -> [String] {
        var pending = [text], output:[String] = []
        while let next = pending.first {
            pending.removeFirst()
            let e = try estimate(next,budget:budget)
            let expected = e.speech.expectedPositions+e.pauses
            let upper = e.speech.upperPositions+e.pauses
            if expected <= budget.proactiveSplitPositions, upper <= Int(Double(budget.maximumGeneratedPositions)*0.9),
               next.unicodeScalars.count <= Int(Double(budget.proactiveSplitPositions)/0.75) {
                output.append(next); continue
            }
            let count = max(2,Int(ceil(Double(expected)/Double(budget.targetPositions))))
            let parts = try partition(next,count:count)
            guard parts.count > 1 else { throw TTSError.invalidRequest("Text cannot be split outside its inline controls") }
            pending.insert(contentsOf:parts,at:0)
        }
        return output
    }
}
