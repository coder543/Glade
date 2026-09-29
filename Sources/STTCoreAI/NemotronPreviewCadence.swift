public enum NemotronPreviewPolicy: Sendable {
    case live
    /// Replay only the quality stream. Preview resumes at the next quality
    /// boundary after returning to live delivery, without replaying the backlog.
    case catchUp
}

/// Scheduling is independent of text changes: a silent quality update still
/// supersedes speculative state. Replaying audio never advances the preview.
struct NemotronPreviewCadence {
    enum Action { case qualityOnly, rebase, preview }
    private var qualityUpdates = 0
    private var awaitingLiveBoundary = false

    mutating func advance(qualityUpdates next: Int, policy: NemotronPreviewPolicy) -> Action {
        let advanced = next > qualityUpdates
        qualityUpdates = next
        if policy == .catchUp {
            awaitingLiveBoundary = true
            return .qualityOnly
        }
        if advanced {
            awaitingLiveBoundary = false
            return .rebase
        }
        return awaitingLiveBoundary ? .qualityOnly : .preview
    }
}
