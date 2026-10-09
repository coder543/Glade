/// Recovery may insert an unfinished source prefix ahead of already admitted
/// later work. Even with a full playback buffer, close that gap before sleeping
/// so every admitted sequence can become contiguous, playable audio.
enum MOSSOnlineAdmission {
    static func permits(canAdmit: Bool, earliest: [Int]?, outstanding: [[Int]]) -> Bool {
        if canAdmit { return true }
        guard let earliest, !outstanding.contains(earliest) else { return false }
        return outstanding.contains { earliest.lexicographicallyPrecedes($0) }
    }
}
