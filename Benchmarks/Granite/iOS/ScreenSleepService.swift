import UIKit

/// The benchmark stays in the foreground through first-use compilation.
/// UIKit is confined to this idle-timer service; the interface uses SwiftUI.
@MainActor final class ScreenSleepService {
    func setScreenSleepDisabled(_ disabled: Bool) {
        UIApplication.shared.isIdleTimerDisabled = disabled
        print("Idle timer disabled:", UIApplication.shared.isIdleTimerDisabled)
    }
}
