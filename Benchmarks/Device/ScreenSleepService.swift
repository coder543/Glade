#if os(iOS)
import UIKit
#endif

/// The benchmark stays in the foreground through first-use compilation.
/// UIKit is confined to this idle-timer service; the interface uses SwiftUI.
@MainActor final class ScreenSleepService {
    func setScreenSleepDisabled(_ disabled: Bool) {
        #if os(iOS)
        UIApplication.shared.isIdleTimerDisabled = disabled
        print("Idle timer disabled:", UIApplication.shared.isIdleTimerDisabled)
        #else
        // watchOS has no general-purpose idle timer override. Keep lifecycle
        // evidence so suspended runs cannot become clean timing measurements.
        if disabled { print("Watch benchmark requires the app to remain active") }
        #endif
    }
}
