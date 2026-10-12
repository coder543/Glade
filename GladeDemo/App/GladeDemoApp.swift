import SwiftUI
import MLX

@main struct GladeDemoApp: App {
    @State private var store = PlaygroundStore()
    init() {
        // Keep unused MLX buffers modest while this app shares memory with its
        // audio models. This application policy does not cap active tensors.
        Memory.cacheLimit = 128*1024*1024
    }
    var body: some Scene {
        WindowGroup {
            TabView(selection:$store.tab) {
                Tab("ASR",systemImage:"waveform",value:PlaygroundStore.Tab.asr) { ASRView(store:store) }
                Tab("TTS",systemImage:"speaker.wave.2",value:PlaygroundStore.Tab.tts) { TTSView(store:store) }
                Tab("Settings",systemImage:"slider.horizontal.3",value:PlaygroundStore.Tab.settings) { SettingsView(store:store) }
            }.tint(.glade).task { await store.refresh() }
                .modifier(BackgroundCaptureGuard(store:store))
                #if os(macOS)
                .frame(minWidth:680,minHeight:600)
                #endif
        }
        #if os(macOS)
        .defaultSize(width:960,height:800)
        #endif
    }
}
private struct BackgroundCaptureGuard: ViewModifier {
    @Environment(\.scenePhase) private var scenePhase
    let store: PlaygroundStore
    func body(content:Content) -> some View {
        content.onChange(of:scenePhase) { _,phase in
            #if os(iOS)
            if phase == .background && store.recorder.isRecording { store.stopRecording() }
            PlatformServices.keepAwake(phase == .active && store.busy)
            #endif
        }
    }
}
