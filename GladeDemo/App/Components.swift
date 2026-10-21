import CoreTransferable
import Foundation
import Glade
import GladeTools
import SwiftUI
import UniformTypeIdentifiers

extension Color { static let glade = Color(red: 0.06, green: 0.40, blue: 0.29) }

enum DemoTextField: Hashable {
  case asrLanguage, synthesisText, synthesisLanguage, speakingInstruction
  case benchmarkText, benchmarkBatches
}

extension View {
  func dismissibleKeyboard(focus: FocusState<DemoTextField?>.Binding) -> some View {
    modifier(KeyboardDismissal(focus: focus))
  }
}

private struct KeyboardDismissal: ViewModifier {
  let focus: FocusState<DemoTextField?>.Binding

  func body(content: Content) -> some View {
    #if os(iOS)
      content
        .safeAreaInset(edge: .bottom, spacing: 0) {
          if focus.wrappedValue != nil {
            HStack {
              Spacer()
              Button {
                focus.wrappedValue = nil
              } label: {
                Label("Done", systemImage: "keyboard.chevron.compact.down").frame(minHeight: 44)
              }
              .accessibilityLabel("Dismiss keyboard")
            }
            .padding(.horizontal, 20)
            .background(.bar)
          }
        }
        .onDisappear { focus.wrappedValue = nil }
    #else
      content
    #endif
  }
}

struct AudioShare: Transferable {
  let url: URL
  static var transferRepresentation: some TransferRepresentation {
    FileRepresentation(exportedContentType: .wav) { SentTransferredFile($0.url) }
  }
}
struct DemoPage<Content: View>: View {
  let title, symbol: String
  @ViewBuilder let content: () -> Content
  var body: some View {
    ScrollView {
      VStack(alignment: .leading, spacing: 24) {
        HStack(spacing: 16) {
          Image(systemName: symbol).font(.system(size: 32, weight: .medium)).foregroundStyle(
            Color.glade
          )
          .frame(width: 64, height: 64).background(
            Color.glade.opacity(0.10), in: RoundedRectangle(cornerRadius: 20))
          Text(title).font(.largeTitle.bold())
        }
        content()
      }.padding(24).frame(maxWidth: 960, alignment: .leading).frame(maxWidth: .infinity)
    }
    .scrollDismissesKeyboard(.interactively)
    .background(Color.primary.opacity(0.025))
  }
}
struct DemoCard<Content: View>: View {
  @ViewBuilder let content: () -> Content
  var body: some View {
    VStack(alignment: .leading, spacing: 16, content: content).padding(20).frame(
      maxWidth: .infinity, alignment: .leading
    )
    .background(.background, in: RoundedRectangle(cornerRadius: 22))
    .overlay(RoundedRectangle(cornerRadius: 22).stroke(.primary.opacity(0.07), lineWidth: 1))
  }
}
struct WorkStatus: View {
  @Bindable var store: PlaygroundStore
  var body: some View {
    if store.busy && !store.recorder.isRecording {
      DemoCard {
        HStack {
          if let fraction = store.fraction {
            ProgressView(value: fraction).frame(maxWidth: 180)
          } else {
            ProgressView().controlSize(.small)
          }
          Text(store.status).font(.callout.weight(.medium))
          Spacer()
          Button("Cancel", role: .cancel) { store.cancel() }.buttonStyle(.bordered)
        }
        if store.status.lowercased().contains("prepar")
          || store.status.lowercased().contains("load")
        {
          Text("First use may take several minutes. Later loads usually reuse the device cache.")
            .font(.caption).foregroundStyle(.secondary)
        }
      }
    }
    if let error = store.error {
      DemoCard {
        Label("Couldn’t complete this operation", systemImage: "exclamationmark.circle")
          .foregroundStyle(.red)
        Text(error).font(.caption).textSelection(.enabled)
        Button("Dismiss") { store.error = nil }.buttonStyle(.bordered)
      }
    }
  }
}
struct ModelPicker: View {
  let title: String
  @Binding var selection: String
  let choices: [ToolModel]
  let installed: Set<String>
  var body: some View {
    Picker(title, selection: $selection) {
      ForEach(choices) { model in Text(model.name).tag(model.id) }
    }.pickerStyle(.menu)
  }
}
struct AudioControls: View {
  @Bindable var player: AudioPlayer
  var body: some View {
    VStack(spacing: 8) {
      HStack(spacing: 14) {
        Button {
          player.toggle()
        } label: {
          Image(systemName: player.isPlaying ? "pause.fill" : "play.fill").frame(
            width: 24, height: 24)
        }.buttonStyle(.borderedProminent).tint(.glade).accessibilityLabel(
          player.isPlaying ? "Pause audio" : "Play audio")
        Slider(
          value: Binding(get: { player.position }, set: { player.seek($0) }),
          in: 0...max(0.01, player.duration)
        )
        .disabled(player.streaming).accessibilityLabel("Playback position")
        Text(time(player.position) + " / " + time(player.duration)).font(.caption.monospacedDigit())
          .foregroundStyle(.secondary)
      }
      if player.streaming {
        Text("Streaming audio · seeking is available when generation finishes").font(.caption)
          .foregroundStyle(.secondary)
      }
      if let error = player.playbackError { Text(error).font(.caption).foregroundStyle(.red) }
    }
  }
  private func time(_ seconds: Double) -> String {
    String(format: "%d:%02d", Int(seconds) / 60, Int(seconds) % 60)
  }
}
struct Metric: View {
  let title, value: String
  var body: some View {
    VStack(alignment: .leading, spacing: 4) {
      Text(value).font(.title3.bold().monospacedDigit())
      Text(title).font(.caption).foregroundStyle(.secondary)
    }
  }
}
struct TimingList: View {
  let words: [STTWordTiming]
  let seek: (Double) -> Void
  var body: some View {
    DisclosureGroup("Word timings · \(words.count) words") {
      ScrollView {
        LazyVStack(alignment: .leading, spacing: 8) {
          ForEach(Array(words.enumerated()), id: \.offset) { _, word in
            Button {
              seek(word.startSeconds)
            } label: {
              HStack {
                Text(word.text).foregroundStyle(.primary)
                Spacer()
                Text(String(format: "%.2f–%.2f s", word.startSeconds, word.endSeconds))
                  .foregroundStyle(.secondary).monospacedDigit()
              }
            }.buttonStyle(.plain)
          }
        }
      }.frame(maxHeight: 260).padding(.top, 8)
    }
  }
}

struct ModelTransfer: View {
  @Bindable var store: PlaygroundStore
  let model: ToolModel
  var body: some View {
    if let progress = store.transfers[model.id] {
      VStack(alignment: .leading, spacing: 7) {
        ProgressView(value: progress.fraction).tint(.glade)
        HStack {
          Text(progress.fraction.formatted(.percent.precision(.fractionLength(0))))
          Text(
            ByteCountFormatter.string(
              fromByteCount: Int64(progress.bytesPerSecond), countStyle: .file) + "/s")
          Spacer()
          Button("Cancel download") { store.cancelDownload(model) }
        }.font(.caption).foregroundStyle(.secondary)
      }
    }
    if let error = store.modelErrors[model.id] {
      Text(error).font(.caption).foregroundStyle(.red).textSelection(.enabled)
    }
  }
}
