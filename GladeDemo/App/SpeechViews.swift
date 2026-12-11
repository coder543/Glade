import Glade
import GladeTools
import SwiftUI
import UniformTypeIdentifiers

struct ASRView: View {
  @Bindable var store: PlaygroundStore
  @State private var recordingInput = false
  @State private var importing = false
  @State private var jsonURL: URL?
  @FocusState private var focusedField: DemoTextField?
  var body: some View {
    DemoPage(title: "Speech to text", symbol: "waveform") {
      DemoCard {
        if store.availableASR.isEmpty {
          ContentUnavailableView(
            "No downloaded transcription models", systemImage: "arrow.down.circle",
            description: Text("Download a model in Settings to record or transcribe audio."))
          Button("Manage models") { store.tab = .settings }.buttonStyle(.bordered)
        } else {
          ModelPicker(
            title: "Model", selection: $store.asrModelID, choices: store.availableASR,
            installed: store.installed
          ).disabled(store.busy)
            .onChange(of: store.asrModelID) { _, _ in
              jsonURL = nil
              store.changeASRModel()
            }
          ModelTransfer(store: store, model: store.asrModel)
          Picker("Input", selection: $recordingInput) {
            Text("Audio file").tag(false)
            Text("Microphone").tag(true)
          }.pickerStyle(.segmented).disabled(store.busy)
          if recordingInput {
            recorder
          } else {
            HStack {
              Image(systemName: "waveform.badge.plus").font(.title2).foregroundStyle(.secondary)
              VStack(alignment: .leading, spacing: 4) {
                Text(store.asrFile?.lastPathComponent ?? "Choose an audio file").lineLimit(1)
                Text("WAV, M4A, MP3 and other supported audio formats").font(.caption)
                  .foregroundStyle(.secondary)
              }
              Spacer()
              Button("Open…") { importing = true }.buttonStyle(.bordered).disabled(store.busy)
            }.padding(.vertical, 8)
            if store.asrFile != nil { AudioControls(player: store.asrPlayer) }
          }
          DisclosureGroup("Options") {
            VStack(alignment: .leading, spacing: 12) {
              HStack {
                Text("Language")
                Spacer()
                TextField("en or auto", text: $store.asrLanguage).frame(maxWidth: 130)
                  .textFieldStyle(.roundedBorder)
                  .focused($focusedField, equals: .asrLanguage)
                  .submitLabel(.done).onSubmit { focusedField = nil }
              }
              if store.asrModel.supportsCohereTranscriptionModes {
                Picker("Transcription style", selection: $store.asrTranscriptionStyle) {
                  Text("Verbatim").tag(SpeechTranscriptionStyle.verbatim)
                  Text("Clean").tag(SpeechTranscriptionStyle.clean)
                }
              }
              if [.hybrid, .hybridCoreML].contains(store.asrModel.family) {
                Picker("Decoder", selection: $store.decoding) {
                  Text("TDT").tag(ParakeetDecodingMode.tdt)
                  Text("CTC").tag(ParakeetDecodingMode.ctc)
                }.pickerStyle(.segmented)
              }
              if store.asrModel.task == .liveASR {
                Toggle("Low-latency preview", isOn: $store.lowLatency)
                Text("The installed bundle decides which preview entrypoints are available.").font(
                  .caption
                ).foregroundStyle(.secondary)
              }
              if store.usesNativeChunking {
                Text("This bundle uses its own speech-aware chunking policy.").font(.caption)
                  .foregroundStyle(.secondary)
              } else if store.canUseSileroPlanning && store.installed.contains("silero") {
                Toggle("Silero VAD boundary planning", isOn: $store.useVAD)
                Text("Choose speech-aware chunk cuts while preserving all audio.").font(.caption)
                  .foregroundStyle(.secondary)
              }
              if store.installed.contains("diarizer-quality") {
                Toggle("Speaker diarization", isOn: $store.useDiarization)
              }
              Text(
                "Every downloaded word aligner runs after transcription. Switch between its results below."
              ).font(.caption).foregroundStyle(.secondary)
            }.padding(.top, 12)
          }.disabled(store.busy)
          if store.asrFile != nil && !store.recorder.isRecording {
            Button {
              focusedField = nil
              jsonURL = nil
              store.transcribe()
            } label: {
              Label(
                recordingInput || store.asrResult != nil ? "Transcribe Again" : "Transcribe",
                systemImage: "arrow.clockwise"
              )
              .frame(maxWidth: .infinity)
            }.buttonStyle(.borderedProminent).tint(.glade).disabled(
              store.busy || !store.installed.contains(store.asrModelID))
          }
        }
      }
      WorkStatus(store: store)
      if !store.transcript.isEmpty || store.asrResult != nil {
        DemoCard {
          HStack {
            Text("Transcript").font(.headline)
            Spacer()
            Button {
              PlatformServices.copy(store.transcript)
            } label: {
              Label("Copy", systemImage: "doc.on.doc")
            }
            ShareLink(item: store.transcript) { Label("Share", systemImage: "square.and.arrow.up") }
          }.buttonStyle(.bordered)
          Text(store.transcript.isEmpty ? "No speech detected" : store.transcript).font(.body)
            .lineSpacing(5).textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading)
          if let result = store.asrResult {
            Divider()
            HStack(spacing: 28) {
              Metric(title: "RTFx", value: String(format: "%.1f×", result.rtfx))
              Metric(title: "Inference", value: String(format: "%.2f s", result.inferenceSeconds))
              Metric(
                title: "Preparation", value: String(format: "%.2f s", result.preparationSeconds))
            }
            if !store.timingResults.isEmpty {
              VStack(alignment: .leading, spacing: 10) {
                Text("Word timings").font(.headline)
                Picker("Timing source", selection: $store.selectedTimingID) {
                  ForEach(store.timingResults) { result in
                    Text(result.id == "native" ? "Native" : result.id == "mfa" ? "MFA" : "Qwen3")
                      .tag(result.id)
                  }
                }.pickerStyle(.segmented).onChange(of: store.selectedTimingID) { _, _ in
                  jsonURL = nil
                }
                if let selected = store.selectedTimingResult {
                  if let seconds = selected.seconds {
                    Text(
                      String(format: "%@ · %.2f s including preparation", selected.name, seconds)
                    ).font(.caption).foregroundStyle(.secondary)
                  }
                  TimingList(words: selected.words, seek: { store.asrPlayer.seek($0) })
                }
              }
            }
            if let jsonURL {
              ShareLink(item: jsonURL) {
                Label("Share JSON with timings", systemImage: "curlybraces")
              }.buttonStyle(.bordered)
            } else {
              Button("Create JSON export") {
                do { jsonURL = try store.exportJSON() } catch {
                  store.error = PlaygroundStore.detail(error)
                }
              }.buttonStyle(.bordered)
            }
          }
        }
      }
      if !store.timingErrors.isEmpty {
        DemoCard {
          DisclosureGroup("Alignment diagnostics") {
            ForEach(store.timingErrors.keys.sorted(), id: \.self) { name in
              Text(name + ": " + (store.timingErrors[name] ?? "")).font(.caption).textSelection(
                .enabled)
            }
          }
        }
      }
      if !store.speakerRegions.isEmpty { regions("Speaker turns", regions: store.speakerRegions) }
      if !store.speechRegions.isEmpty { regions("Speech activity", regions: store.speechRegions) }
    }
    .dismissibleKeyboard(focus: $focusedField)
    .fileImporter(isPresented: $importing, allowedContentTypes: [.audio]) { result in
      switch result {
      case .success(let url):
        store.importedAudio(url)
        jsonURL = nil
      case .failure(let error): store.error = PlaygroundStore.detail(error)
      }
    }
  }
  private var recorder: some View {
    TimelineView(.periodic(from: .now, by: 0.1)) { _ in
      VStack(spacing: 16) {
        HStack(spacing: 14) {
          Image(systemName: store.recorder.isRecording ? "mic.fill" : "mic").font(.system(size: 36))
            .foregroundStyle(store.recorder.isRecording ? .red : Color.glade)
          VStack(alignment: .leading, spacing: 5) {
            Text(
              store.recorder.isRecording
                ? String(
                  format: "%d:%02d", Int(store.recorder.seconds) / 60,
                  Int(store.recorder.seconds) % 60) : store.recorderHeading
            ).font(.title2.monospacedDigit())
            Text(store.recorder.isRecording ? store.status : store.recorderDetail).font(.caption)
              .foregroundStyle(.secondary)
          }
          Spacer()
        }.padding(.vertical, 8)
        if store.recorder.isRecording { ProgressView(value: store.recorder.level).tint(.glade) }
        Button {
          focusedField = nil
          if store.recorder.isRecording {
            store.stopRecording()
          } else {
            jsonURL = nil
            store.startRecording()
          }
        } label: {
          Label(
            store.recorder.isRecording
              ? "Stop recording"
              : store.installed.contains(store.asrModelID) ? "Record" : "Download model",
            systemImage: store.recorder.isRecording ? "stop.fill" : "mic.fill"
          ).frame(maxWidth: .infinity)
        }.buttonStyle(.borderedProminent).tint(store.recorder.isRecording ? .red : .glade).disabled(
          store.busy && !store.recorder.isRecording)
        if store.recorder.isRecording {
          Button("Cancel processing") { store.cancel() }.font(.caption)
        }
        if !store.recorder.isRecording, store.asrFile != nil {
          AudioControls(player: store.asrPlayer)
        }
      }
    }
  }
  private func regions(_ title: String, regions: [AudioRegion]) -> some View {
    DemoCard {
      DisclosureGroup("\(title) · \(regions.count) regions") {
        ScrollView {
          LazyVStack(spacing: 9) {
            ForEach(regions) { region in
              HStack {
                if let speaker = region.speaker {
                  Circle().fill(speakerColor(speaker)).frame(width: 8, height: 8)
                  Text("Speaker \(speaker+1)")
                } else {
                  Text(title == "Speech activity" ? "Speech" : "Unknown")
                }
                Spacer()
                Text(String(format: "%.2f–%.2f s", region.startSeconds, region.endSeconds))
                  .monospacedDigit().foregroundStyle(.secondary)
              }.font(.callout).contentShape(Rectangle()).onTapGesture {
                store.asrPlayer.seek(region.startSeconds)
              }
            }
          }
        }.frame(maxHeight: 260).padding(.top, 12)
      }
    }
  }
  private func speakerColor(_ speaker: Int) -> Color {
    [.teal, .orange, .purple, .blue, .pink, .green, .indigo, .brown][speaker % 8]
  }
}

private struct SpokenTextView: View {
  let text: PlaybackText
  let player: AudioPlayer
  @ScaledMetric(relativeTo: .body) private var wordSpacing: CGFloat = 4
  var body: some View {
    let active = text.activeToken(at: player.position)
    ScrollViewReader { reader in
      ScrollView(.vertical) {
        SpokenWordLayout(spacing: wordSpacing) {
          ForEach(text.tokens) { token in
            SpokenWord(text: token.text, active: token.id == active).equatable()
              .layoutValue(key: SpokenLineBreaks.self, value: token.lineBreaks)
              .id(token.id)
          }
        }.frame(maxWidth: .infinity, alignment: .leading).padding(4)
      }.defaultScrollAnchor(.top)
        .onAppear { if let active { reader.scrollTo(active, anchor: .center) } }
        .onChange(of: active) { _, word in
          if let word { reader.scrollTo(word, anchor: .center) }
        }
    }.accessibilityLabel("Text following speech")
  }
}

private struct SpokenWord: View, Equatable {
  let text: String
  let active: Bool
  var body: some View {
    Text(text).font(.body)
      .background(
        active ? Color.accentColor.opacity(0.22) : .clear,
        in: RoundedRectangle(cornerRadius: 3))
  }
}

private struct SpokenLineBreaks: LayoutValueKey { static let defaultValue = 0 }

/// Measure words with the system font so wrapping follows the available width
/// and Dynamic Type. Scroll anchors belong to words, never the whole document.
private struct SpokenWordLayout: Layout {
  let spacing: CGFloat
  func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
    let width = max(1, proposal.width ?? 300)
    let entries = arranged(width: width, subviews: subviews)
    return CGSize(width: width, height: entries.map { $0.0.y + $0.1.height }.max() ?? 0)
  }
  func placeSubviews(
    in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()
  ) {
    for (view, entry) in zip(subviews, arranged(width: max(1, bounds.width), subviews: subviews)) {
      view.place(
        at: CGPoint(x: bounds.minX + entry.0.x, y: bounds.minY + entry.0.y),
        anchor: .topLeading, proposal: ProposedViewSize(entry.1))
    }
  }
  private func arranged(width: CGFloat, subviews: Subviews) -> [(CGPoint, CGSize)] {
    var result: [(CGPoint, CGSize)] = []
    var x: CGFloat = 0
    var y: CGFloat = 0
    var height: CGFloat = 0
    for view in subviews {
      let natural = view.sizeThatFits(.unspecified)
      let size = view.sizeThatFits(ProposedViewSize(width: min(width, natural.width), height: nil))
      let breaks = view[SpokenLineBreaks.self]
      if x > 0 && (breaks > 0 || x + size.width > width) {
        y += height + 3
        x = 0
        height = 0
      }
      if breaks > 1 { y += CGFloat(breaks - 1) * 8 }
      result.append((CGPoint(x: x, y: y), size))
      x += size.width + spacing
      height = max(height, size.height)
    }
    return result
  }
}

struct TTSView: View {
  @Bindable var store: PlaygroundStore
  @State private var importing = false
  @State private var editingPlaybackText = false
  @FocusState private var focusedField: DemoTextField?
  var body: some View {
    DemoPage(title: "Text to speech", symbol: "speaker.wave.2") {
      DemoCard {
        if store.availableTTS.isEmpty {
          ContentUnavailableView(
            "No downloaded synthesis models", systemImage: "arrow.down.circle",
            description: Text("Download a model in Settings to generate speech."))
          Button("Manage models") { store.tab = .settings }.buttonStyle(.bordered)
        } else {
          ModelPicker(
            title: "Model", selection: $store.ttsModelID, choices: store.availableTTS,
            installed: store.installed
          ).disabled(store.busy)
            .onChange(of: store.ttsModelID) { _, _ in store.changeTTSModel() }
          ModelTransfer(store: store, model: store.ttsModel)
          if !store.synthesisLanguages.isEmpty && store.showsLanguagePicker {
            Picker(
              "Language",
              selection: Binding(
                get: { store.synthesisLanguage }, set: { store.selectSynthesisLanguage($0) })
            ) {
              ForEach(store.synthesisLanguages) { Text($0.name).tag($0.id) }
            }.pickerStyle(.menu).disabled(store.busy)
          }
          if store.showsVoicePicker
            && (!store.languageVoices.isEmpty || store.allowsUnconditionedVoice)
          {
            HStack {
              Picker("Voice", selection: $store.ttsVoice) {
                if store.allowsUnconditionedVoice {
                  Text("Unconditioned").tag("")
                }
                ForEach(store.languageVoices, id: \.self) { Text(store.voiceName($0)).tag($0) }
              }.pickerStyle(.menu).disabled(store.busy)
              if let sample = ExampleVoices.forModel(store.ttsModel.family).first(where: {
                $0.id == store.ttsVoice
              }),
                let url = sample.audioURL
              {
                Button {
                  if store.voicePreviewPlayer.isPlaying {
                    store.voicePreviewPlayer.stop()
                  } else {
                    do { try store.playVoiceExample(url) } catch {
                      store.error = PlaygroundStore.detail(error)
                    }
                  }
                } label: {
                  Image(
                    systemName: store.voicePreviewPlayer.isPlaying ? "stop.circle" : "play.circle")
                }.accessibilityLabel(
                  store.voicePreviewPlayer.isPlaying ? "Stop voice example" : "Play voice example"
                )
                .disabled(store.busy)
              }
            }
          }
          Group {
            if store.alignTTS && store.hasPlaybackText && !editingPlaybackText {
              HStack(alignment: .top, spacing: 6) {
                SpokenTextView(text: store.playbackText, player: store.ttsPlayer)
                Button {
                  if store.ttsPlayer.isPlaying { store.ttsPlayer.toggle() }
                  editingPlaybackText = true
                  focusedField = .synthesisText
                } label: {
                  Image(systemName: "pencil")
                }
                .buttonStyle(.bordered).disabled(store.busy)
                .accessibilityLabel("Edit input text")
              }
            } else {
              TextEditor(text: $store.ttsText).font(.body).disabled(store.busy)
                .focused($focusedField, equals: .synthesisText)
                .accessibilityLabel("Text to synthesize")
            }
          }.frame(height: 180).padding(8).background(
            Color.primary.opacity(0.03), in: RoundedRectangle(cornerRadius: 12)
          )
          .onChange(of: store.ttsPlayer.isPlaying) { _, playing in
            if playing {
              store.voicePreviewPlayer.stop()
              editingPlaybackText = false
              focusedField = nil
            }
          }
          HStack {
            Spacer()
            Button("Open text file…") { importing = true }.buttonStyle(.bordered).disabled(
              store.busy)
          }
          Picker("Delivery", selection: $store.streaming) {
            Text("Stream and play").tag(true)
            Text("Complete audio").tag(false)
          }.pickerStyle(.segmented).disabled(store.busy)
          DisclosureGroup("Synthesis options") {
            VStack(alignment: .leading, spacing: 12) {
              Picker("Memory", selection: $store.memory) {
                Text("Phased · lower memory").tag(SynthesisMemory.phased)
                Text("Resident · allow overlap").tag(SynthesisMemory.overlapped)
              }.pickerStyle(.menu)
              if [.kokoro, .paradee].contains(store.ttsModel.family) {
                HStack {
                  Text("Speed")
                  Slider(value: $store.ttsSpeed, in: 0.5...2, step: 0.05)
                  Text(String(format: "%.2f×", store.ttsSpeed)).monospacedDigit()
                }
              }
              if [.moss, .mossLocal].contains(store.ttsModel.family) {
                TextField("Language (code or English name)", text: $store.ttsLanguage)
                  .textFieldStyle(.roundedBorder)
                  .focused($focusedField, equals: .synthesisLanguage)
                  .submitLabel(.done).onSubmit { focusedField = nil }
              }
              if store.showsMingControls { mingOptions }
              Toggle("Follow spoken words · English", isOn: $store.alignTTS)
                .disabled(!store.supportsTTSWordTimings)
              if !store.supportsTTSWordTimings {
                Text("Word following currently supports English.").font(.caption).foregroundStyle(
                  .secondary)
              }
              Text(
                "Phased execution releases weights between supported stages. Streaming generates ahead of playback and pauses when its buffer is full."
              ).font(.caption).foregroundStyle(.secondary)
            }.padding(.top, 12)
          }.disabled(store.busy)
          Button {
            focusedField = nil
            store.synthesize()
          } label: {
            Label(
              store.installed.contains(store.ttsModelID) ? "Generate speech" : "Download model",
              systemImage: store.installed.contains(store.ttsModelID)
                ? "sparkles" : "arrow.down.circle"
            ).frame(maxWidth: .infinity)
          }.buttonStyle(.borderedProminent).tint(.glade).disabled(
            store.busy || store.ttsText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
              || !store.synthesisOptionsComplete
              || store.transfers[store.ttsModelID] != nil)
        }
      }
      WorkStatus(store: store)
      if store.ttsPlayer.duration > 0 {
        DemoCard {
          Text("Audio").font(.headline)
          AudioControls(player: store.ttsPlayer)
          if let status = store.bufferStatus, store.busy {
            Text(
              store.ttsPlayer.bufferingForPlayback
                ? String(
                  format: "Buffering for playback · %.1f / %.1f s", status.secondsAhead,
                  store.ttsPlayer.startupTargetSeconds)
                : String(format: "%.1f s buffered ahead", status.secondsAhead)
            ).font(.caption.monospacedDigit()).foregroundStyle(.secondary)
          }
          if let metrics = store.ttsMetrics {
            HStack(spacing: 28) {
              Metric(
                title: "RTFx",
                value: String(
                  format: "%.1f×", metrics.audioSeconds / max(0.001, metrics.generationSeconds)))
              Metric(
                title: "Generation", value: String(format: "%.2f s", metrics.generationSeconds))
              Metric(
                title: "First audio",
                value: String(
                  format: "%.2f s", (metrics.firstAudioSeconds ?? 0) + metrics.preparationSeconds))
            }
            Text(
              String(
                format:
                  "Preparation: %.2f s · RTFx excludes initial preparation and playback waits.",
                metrics.preparationSeconds)
            ).font(.caption).foregroundStyle(.secondary)
          }
          if let file = store.ttsFile {
            HStack {
              Button {
                PlatformServices.copyAudio(file)
              } label: {
                Label("Copy audio", systemImage: "doc.on.doc")
              }
              ShareLink(
                item: AudioShare(url: file),
                preview: SharePreview("Generated speech", image: Image(systemName: "waveform"))
              ) { Label("Share audio", systemImage: "square.and.arrow.up") }
            }.labelStyle(.iconOnly).buttonStyle(.bordered)
          }
          if !store.ttsWords.isEmpty {
            let wordCount = store.ttsWords.reduce(0) { $0 + $1.words.count }
            if !timingIssues.isEmpty {
              Text(
                wordCount == 0 ? "Word timings unavailable" : "Some word timings are unavailable"
              ).font(.headline)
              ForEach(timingIssues, id: \.self) { reason in
                Text(reason).font(.caption).foregroundStyle(.secondary).textSelection(.enabled)
              }
            }
            if wordCount > 0 {
              DisclosureGroup("Word timings · \(wordCount) words") {
                ScrollView {
                  LazyVStack(alignment: .leading, spacing: 8) {
                    ForEach(Array(store.ttsWords.enumerated()), id: \.offset) { _, update in
                      ForEach(Array(update.words.enumerated()), id: \.offset) { _, word in
                        Button {
                          store.ttsPlayer.seek((update.audioOffsetSeconds ?? 0) + word.startSeconds)
                        } label: {
                          Text(word.text).foregroundStyle(.primary)
                        }.buttonStyle(.plain)
                      }
                    }
                  }
                }.frame(maxHeight: 200)
              }
            }
          }
        }
      }
    }
    .dismissibleKeyboard(focus: $focusedField)
    .fileImporter(isPresented: $importing, allowedContentTypes: [.plainText]) { result in
      switch result {
      case .success(let url): store.importedText(url)
      case .failure(let error): store.error = PlaygroundStore.detail(error)
      }
    }
  }
  private var timingIssues: [String] {
    var seen = Set<String>()
    return store.ttsWords.compactMap { update in
      guard let reason = update.unavailableReason?.trimmingCharacters(in: .whitespacesAndNewlines),
        !reason.isEmpty, seen.insert(reason).inserted
      else { return nil }
      return reason
    }
  }
  private var mingOptions: some View {
    VStack(alignment: .leading, spacing: 12) {
      Picker("Speech style", selection: $store.mingMode) {
        ForEach(MingDemoMode.allCases, id: \.self) { Text($0.rawValue).tag($0) }
      }.pickerStyle(.menu).onChange(of: store.mingMode) { _, _ in store.changeMingMode() }
      switch store.mingMode {
      case .standard: EmptyView()
      case .emotion:
        Picker("Emotion", selection: $store.mingEmotion) {
          ForEach(MingTTSTask.Emotion.allCases, id: \.self) {
            Text(String(describing: $0).capitalized).tag($0)
          }
        }.pickerStyle(.menu)
      case .delivery:
        MingDeliveryPicker(
          "Pace", selection: $store.mingSpeed, values: MingTTSTask.Speed.allCases)
        MingDeliveryPicker(
          "Pitch", selection: $store.mingPitch, values: MingTTSTask.Level.allCases)
        MingDeliveryPicker(
          "Volume", selection: $store.mingVolume, values: MingTTSTask.Level.allCases)
      case .dialect:
        Picker("Dialect", selection: $store.mingDialect) {
          Text("Sichuanese").tag(MingTTSTask.Dialect.sichuanese)
          Text("Cantonese").tag(MingTTSTask.Dialect.cantonese)
        }.pickerStyle(.menu)
      case .voiceDesign, .instruction:
        TextField(
          store.mingMode == .voiceDesign ? "Describe the voice" : "Describe how to speak",
          text: $store.mingInstruction, axis: .vertical
        ).textFieldStyle(.roundedBorder).lineLimit(2...5)
          .focused($focusedField, equals: .speakingInstruction)
      }
    }
  }
}

private struct MingDeliveryPicker<Value: Hashable>: View {
  let title: String
  @Binding var selection: Value
  let values: [Value]

  init(_ title: String, selection: Binding<Value>, values: [Value]) {
    self.title = title
    self._selection = selection
    self.values = values
  }

  var body: some View {
    LabeledContent(title) {
      Picker(title, selection: $selection) {
        ForEach(values, id: \.self) { value in
          Text(String(describing: value).capitalized).tag(value)
        }
      }.pickerStyle(.menu).labelsHidden().accessibilityLabel(title)
    }
  }
}
