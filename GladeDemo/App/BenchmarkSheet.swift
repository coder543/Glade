import Glade
import GladeTools
import SwiftUI
import UniformTypeIdentifiers

struct BenchmarkSheet: View {
  @Bindable var store: PlaygroundStore
  let kind: ModelTask
  @Environment(\.dismiss) private var dismiss
  @State private var selection = ""
  @State private var file: URL?
  @State private var importing = false
  @State private var text = Self.defaultText
  @State private var batchList = "1"
  @State private var complete = true
  @State private var streaming = false
  @State private var resident = true
  @State private var phased = false
  @State private var decoding: ParakeetDecodingMode = .tdt
  @FocusState private var focusedField: DemoTextField?
  private var models: [ToolModel] {
    GladeModelCatalog.models.filter {
      store.installed.contains($0.id) && (kind == .tts ? $0.task == .tts : $0.supportsRecorder)
    }
  }
  private var model: ToolModel? { models.first { $0.id == selection } }
  var body: some View {
    NavigationStack {
      ScrollView {
        VStack(alignment: .leading, spacing: 20) {
          if models.isEmpty {
            ContentUnavailableView(
              "No downloaded models", systemImage: "arrow.down.circle",
              description: Text("Download an appropriate model in Settings."))
          } else {
            ModelPicker(
              title: "Model", selection: $selection, choices: models, installed: store.installed
            ).disabled(store.busy)
            if kind == .asr { asrInput } else { ttsInput }
            WorkStatus(store: store)
            Button {
              start()
            } label: {
              Label("Run benchmark", systemImage: "speedometer").frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent).tint(.glade).disabled(
              store.busy || model == nil || (kind == .asr && file == nil))
            Text(
              "One warmup followed by three measured passes. The median pass is saved. Preparation is reported separately. Phased TTS measurements include reloads between phases; streaming measurements consume PCM immediately without playback waits."
            ).font(.caption).foregroundStyle(.secondary)
            ForEach(
              store.benchmarks.filter {
                $0.model == model?.name || $0.model.hasPrefix((model?.name ?? "") + " · ")
              }.prefix(12)
            ) { measurement in BenchmarkRow(measurement: measurement) }
          }
        }.padding(24)
      }.scrollDismissesKeyboard(.interactively)
        .navigationTitle(kind == .tts ? "TTS benchmark" : "ASR benchmark")
        .toolbar { Button("Done") { dismiss() }.disabled(store.busy) }
        .interactiveDismissDisabled(store.busy)
        .onAppear { selection = models.first?.id ?? "" }
        .onChange(of: selection) { _, _ in
          batchList = model.map { [.moss, .mossLocal].contains($0.family) } == true ? "1,2,4" : "1"
          if let model, ![.hybrid, .hybridCoreML].contains(model.family) { decoding = .tdt }
        }
        .fileImporter(
          isPresented: $importing, allowedContentTypes: kind == .asr ? [.audio] : [.plainText]
        ) { result in
          do {
            let url = try result.get()
            Task {
              do {
                if kind == .asr {
                  file = try await PlaygroundStore.copyImport(url, into: store.outputs)
                } else {
                  let scope = url.startAccessingSecurityScopedResource()
                  defer { if scope { url.stopAccessingSecurityScopedResource() } }
                  text = try ToolText.load(url)
                }
              } catch { store.error = PlaygroundStore.detail(error) }
            }
          } catch { store.error = PlaygroundStore.detail(error) }
        }
    }.dismissibleKeyboard(focus: $focusedField)
  }
  private var asrInput: some View {
    DemoCard {
      Label(file?.lastPathComponent ?? "Choose an audio file", systemImage: "waveform")
      Button("Open audio…") { importing = true }.buttonStyle(.bordered).disabled(store.busy)
      Button("Use 18-minute Moon speech") {
        store.fetchBenchmarkAudio { file = $0 }
      }.buttonStyle(.bordered).disabled(store.busy)
      if let model, [.hybrid, .hybridCoreML].contains(model.family) {
        Picker("Decoder", selection: $decoding) {
          Text("TDT").tag(ParakeetDecodingMode.tdt)
          Text("CTC").tag(ParakeetDecodingMode.ctc)
        }.pickerStyle(.segmented).disabled(store.busy)
      }
    }
  }
  private var ttsInput: some View {
    DemoCard {
      TextEditor(text: $text).font(.body).frame(minHeight: 180).disabled(store.busy)
        .focused($focusedField, equals: .benchmarkText)
        .accessibilityLabel("Benchmark text")
      HStack {
        Text("\(ToolText.paragraphs(text).count) ordered submissions").font(.caption)
          .foregroundStyle(.secondary)
        Spacer()
        Button("Open text…") { importing = true }.buttonStyle(.bordered).disabled(store.busy)
      }
      HStack {
        Text("Batch sizes")
        TextField("1,2,4", text: $batchList).textFieldStyle(.roundedBorder).frame(maxWidth: 160)
          .focused($focusedField, equals: .benchmarkBatches)
          .submitLabel(.done).onSubmit { focusedField = nil }
      }
      if model.map({ [.moss, .mossLocal, .kokoro].contains($0.family) }) != true {
        Text("This model supports batch size 1.").font(.caption).foregroundStyle(.secondary)
      }
      HStack {
        Toggle("Complete", isOn: $complete)
        Toggle("Streaming", isOn: $streaming)
      }
      HStack {
        Toggle("Resident", isOn: $resident)
        Toggle("Phased", isOn: $phased)
      }
      Text(
        "Each configuration uses the same text, voice, seed and submission count. Lane capacity and memory limits are enforced by the backend."
      ).font(.caption).foregroundStyle(.secondary)
    }.disabled(store.busy)
  }
  private func start() {
    focusedField = nil
    guard let model else { return }
    if kind == .asr {
      if let file { store.runASRBenchmark(model: model, file: file, decoding: decoding) }
      return
    }
    let parts = batchList.split(separator: ",", omittingEmptySubsequences: false)
    let batches = parts.compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
    guard batches.count == parts.count, !batches.isEmpty else {
      store.error = "Enter positive batch sizes separated by commas"
      return
    }
    let policies = (resident ? [SynthesisMemory.overlapped] : []) + (phased ? [.phased] : [])
    let modes =
      (complete ? [BenchmarkSynthesisMode.complete] : []) + (streaming ? [.streaming] : [])
    store.runTTSBenchmark(
      model: model, text: text, batches: batches, policies: policies, modes: modes)
  }
  static let defaultText = [
    "Sunlight filters through the leaves and settles on the quiet path. A light breeze carries the sound of birds across the clearing.",
    "The train leaves at nine tomorrow morning. Please bring a notebook, a bottle of water, and a comfortable pair of shoes.",
    "We will compare the results carefully before choosing a plan. A useful measurement should explain both the benefits and the limitations.",
    "The old library stands beside a small garden. Inside, shelves of books surround a bright room with a wide wooden table.",
    "A clear voice can make a difficult idea easier to understand. Short sentences and thoughtful pauses give the listener time to follow.",
    "After the rain, the streets were quiet and the sky turned blue. People stepped outside to enjoy the warm afternoon.",
    "The recipe calls for two apples, a cup of flour, and a little cinnamon. Mix everything gently and leave it in the oven.",
    "At the end of the walk, we found a bench overlooking the valley. We sat for a while and listened to the river below.",
  ].joined(separator: "\n\n")
}
