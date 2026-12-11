import Glade
import GladeTools
import SwiftUI

struct SettingsView: View {
  @Bindable var store: PlaygroundStore
  @State private var benchmark: ModelTask?
  @State private var deletion: GladeCatalogModel?
  @State private var notices = false
  @State private var inspected: GladeCatalogModel?
  var body: some View {
    DemoPage(title: "Settings", symbol: "slider.horizontal.3") {
      DemoCard {
        Text("Benchmarks").font(.headline)
        HStack(spacing: 12) {
          Button {
            benchmark = .asr
          } label: {
            Label("ASR benchmark", systemImage: "waveform").frame(maxWidth: .infinity)
          }
          Button {
            benchmark = .tts
          } label: {
            Label("TTS benchmark", systemImage: "speaker.wave.2").frame(maxWidth: .infinity)
          }
        }.buttonStyle(.bordered).disabled(store.busy)
        Text(
          "Warmup, separate preparation timing and median results. TTS can compare real batch sizes and phased execution."
        ).font(.caption).foregroundStyle(.secondary)
        if !store.benchmarks.isEmpty {
          DisclosureGroup("Previous results · \(store.benchmarks.count)") {
            VStack(spacing: 12) {
              ForEach(store.benchmarks.prefix(30)) { measurement in
                BenchmarkRow(measurement: measurement)
              }
              HStack {
                ShareLink(item: store.benchmarkJSON()) {
                  Label("Share JSON", systemImage: "square.and.arrow.up")
                }
                Spacer()
                Button("Clear results", role: .destructive) { store.removeBenchmarks() }
              }.buttonStyle(.bordered)
            }.padding(.top, 12)
          }
        }
      }
      WorkStatus(store: store)
      HStack {
        Text("Model library").font(.title2.bold())
        Spacer()
        Button {
          Task { await store.checkUpdates() }
        } label: {
          if store.checkingUpdates {
            ProgressView().controlSize(.small)
          } else {
            Label("Check updates", systemImage: "arrow.clockwise")
          }
        }.buttonStyle(.bordered).disabled(store.checkingUpdates || store.busy)
      }
      modelSection("Transcription", tasks: [.asr])
      modelSection("Live transcription", tasks: [.liveASR])
      modelSection("Speech synthesis", tasks: [.tts])
      modelSection("Audio analysis", tasks: [.alignment, .diarization, .vad])
      DemoCard {
        Button {
          notices = true
        } label: {
          Label("Notices & licenses", systemImage: "doc.text").frame(
            maxWidth: .infinity, alignment: .leading)
        }
        Text(
          "Model licenses are included with downloads. Example voices and Misaki have separate attributions."
        ).font(.caption).foregroundStyle(.secondary)
      }
    }
    .sheet(item: $benchmark) { kind in
      BenchmarkSheet(store: store, kind: kind).frame(minWidth: 320, minHeight: 500)
    }
    .sheet(isPresented: $notices) { NoticesView(store: store).frame(minWidth: 320, minHeight: 500) }
    .sheet(item: $store.languageModel) { model in
      ModelLanguagesView(store: store, model: model).frame(minWidth: 320, minHeight: 420)
    }
    .sheet(item: $inspected) { model in
      ModelInfoView(store: store, model: model).frame(minWidth: 320, minHeight: 500)
    }
    .confirmationDialog(
      "Remove \(deletion?.name ?? "model")?",
      isPresented: Binding(get: { deletion != nil }, set: { if !$0 { deletion = nil } }),
      titleVisibility: .visible
    ) {
      Button("Remove model", role: .destructive) {
        if let model = deletion { store.delete(model) }
        deletion = nil
      }
    } message: {
      Text("This removes this demo’s downloaded bundle and its model-specific preparation cache.")
    }
  }
  private func modelSection(_ title: String, tasks: [ModelTask]) -> some View {
    DemoCard {
      Text(title).font(.headline)
      let models = GladeModelCatalog.models.filter { tasks.contains($0.task) }
      ForEach(Array(models.enumerated()), id: \.element.id) { index, model in
        if index > 0 { Divider() }
        modelRow(model)
      }
    }
  }
  private func modelRow(_ model: GladeCatalogModel) -> some View {
    VStack(alignment: .leading, spacing: 10) {
      HStack(spacing: 12) {
        VStack(alignment: .leading, spacing: 4) {
          Text(model.name).font(.callout.weight(.medium))
          if [.moss, .mossLocal].contains(model.family) {
            Text("MLX generation · Core AI codec").font(.caption).foregroundStyle(.secondary)
          } else if model.family == .hybridCoreML {
            Text("Core ML · TDT and CTC").font(.caption).foregroundStyle(.secondary)
          } else if model.family == .mfa {
            Text("Native CPU acoustic alignment").font(.caption).foregroundStyle(.secondary)
          }
        }
        Spacer()
        if store.downloading.contains(model.id) {
          Button {
            store.cancelDownload(model)
          } label: {
            Image(systemName: "xmark.circle")
          }.accessibilityLabel("Cancel \(model.name) download")
        } else if store.installed.contains(model.id) {
          if store.updates.contains(model.id) {
            Button {
              store.download(model)
            } label: {
              Image(systemName: "arrow.down.circle")
            }.accessibilityLabel("Update \(model.name)").disabled(store.busy)
          } else {
            Image(systemName: "checkmark.circle.fill").foregroundStyle(Color.glade)
              .accessibilityLabel("Installed")
          }
          Menu {
            Link("Model source", destination: model.sourceURL)
            if model.task == .tts { Button("Languages") { store.languageModel = model } }
            Button("Bundle metadata") { inspected = model }
            Button("Prepare & inspect") {
              inspected = model
              store.prepare(model)
            }.disabled(store.busy)
            if model.family != .mfa && model.family != .hybridCoreML {
              Button("Clear preparation cache") { store.clearCache(model) }.disabled(
                store.busy)
            }
            Button("Remove", role: .destructive) { deletion = model }.disabled(store.busy)
          } label: {
            Image(systemName: "ellipsis.circle")
          }.accessibilityLabel("\(model.name) actions")
        } else {
          Button {
            store.download(model)
          } label: {
            Image(systemName: "arrow.down.circle")
          }.accessibilityLabel("Download \(model.name)")
        }
      }
      if let progress = store.transfers[model.id] {
        ProgressView(value: progress.fraction).tint(.glade)
        HStack {
          Text(progress.fraction.formatted(.percent.precision(.fractionLength(0))))
          Spacer()
          Text(
            ByteCountFormatter.string(
              fromByteCount: Int64(progress.bytesPerSecond), countStyle: .file) + "/s")
          if let left = progress.remainingSeconds { Text("· " + eta(left) + " left") }
        }.font(.caption.monospacedDigit()).foregroundStyle(.secondary)
      } else if store.downloading.contains(model.id) {
        ProgressView("Preparing download").font(.caption)
      }
      if let error = store.modelErrors[model.id] {
        Text(error).font(.caption).foregroundStyle(.red).textSelection(.enabled)
      }
    }
  }
  private func eta(_ seconds: Double) -> String {
    seconds >= 60
      ? String(format: "%dm %02ds", Int(seconds) / 60, Int(seconds) % 60) : "\(Int(ceil(seconds)))s"
  }
}
extension ModelTask: @retroactive Identifiable { public var id: String { rawValue } }

struct BenchmarkRow: View {
  let measurement: BenchmarkMeasurement
  var body: some View {
    VStack(alignment: .leading, spacing: 6) {
      HStack {
        Text(measurement.model).font(.callout.weight(.medium))
        Spacer()
        Text(String(format: "%.1f×", measurement.rtfx)).font(.headline.monospacedDigit())
          .foregroundStyle(Color.glade)
      }
      HStack {
        Text(
          measurement.mode + " · batch \(measurement.batchSize)"
            + (measurement.actualBatchSize.map { " · peak \($0) lanes" } ?? ""))
        Spacer()
        Text(String(format: "%.3f s", measurement.seconds)).monospacedDigit()
      }.font(.caption).foregroundStyle(.secondary)
      if let cache = measurement.cacheUpperBoundBytes {
        Text(
          "KV upper bound: "
            + ByteCountFormatter.string(fromByteCount: Int64(cache), countStyle: .memory)
        ).font(.caption2).foregroundStyle(.secondary)
      }
      Text(
        "Median of \(measurement.repetitions) · \(measurement.date.formatted(date:.abbreviated,time:.shortened))"
      ).font(.caption2).foregroundStyle(.secondary)
    }
  }
}
struct NoticesView: View {
  @Bindable var store: PlaygroundStore
  @Environment(\.dismiss) private var dismiss
  var body: some View {
    NavigationStack {
      ScrollView {
        VStack(alignment: .leading, spacing: 20) {
          Text("Example voices").font(.title2.bold())
          ForEach(ExampleVoices.all) { voice in
            VStack(alignment: .leading, spacing: 6) {
              Text(voice.name).font(.headline)
              Text(voice.attribution).font(.callout)
              Text(voice.license).font(.caption).foregroundStyle(.secondary)
              if let url = URL(string: voice.source) { Link("Source", destination: url) }
            }
          }
          Text("Misaki text frontend").font(.title2.bold())
          Text(
            "Misaki by hexgrad, Apache License 2.0. Glade ports its text processing, trained part-of-speech tagger and pronunciation fallback to Swift. Frontend model licenses are included with each download."
          )
          Link("Misaki source", destination: URL(string: "https://github.com/hexgrad/misaki")!)
          DisclosureGroup("Misaki license") {
            Text(MisakiPhonemizer.licenseText()).font(.caption).textSelection(.enabled)
          }
          DisclosureGroup("Ming TTS code licenses") {
            Text(MingTTSNotices.licenseText()).font(.caption).textSelection(.enabled).frame(
              maxWidth: .infinity, alignment: .leading)
          }
          DisclosureGroup("Library notices (Kaldi, SentencePiece)") {
            Text(GladeNotices.licenseText()).font(.caption).textSelection(.enabled).frame(
              maxWidth: .infinity, alignment: .leading)
          }
          ForEach(GladeModelCatalog.models.filter { store.installed.contains($0.id) }) { model in
            DisclosureGroup(model.name) {
              Text(license(model)).font(.caption).textSelection(.enabled).frame(
                maxWidth: .infinity, alignment: .leading)
            }
          }
        }.padding(24)
      }.navigationTitle("Notices & licenses").toolbar { Button("Done") { dismiss() } }
    }
  }
  private func license(_ model: GladeCatalogModel) -> String {
    let directory = store.models.directory(for: model)
    let files = [
      "LICENSE", "CODE-LICENSE", "NOTICE", "README.md",
      "frontend/MISAKI-LICENSE", "frontend/BART-LICENSE", "frontend/SPACY-LICENSE",
      "frontend/SPACY-SOURCES", "frontend/NOTICE",
      "frontend/japanese/BSD", "frontend/japanese/MECAB-LICENSE",
      "frontend/japanese/CUTLET-LICENSE",
      "frontend/chinese/NOTICE", "frontend/chinese/JIEBA-LICENSE",
      "frontend/chinese/PYPINYIN-LICENSE", "frontend/chinese/CN2AN-LICENSE",
      "frontend/multilingual/LICENSE", "frontend/multilingual/GRUUT-LICENSE",
    ]
    return files.compactMap {
      try? String(contentsOf: directory.appending(path: $0), encoding: .utf8)
    }.joined(separator: "\n\n")
  }
}

struct ModelInfoView: View {
  @Bindable var store: PlaygroundStore
  let model: GladeCatalogModel
  @Environment(\.dismiss) private var dismiss
  @State private var metadata = ""
  var body: some View {
    NavigationStack {
      ScrollView {
        VStack(alignment: .leading, spacing: 18) {
          WorkStatus(store: store)
          if let placements = store.placements[model.id], !placements.isEmpty {
            Text("Current-process compiler placement").font(.headline)
            ForEach(placements) { component in
              VStack(alignment: .leading, spacing: 4) {
                Text(component.asset).font(.callout.bold())
                Text(component.status).font(.caption)
                Text(component.options).font(.caption2).foregroundStyle(.secondary)
                Text(component.detail).font(.caption).textSelection(.enabled)
              }
            }
            Text("These are compiler-plan observations, not hardware utilization measurements.")
              .font(.caption).foregroundStyle(.secondary)
          }
          Text(metadata).font(.system(.caption, design: .monospaced)).textSelection(.enabled).frame(
            maxWidth: .infinity, alignment: .leading)
        }.padding(24)
      }.navigationTitle(model.name).toolbar { Button("Done") { dismiss() } }
        .task {
          let directory = store.models.directory(for: model)
          metadata =
            (try? await Task.detached { try ModelPreparation.metadata(directory: directory) }.value)
            ?? "Metadata unavailable"
        }
    }
  }
}

struct ModelLanguagesView: View {
  @Bindable var store: PlaygroundStore
  let model: GladeCatalogModel
  @Environment(\.dismiss) private var dismiss
  @State private var catalog: ModelLanguageDownloads?
  @State private var selected = Set<String>()
  @State private var installed = Set<String>()
  @State private var loaded = false
  @State private var error: String?
  var body: some View {
    NavigationStack {
      ScrollView {
        VStack(alignment: .leading, spacing: 20) {
          if !loaded {
            ProgressView("Loading languages")
          } else if let catalog {
            Text("Download the languages you need. Shared model files are stored once.").font(
              .callout
            ).foregroundStyle(.secondary)
            ForEach(catalog.languages) { language in
              HStack {
                Text(language.name)
                Spacer()
                Toggle(
                  language.name,
                  isOn: Binding(
                    get: { selected.contains(language.id) },
                    set: { value in
                      if value {
                        selected.insert(language.id)
                      } else {
                        selected.remove(language.id)
                      }
                    })
                ).labelsHidden().toggleStyle(.switch).disabled(installed.contains(language.id))
                Button(role: .destructive) {
                  Task {
                    await store.removeLanguage(language.id, from: model)
                    installed = (try? await store.models.installedLanguages(model)) ?? []
                    selected = installed
                  }
                } label: {
                  Image(systemName: "trash").frame(width: 32, height: 32)
                }
                .buttonStyle(.plain).accessibilityLabel("Remove \(language.name)")
                .disabled(
                  store.busy || store.downloading.contains(model.id)
                    || !installed.contains(language.id)
                )
                .opacity(installed.contains(language.id) ? 1 : 0)
                .accessibilityHidden(!installed.contains(language.id))
              }
            }
            if let bytes = try? catalog.bytes(for: selected) {
              Text(
                ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file)
                  + " selected, including shared files"
              ).font(.caption).foregroundStyle(.secondary)
            }
            Button("Download selected languages") {
              store.download(model, languages: selected)
              dismiss()
            }
            .buttonStyle(.borderedProminent).disabled(
              selected.isEmpty || selected.isSubset(of: installed)
                || store.downloading.contains(model.id)
                || (store.busy && store.installed.contains(model.id)))
          } else if error == nil {
            Text("This model uses one download.")
            if !store.installed.contains(model.id) {
              Button("Download \(model.name)") {
                store.download(model)
                dismiss()
              }.buttonStyle(.borderedProminent)
            }
          }
          if let error { Text(error).foregroundStyle(.red).textSelection(.enabled) }
        }.padding(24)
      }.navigationTitle(model.name).toolbar { Button("Done") { dismiss() } }
    }.task {
      do {
        catalog = try await store.models.languageCatalog(model)
        installed = try await store.models.installedLanguages(model)
        selected = installed.isEmpty ? Set(catalog.map { [$0.defaultLanguage] } ?? []) : installed
      } catch { self.error = PlaygroundStore.detail(error) }
      loaded = true
    }
  }
}
