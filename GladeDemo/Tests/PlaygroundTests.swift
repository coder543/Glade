import Foundation
import Testing
import Glade
import GladeTools
@testable import GladeDemoCore

@MainActor @Test func recorderReadinessReflectsProcessingAndModelAvailability() {
    let root = FileManager.default.temporaryDirectory.appending(path:UUID().uuidString)
    defer { try? FileManager.default.removeItem(at:root) }
    let store = PlaygroundStore(root:root)
    #expect(store.recorderHeading == "Speech model required")
    store.installed = [store.asrModelID]
    #expect(store.recorderHeading == "Ready to record")
    store.asrFile = URL(filePath:"/unused/saved-recording.wav")
    store.busy = true; store.status = "Preparing transcription"
    #expect(store.recorderHeading == "Recorded audio")
    #expect(store.recorderDetail == "Preparing transcription")
    store.asrFile = nil
    #expect(store.recorderHeading == "Recording unavailable")
    store.busy = false
    #expect(store.recorderHeading == "Ready to record")
}

@MainActor @Test func benchmarkHistorySurvivesReopening() throws {
    let root=FileManager.default.temporaryDirectory.appending(path:UUID().uuidString)
    defer { try? FileManager.default.removeItem(at:root) }
    let store=PlaygroundStore(root:root)
    let measurement=BenchmarkMeasurement(model:"Fake",mode:"complete · phased",batchSize:4,repetitions:3,
        preparationSeconds:5,audioSeconds:60,seconds:2,actualBatchSize:2,cacheUpperBoundBytes:1000)
    store.saveBenchmark(measurement)
    let reopened=PlaygroundStore(root:root)
    #expect(reopened.benchmarks.count==1)
    #expect(reopened.benchmarks[0].id==measurement.id)
    #expect(reopened.benchmarks[0].actualBatchSize==2)
    reopened.removeBenchmarks()
    #expect(PlaygroundStore(root:root).benchmarks.isEmpty)
}
@MainActor @Test func cancellationJoinsBeforeAnotherOperationStarts() async throws {
    let root=FileManager.default.temporaryDirectory.appending(path:UUID().uuidString)
    defer { try? FileManager.default.removeItem(at:root) }
    let store=PlaygroundStore(root:root)
    var joined=false,unexpected=false
    store.run("Fake work") {
        defer { joined=true }
        try await Task.sleep(for:.seconds(10))
    }
    #expect(store.busy)
    await Task.yield()
    store.run("Must not overlap") { unexpected=true }
    #expect(!unexpected)
    store.cancel()
    for _ in 0..<100 where store.busy { try await Task.sleep(for:.milliseconds(5)) }
    #expect(joined)
    #expect(!store.busy)
    #expect(store.error==nil)
}
@Test func rawSpoolReaderPreservesPartialFloatWrites() async throws {
    let url=FileManager.default.temporaryDirectory.appending(path:UUID().uuidString)
    defer { try? FileManager.default.removeItem(at:url) }
    FileManager.default.createFile(atPath:url.path,contents:nil)
    let writer=try FileHandle(forWritingTo:url), reader=try RawPCMReader(url:url)
    let samples:[Float]=[0.25,-0.5,1]
    let bytes=samples.withUnsafeBytes { Data($0) }
    try writer.write(contentsOf:bytes.prefix(3))
    #expect(try await reader.read().isEmpty)
    try writer.write(contentsOf:bytes.dropFirst(3).prefix(3))
    #expect(try await reader.read()==[0.25])
    try writer.write(contentsOf:bytes.dropFirst(6))
    #expect(try await reader.read()==[-0.5,1])
    try writer.close()
}
@MainActor @Test func openingTheStoreDoesNotDownloadOrLoadModels() async throws {
    let root=FileManager.default.temporaryDirectory.appending(path:UUID().uuidString)
    defer { try? FileManager.default.removeItem(at:root) }
    let store=PlaygroundStore(root:root)
    await store.refresh()
    #expect(store.installed.isEmpty)
    #expect(store.transfers.isEmpty)
    #expect(!store.busy)
    #expect(store.asrModelID=="cohere")
}
@Test func renderClockExcludesUnderrunGaps() {
    var clock=StreamPlaybackClock()
    #expect(clock.position(renderedSeconds:1,submittedThrough:2)==1)
    #expect(clock.position(renderedSeconds:4,submittedThrough:2)==2)
    clock.enqueue(renderedSeconds:4,submittedThrough:2)
    #expect(clock.position(renderedSeconds:4.5,submittedThrough:5)==2.5)
    clock.enqueue(renderedSeconds:5,submittedThrough:5)
    #expect(clock.position(renderedSeconds:5.5,submittedThrough:7)==3.5)
}
@Test func renderClockHandlesPausedOrResetTransport() {
    var clock=StreamPlaybackClock()
    clock.resume(renderedSeconds:0,position:3)
    #expect(clock.position(renderedSeconds:0.5,submittedThrough:7)==3.5)
    #expect(clock.position(renderedSeconds:.nan,submittedThrough:7)==0)
}

private actor DemoASRFake {
    var recognitions: [(model:String,file:URL,decoding:ParakeetDecodingMode,vad:URL?)] = []
    var alignments: [String] = []
    var failMFA = false
    var services: DemoASRServices {
        DemoASRServices(transcribe: { directory,file,options,_,receive in
            await self.record(directory,file,options)
            let native: [STTWordTiming]? = directory.lastPathComponent == "cohere" ? nil : [.init(text:"Hello",startSeconds:0.1,endSeconds:0.4)]
            let segment = STTTranscriptSegment(text:"Hello",startSample:16000,sampleCount:16000,wordTimings:native)
            try await receive(segment)
            return ASRResult(segments:[segment],audioSeconds:2,preparationSeconds:0,inferenceSeconds:0.1)
        }, align: { directory,_,_,_,_ in
            try await self.align(directory.lastPathComponent)
        })
    }
    private func record(_ directory:URL,_ file:URL,_ options:ASROptions) {
        recognitions.append((directory.lastPathComponent,file,options.decoding,options.vadDirectory))
    }
    private func align(_ id:String) throws -> [STTWordTiming] {
        alignments.append(id)
        if failMFA && id == "mfa" { throw ToolError.invalid("Fake alignment failure") }
        return [.init(text:"Hello",startSeconds:id == "mfa" ? 1.2 : 1.3,endSeconds:1.6)]
    }
    func failFirstAligner() { failMFA = true }
}
@MainActor private func waitForOperation(_ store:PlaygroundStore) async throws {
    for _ in 0..<200 where store.busy { try await Task.sleep(for:.milliseconds(5)) }
    #expect(!store.busy)
}

@MainActor @Test func repeatedTranscriptionReusesAudioAndRetainsIndependentTimingResults() async throws {
    let root=FileManager.default.temporaryDirectory.appending(path:UUID().uuidString)
    defer { try? FileManager.default.removeItem(at:root) }
    let fake=DemoASRFake(), store=PlaygroundStore(root:root,asrServices:await fake.services)
    let audio=store.outputs.appending(path:"recorded.wav"), bytes=Data("unchanged capture".utf8)
    try bytes.write(to:audio); store.asrFile=audio
    store.installed=["cohere","parakeet-110-fast","mfa","qwen-aligner"]
    store.transcribe(); try await waitForOperation(store)
    #expect(store.timingResults.map(\.id)==["mfa","qwen-aligner"])
    #expect(store.transcript=="Hello")
    store.selectedTimingID="qwen-aligner"
    #expect(store.selectedTimingResult?.words.first?.startSeconds==1.3)
    #expect(await fake.alignments.count==2)
    store.asrModelID="parakeet-110-fast"; store.decoding = .ctc
    store.transcribe(); try await waitForOperation(store)
    #expect(store.asrFile==audio)
    #expect(try Data(contentsOf:audio)==bytes)
    #expect(store.timingResults.map(\.id)==["native","mfa","qwen-aligner"])
    #expect(store.timingResults.first?.words.first?.startSeconds==1.1)
    let calls=await fake.recognitions
    #expect(calls.map(\.file)==[audio,audio])
    #expect(calls.map(\.model)==["cohere","parakeet-110-fast"])
    #expect(calls.last?.decoding == .ctc)
    #expect(store.error==nil)
}

@MainActor @Test func oneAlignmentFailureDoesNotDiscardTranscriptOrOtherTimings() async throws {
    let root=FileManager.default.temporaryDirectory.appending(path:UUID().uuidString)
    defer { try? FileManager.default.removeItem(at:root) }
    let fake=DemoASRFake(); await fake.failFirstAligner()
    let store=PlaygroundStore(root:root,asrServices:await fake.services)
    store.installed=["cohere","mfa","qwen-aligner"]; store.asrFile=root.appending(path:"fake.wav")
    store.transcribe(); try await waitForOperation(store)
    #expect(store.transcript=="Hello")
    #expect(store.timingResults.map(\.id)==["qwen-aligner"])
    #expect(store.timingErrors.count==1)
    #expect(store.error==nil)
}

@MainActor @Test func selectorsOnlyIncludeInstalledModelsAndNativeChunkingRejectsStaleSileroSelection() async throws {
    let root=FileManager.default.temporaryDirectory.appending(path:UUID().uuidString)
    defer { try? FileManager.default.removeItem(at:root) }
    let fake=DemoASRFake(), store=PlaygroundStore(root:root,asrServices:await fake.services)
    #expect(store.availableASR.isEmpty && store.availableTTS.isEmpty)
    store.installed=["parakeet-ultra","pocket","silero"]
    let directory=store.models.directory(for:try GladeModelCatalog.model("parakeet-ultra"))
    try FileManager.default.createDirectory(at:directory,withIntermediateDirectories:true)
    try Data(#"{"vad":{}}"#.utf8).write(to:directory.appending(path:"metadata.json"))
    try Data(#"{"chunk_policy":"learned"}"#.utf8).write(to:directory.appending(path:"runtime.json"))
    store.reconcileModelSelections()
    #expect(store.asrModelID=="parakeet-ultra")
    #expect(store.ttsModelID=="pocket")
    #expect(store.availableASR.map(\.id)==["parakeet-ultra"])
    #expect(store.availableTTS.map(\.id)==["pocket"])
    #expect(store.usesNativeChunking && !store.canUseSileroPlanning)
    store.useVAD=true; store.asrFile=root.appending(path:"fake.wav")
    store.transcribe(); try await waitForOperation(store)
    #expect(await fake.recognitions.first?.vad==nil)
}
