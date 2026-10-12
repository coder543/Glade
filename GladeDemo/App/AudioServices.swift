@preconcurrency import AVFoundation
import Foundation
import Glade
import GladeTools
import Observation
#if os(iOS)
import UIKit
#else
import AppKit
#endif

@MainActor enum PlatformServices {
    static func copy(_ text: String) {
        #if os(iOS)
        UIPasteboard.general.string = text
        #else
        NSPasteboard.general.clearContents(); NSPasteboard.general.setString(text, forType: .string)
        #endif
    }
    static func copyAudio(_ url: URL) {
        #if os(iOS)
        if let provider = NSItemProvider(contentsOf: url) { UIPasteboard.general.itemProviders = [provider] }
        #else
        NSPasteboard.general.clearContents(); NSPasteboard.general.writeObjects([url as NSURL])
        #endif
    }
    static func keepAwake(_ enabled: Bool) {
        #if os(iOS)
        UIApplication.shared.isIdleTimerDisabled = enabled
        #endif
    }
}

/// All capture PCM is written to a local spool. Live inference reads bounded
/// blocks independently, so slow preparation cannot grow an in-memory queue.
private final class CaptureSpool: @unchecked Sendable {
    private let lock = NSLock()
    private let converter = STTAudioBufferConverter()
    private var writer: FileHandle?
    private var frames: Int64 = 0
    private var level: Float = 0
    private var failure: (any Error)?
    init(url: URL) throws {
        FileManager.default.createFile(atPath: url.path, contents: nil)
        writer = try FileHandle(forWritingTo: url)
    }
    func consume(_ buffer: AVAudioPCMBuffer) {
        lock.lock(); defer { lock.unlock() }
        guard writer != nil, failure == nil else { return }
        do { try write(converter.convert(buffer)) } catch { failure = error }
    }
    private func write(_ pcm: [Float]) throws {
        if pcm.isEmpty { return }
        try pcm.withUnsafeBytes { try writer?.write(contentsOf: $0) }
        frames += Int64(pcm.count)
        level = min(1, sqrt(pcm.reduce(0) { $0+$1*$1 } / Float(pcm.count))*8)
    }
    func finish() throws {
        lock.lock(); defer { lock.unlock() }
        if writer != nil { try write(converter.finish()); try writer?.close(); writer = nil }
        if let failure { throw failure }
    }
    var snapshot: (frames: Int64, level: Float) {
        lock.lock(); defer { lock.unlock() }; return (frames, level)
    }
}

actor RawPCMReader {
    private let input: FileHandle
    private var pending = Data()
    init(url: URL) throws { input = try FileHandle(forReadingFrom: url) }
    func read(maximumSamples: Int = 17920) throws -> [Float] {
        if let data = try input.read(upToCount: maximumSamples*4) { pending.append(data) }
        let count = pending.count/4
        let result = pending.withUnsafeBytes { raw in
            (0..<count).map { raw.loadUnaligned(fromByteOffset: $0*4, as: Float.self) }
        }
        pending.removeFirst(count*4); return result
    }
}

@MainActor @Observable final class MicrophoneRecorder {
    private var engine: AVAudioEngine?
    private var spool: CaptureSpool?
    private(set) var rawURL: URL?
    private(set) var isRecording = false
    var seconds: Double { Double(spool?.snapshot.frames ?? 0)/16000 }
    var level: Double { Double(spool?.snapshot.level ?? 0) }
    func start(in directory: URL) async throws {
        guard !isRecording else { return }
        #if os(iOS)
        let allowed = await AVAudioApplication.requestRecordPermission()
        #else
        let allowed = await AVCaptureDevice.requestAccess(for: .audio)
        #endif
        guard allowed else { throw ToolError.invalid("Enable microphone access for GladeDemo in System Settings") }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let url = directory.appending(path: "capture-\(UUID().uuidString).pcm")
        let spool = try CaptureSpool(url: url)
        #if os(iOS)
        try AVAudioSession.sharedInstance().setCategory(.record, mode: .default)
        try AVAudioSession.sharedInstance().setActive(true)
        #endif
        let engine = AVAudioEngine(), input = engine.inputNode
        let format = input.outputFormat(forBus: 0)
        guard format.sampleRate > 0, format.channelCount > 0 else { throw ToolError.invalid("No microphone input is available") }
        try input.installAudioTap(onBus: 0, bufferSize: 2048, format: format) { buffer,_ in spool.consume(AVAudioPCMBuffer(copying: buffer)) }
        do { engine.prepare(); try engine.start() }
        catch { input.removeTap(onBus: 0); throw error }
        self.engine = engine; self.spool = spool; rawURL = url; isRecording = true
    }
    func stop() throws {
        guard isRecording else { return }
        engine?.stop(); engine?.inputNode.removeTap(onBus: 0); engine = nil; isRecording = false
        try spool?.finish()
        #if os(iOS)
        try AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        #endif
    }
    func export(to url: URL) async throws {
        guard let rawURL else { throw ToolError.invalid("No recording is available") }
        let reader = try RawPCMReader(url: rawURL), writer = try AudioOutput(url: url)
        do {
            while true {
                let pcm = try await reader.read(maximumSamples: 65536)
                if pcm.isEmpty { break }
                try await writer.append(TTSAudio(pcm: pcm, sampleRate: 16000))
            }
            await writer.finish()
        } catch { await writer.finish(); throw error }
    }
}

/// Maps the player's render clock to actual submitted audio, excluding gaps
/// when generation leaves the node with no queued PCM.
struct StreamPlaybackClock {
    private var correction = 0.0
    mutating func enqueue(renderedSeconds:Double, submittedThrough:Double) {
        guard renderedSeconds.isFinite, submittedThrough.isFinite else { return }
        correction += max(0,renderedSeconds-correction-submittedThrough)
    }
    mutating func resume(renderedSeconds:Double, position:Double) {
        guard renderedSeconds.isFinite, position.isFinite else { return }
        correction = renderedSeconds-position
    }
    func position(renderedSeconds:Double, submittedThrough:Double) -> Double {
        guard renderedSeconds.isFinite, submittedThrough.isFinite else { return 0 }
        return min(max(0,submittedThrough),max(0,renderedSeconds-correction))
    }
}

/// Generation finishing must not interrupt PCM that is already playing.
/// Tokens also reject callbacks belonging to a stopped/replaced stream.
struct StreamPlaybackDrain {
    private var pending = Set<UUID>()
    private(set) var finishedFile: URL?
    mutating func enqueue() -> UUID { let token = UUID(); pending.insert(token); return token }
    mutating func played(_ queuedToken: UUID) -> URL? {
        guard pending.remove(queuedToken) != nil else { return nil }
        return pending.isEmpty ? finishedFile : nil
    }
    mutating func finish(_ file: URL) -> URL? {
        finishedFile = file
        return pending.isEmpty ? file : nil
    }
    mutating func reset() { self = .init() }
}

@MainActor @Observable final class AudioPlayer {
    private var filePlayer: AVAudioPlayer?
    private var streamEngine: AVAudioEngine?
    private var node: AVAudioPlayerNode?
    private var streamRate = 24000
    @ObservationIgnored private var startedStream = false
    @ObservationIgnored private var pausedByUser = false
    @ObservationIgnored private var streamClock = StreamPlaybackClock()
    @ObservationIgnored private var streamDrain = StreamPlaybackDrain()
    @ObservationIgnored private var ticker: Task<Void,Never>?
    var isPlaying = false
    var position: Double = 0
    var duration: Double = 0
    var streaming = false
    var playbackError: String?
    var playbackBuffer: TTSPlaybackBuffer?
    var startupTargetSeconds: Double = 2
    var bufferingForPlayback: Bool { streaming && !startedStream && !pausedByUser && duration > 0 }
    init() {
        ticker = Task { [weak self] in
            while !Task.isCancelled {
                self?.tick()
                try? await Task.sleep(for: .milliseconds(150))
            }
        }
    }
    deinit { ticker?.cancel() }
    private func tick() {
        if let filePlayer {
            position = filePlayer.currentTime; isPlaying = filePlayer.isPlaying
        } else if let node {
            if startedStream, node.isPlaying, let rendered = renderedSeconds {
                position = streamClock.position(renderedSeconds:rendered,submittedThrough:duration)
            }
            isPlaying = node.isPlaying
        }
        if let playbackBuffer {
            let position = position
            Task { try? await playbackBuffer.updatePlaybackPosition(seconds: position) }
        }
    }
    private var renderedSeconds: Double? {
        guard let node, let time = node.lastRenderTime, let rendered = node.playerTime(forNodeTime:time), rendered.sampleRate > 0 else { return nil }
        return Double(rendered.sampleTime)/rendered.sampleRate
    }
    private func activateOutput() throws {
        #if os(iOS)
        try AVAudioSession.sharedInstance().setCategory(.playback)
        try AVAudioSession.sharedInstance().setActive(true)
        #endif
    }
    func load(_ url: URL, autoplay: Bool = false, at offset: Double = 0) throws {
        stop(); try activateOutput()
        let player = try AVAudioPlayer(contentsOf: url)
        player.prepareToPlay(); player.currentTime = min(player.duration, max(0,offset))
        filePlayer = player; duration = player.duration; position = player.currentTime
        if autoplay { player.play(); isPlaying = true }
    }
    func beginStream(buffer: TTSPlaybackBuffer) throws {
        stop(); try activateOutput(); streaming = true; playbackBuffer = buffer
    }
    func enqueue(_ audio: TTSAudio) throws {
        if node == nil {
            let engine = AVAudioEngine(), node = AVAudioPlayerNode()
            let format = AVAudioFormat(standardFormatWithSampleRate: Double(audio.sampleRate), channels: AVAudioChannelCount(audio.channels))!
            engine.attach(node); try engine.connectNode(node, to: engine.mainMixerNode, format: format)
            try engine.start(); self.node = node; streamEngine = engine; streamRate = audio.sampleRate
        }
        guard streamRate == audio.sampleRate, node!.outputFormat(forBus: 0).channelCount == audio.channels else {
            throw ToolError.invalid("Streaming audio changed format")
        }
        let format = AVAudioFormat(standardFormatWithSampleRate: Double(audio.sampleRate), channels: AVAudioChannelCount(audio.channels))!
        let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(audio.frameCount))!
        buffer.frameLength = buffer.frameCapacity
        for channel in 0..<audio.channels { for frame in 0..<audio.frameCount {
            buffer.floatChannelData![channel][frame] = audio.pcm[frame*audio.channels+channel]
        } }
        let token = streamDrain.enqueue()
        node!.scheduleBuffer(buffer, completionCallbackType:.dataPlayedBack) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self, let file = self.streamDrain.played(token) else { return }
                do { try self.load(file, at:self.duration) }
                catch { self.playbackError = error.localizedDescription }
            }
        }
        if startedStream, node!.isPlaying, let rendered = renderedSeconds {
            streamClock.enqueue(renderedSeconds:rendered,submittedThrough:duration)
        }
        duration += audio.audioSeconds
    }
    func updateBufferStatus(_ status:TTSBufferStatus) {
        startupTargetSeconds = status.recommendedStartupSeconds
        guard streaming, !startedStream, !pausedByUser, duration > 0,
              status.startupReady, duration >= startupTargetSeconds || status.state == .finished else { return }
        do { try node?.playAudio(); isPlaying = true; startedStream = true }
        catch { playbackError = error.localizedDescription; pausedByUser = true }
    }
    func completeStream(_ url: URL) throws {
        tick()
        let autoplay = !pausedByUser
        streaming = false; playbackBuffer = nil
        if let ready = streamDrain.finish(url) {
            try load(ready, autoplay:autoplay && !startedStream, at:startedStream ? duration : position)
        } else if !startedStream && autoplay {
            try node?.playAudio(); isPlaying = true; startedStream = true
        }
    }
    func toggle() {
        if let player = filePlayer {
            if player.isPlaying { player.pause() } else { if player.currentTime >= player.duration { player.currentTime = 0 }; player.play() }
            isPlaying = player.isPlaying
        } else if let node {
            if isPlaying { tick(); node.pause(); isPlaying = false; pausedByUser = true }
            else {
                if pausedByUser, let rendered = renderedSeconds { streamClock.resume(renderedSeconds:rendered,position:position) }
                do { try node.playAudio(); isPlaying = true; startedStream = true; pausedByUser = false } catch { playbackError = error.localizedDescription }
            }
        }
    }
    func seek(_ seconds: Double) {
        if let filePlayer { filePlayer.currentTime = min(duration,max(0,seconds)); position = filePlayer.currentTime }
        else if let file = streamDrain.finishedFile {
            do { try load(file, autoplay:isPlaying, at:seconds) }
            catch { playbackError = error.localizedDescription }
        }
    }
    func stop() {
        filePlayer?.stop(); filePlayer = nil; node?.stop(); streamEngine?.stop(); node = nil; streamEngine = nil
        playbackBuffer = nil; streaming = false; isPlaying = false; position = 0; duration = 0
        playbackError = nil
        startedStream = false; pausedByUser = false
        streamClock = StreamPlaybackClock(); streamDrain.reset(); startupTargetSeconds = 2
    }
}
