import CryptoKit
import Foundation
import Glade
import GladeMingTiny
import MLX

/// Fixed source posterior noise separates reference-encoder error from RNG differences.
func verifyReference(directory: URL, bundle: URL, output: URL) async throws {
  struct Request: Decodable {
    let task, text: String
    let reference_transcript, reference_audio_sha256: String
  }
  struct Operators: Decodable {
    let original_reference_sha256: String
  }
  struct Row: Codable {
    let component: String
    let difference: Difference
  }
  struct Report: Codable {
    let purpose, referenceSHA256, tensorSHA256, conditioningAudioSHA256: String
    let sourceSampleRate, sourceSamples, acousticFrames, promptTokens: Int
    let promptTokenIDsMatch: Bool
    let rows: [Row]
  }
  let reference = try TinyLanguageReference(directory: directory)
  let request = try JSONDecoder().decode(
    Request.self, from: Data(contentsOf: directory.appending(path: "reference.json")))
  guard request.task == "seed", !request.reference_transcript.isEmpty else {
    throw TTSError.invalidRequest("Real-reference qualification needs the saved seed-task case")
  }
  let conditioningFile = directory.appending(path: "conditioning-reference.wav")
  let conditioningHash = SHA256.hash(data: try Data(contentsOf: conditioningFile))
    .map { String(format: "%02x", $0) }.joined()
  guard conditioningHash == request.reference_audio_sha256 else {
    throw TTSError.invalidRequest("Conditioning audio does not match the source reference")
  }
  let operatorDirectory = directory.appending(path: "reference-operators")
  let operatorMetadata = try JSONDecoder().decode(
    Operators.self, from: Data(contentsOf: operatorDirectory.appending(path: "reference.json")))
  guard operatorMetadata.original_reference_sha256 == reference.metadataSHA256 else {
    throw TTSError.invalidRequest("Posterior operator fixtures refer to a different source run")
  }
  let operators = try TinyLanguageReference(directory: operatorDirectory)
  let model = try MingTinyModelBundle(directory: bundle)
  let audio = try MingTinyAudio(bundle: model.audio)
  func values(_ name: String) throws -> [Float] {
    try reference.tensor(name).asType(.float32).asArray(Float.self)
  }
  func difference(_ component: String, _ actual: [Float], _ expected: [Float]) throws -> Row {
    try Row(component: component, difference: Difference(actual: actual, expected: expected))
  }
  func roundedBF16(_ values: [Float]) -> [Float] {
    MLXArray(values).asType(.bfloat16).asType(.float32).asArray(Float.self)
  }
  let expectedLatents = try reference.tensor("voice.encoder.output.0")
  guard expectedLatents.ndim == 3, expectedLatents.dim(0) == 1,
    expectedLatents.dim(2) == 64, (1...4096).contains(expectedLatents.dim(1))
  else { throw TTSError.invalidRequest("Invalid source reference-latent shape") }
  let frames = expectedLatents.dim(1)
  guard try reference.tensor("voice.encoder.parameters").shape == [1, frames, 128],
    try reference.tensor("voice.encoder.posterior_noise").shape == [1, 64, frames]
  else { throw TTSError.invalidRequest("Invalid source posterior geometry") }
  let parameters = try values("voice.encoder.parameters")
  var expectedMeans: [Float] = []
  var expectedDeviations: [Float] = []
  let sourceDeviations = try operators.tensor("posterior.deviation").asType(.float32).asArray(
    Float.self)
  guard sourceDeviations.count == frames * 64 else {
    throw TTSError.invalidRequest("Invalid captured posterior deviation geometry")
  }
  for frame in 0..<frames {
    expectedMeans += parameters[frame * 128..<frame * 128 + 64]
    for channel in 0..<64 {
      expectedDeviations.append(sourceDeviations[channel * frames + frame])
    }
  }
  let sourceNoise = try values("voice.encoder.posterior_noise")
  let fixedNoise = (0..<frames).flatMap { frame in
    (0..<64).map { channel in sourceNoise[channel * frames + frame] }
  }
  let sourceLatents = expectedLatents.asType(.float32).asArray(Float.self)
  let waveform = try MingTinyReferenceAudio.read(conditioningFile)
  let pcm = try MingTinyReferenceAudio.resample(waveform.pcm, from: waveform.sampleRate, to: 44100)
  var paddedPCM = pcm
  paddedPCM += repeatElement(Float(0), count: (3528 - pcm.count % 3528) % 3528)
  guard paddedPCM.count == frames * 3528 else {
    throw TTSError.invalidRequest("Native reference length differs from source")
  }
  let sourceReconstruction = zip(zip(expectedMeans, expectedDeviations), fixedNoise).map {
    $0.0.0 + $0.0.1 * $0.1
  }
  var rows = [
    try difference("prepared PCM", paddedPCM, values("voice.encoder.input.0")),
    try difference("source posterior reconstruction", sourceReconstruction, sourceLatents),
  ]
  let prompt = try MingTinyPrompt(
    tokenizerData: Data(contentsOf: bundle.appending(path: "tokenizer.json")))
  let resolved = try MingTinyResolvedTask.resolve(
    task: .speech, text: request.text, targetLanguage: "English", referenceCount: 1,
    referenceTranscripts: [request.reference_transcript])
  let input = try prompt.input(resolved, referenceFrames: frames)
  let sourceIDs = try reference.tensor("prompt.ids").asArray(Int64.self)
  let idsMatch = input.ids.map(Int64.init) == sourceIDs
  guard idsMatch, input.speakerPositions.count == 1, let acousticStart = input.acousticStart,
    acousticStart >= 0, acousticStart + frames == input.ids.count
  else {
    throw TTSError.invalidRequest("Native reference prompt tokens or injection positions differ")
  }
  let expectedPrompt = try values("step0.language.input.inputs_embeds")
  guard expectedPrompt.count == input.ids.count * 1536 else {
    throw TTSError.invalidRequest("Invalid source injected-prompt shape")
  }
  let expectedAcousticRows = Array(expectedPrompt[(acousticStart * 1536)...])
  do {
    let speaker = try MingTinySpeaker(directory: model.speakerDirectory)
    defer { speaker.unload() }
    let speakerPCM = try MingTinyReferenceAudio.resample(
      waveform.pcm, from: waveform.sampleRate, to: 16000)
    let features = try MingTinyReferenceAudio.speakerFeatures(speakerPCM)
    let embedding = try speaker.embedding(features: features.values, frames: features.frames)
    rows.append(try difference("speaker pipeline", embedding, values("voice.speaker.embedding")))
    let isolatedSpeaker = try await audio.projectSpeaker(values("voice.speaker.embedding"))
    rows.append(
      try difference(
        "speaker projection with source embedding", isolatedSpeaker,
        values("voice.speaker.projection_output")))
    let speakerRow = try await audio.projectSpeaker(embedding)
    rows.append(
      try difference(
        "speaker projection with native embedding", speakerRow,
        values("voice.speaker.projection_output")))
    let posterior = try await audio.encode(pcm: pcm)
    guard posterior.frames == frames else {
      throw TTSError.invalidRequest("Native acoustic posterior length differs")
    }
    rows.append(try difference("posterior means", posterior.means, expectedMeans))
    rows.append(
      try difference(
        "posterior deviations", posterior.deviations,
        expectedDeviations))
    let sampled = try posterior.sample(noise: fixedNoise)
    rows.append(try difference("posterior sample with source noise", sampled, sourceLatents))
    let isolatedAcoustic = roundedBF16(try await audio.aggregate(sourceLatents))
    rows.append(
      try difference(
        "acoustic prompt with source latents", isolatedAcoustic, expectedAcousticRows))
    let acoustic = roundedBF16(try await audio.aggregate(sampled))
    rows.append(
      try difference("acoustic prompt with native latents", acoustic, expectedAcousticRows))

    // Only map the embedding table. This check never runs the language decoder.
    let weights = try MingTinyMappedWeights(directory: model.languageDirectory)
    let embeddingTable = try weights.array(
      "model.model.word_embeddings.weight", shape: [157184, 1536], dtype: .bfloat16)
    let rawRows = embeddingTable.take(MLXArray(input.ids.map(Int32.init)), axis: 0)
      .asType(.float32).asArray(Float.self)
    rows.append(try difference("token embeddings", rawRows, values("prompt.raw_embeddings")))
    var assembled = rawRows
    let speakerPosition = input.speakerPositions[0]
    assembled.replaceSubrange(
      speakerPosition * 1536..<(speakerPosition + 1) * 1536, with: speakerRow)
    assembled.replaceSubrange(acousticStart * 1536..<assembled.count, with: acoustic)
    rows.append(try difference("component-assembled injected prompt", assembled, expectedPrompt))
    try await audio.unload()
  } catch {
    try? await audio.unload()
    throw error
  }
  let report = Report(
    purpose:
      "Numerical reference-conditioning comparison with fixed source noise; not a speed or perceptual-quality measurement.",
    referenceSHA256: reference.metadataSHA256, tensorSHA256: reference.tensorSHA256,
    conditioningAudioSHA256: conditioningHash, sourceSampleRate: waveform.sampleRate,
    sourceSamples: waveform.pcm.count, acousticFrames: frames, promptTokens: input.ids.count,
    promptTokenIDsMatch: idsMatch, rows: rows)
  let encoder = JSONEncoder()
  encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
  let data = try encoder.encode(report)
  try data.write(to: output, options: .atomic)
  print(String(decoding: data, as: UTF8.self))
}
