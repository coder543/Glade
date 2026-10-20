import Foundation
import MLX
import XCTest

@testable import GladeMingTiny

final class MingTinyLanguageWeightsTests: XCTestCase {
  private func fixture(_ body: (URL) throws -> Void) throws {
    let directory = FileManager.default.temporaryDirectory.appending(
      path: "ming-tiny-weights-\(UUID())")
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    try body(directory)
  }

  private func writeManifest(
    _ directory: URL, tensor: MingTinyMappedWeights.Tensor, file: String = "weights.bin"
  ) throws {
    var tensors = fullDescriptors(start: 16_384)
    tensors["test"] = tensor
    let manifest = MingTinyMappedWeights.Manifest(
      schemaVersion: 1, modelFamily: "ming_3_tts_tiny_language", alignment: 16_384,
      file: file, quantizedLinears: quantization(), tensors: tensors)
    try JSONEncoder().encode(manifest).write(
      to: directory.appending(path: "mapped-weights.json"))
  }

  private func quantization() -> [String: MingTinyMappedWeights.Quantization] {
    Dictionary(
      uniqueKeysWithValues: MingTinyMappedWeights.requiredQuantizedLinears.map {
        ($0, .init(bits: 4, groupSize: 64))
      })
  }

  /// Construct descriptor-only fixtures without allocating model-sized data.
  private func fullDescriptors(start: Int = 0) -> [String: MingTinyMappedWeights.Tensor] {
    var offset = start
    var tensors: [String: MingTinyMappedWeights.Tensor] = [:]
    for (name, descriptor) in MingTinyMappedWeights.requiredTensors.sorted(by: { $0.key < $1.key })
    {
      let dtype = descriptor.dtypes.contains("bfloat16") ? "bfloat16" : descriptor.dtypes.first!
      let bytes = descriptor.shape.reduce(dtype == "bfloat16" ? 2 : 4, *)
      tensors[name] = .init(offset: offset, bytes: bytes, shape: descriptor.shape, dtype: dtype)
      offset += (bytes + 16_383) / 16_384 * 16_384
    }
    return tensors
  }

  private func manifest(
    tensors: [String: MingTinyMappedWeights.Tensor],
    quantized: [String: MingTinyMappedWeights.Quantization]? = nil
  ) -> MingTinyMappedWeights.Manifest {
    .init(
      schemaVersion: 1, modelFamily: "ming_3_tts_tiny_language", alignment: 16_384,
      file: "weights.bin", quantizedLinears: quantized ?? quantization(), tensors: tensors)
  }

  func testMappedFP32RunsWithoutChangingValues() throws {
    try fixture { directory in
      let source = MLXArray((0..<64).map(Float.init), [1, 64])
      let bytes = source.asData(access: .copy).data
      var padded = bytes
      padded.append(Data(repeating: 0, count: 16_384 - bytes.count))
      try padded.write(to: directory.appending(path: "weights.bin"))
      try writeManifest(
        directory, tensor: .init(offset: 0, bytes: bytes.count, shape: [1, 64], dtype: "float32"))
      let weights = try MingTinyMappedWeights(directory: directory)
      let mapped = try weights.array("test", shape: [1, 64], dtype: .float32)
      XCTAssertEqual((mapped * 2).asArray(Float.self), (0..<64).map { Float($0 * 2) })
      XCTAssertThrowsError(try weights.array("test", shape: [2, 32], dtype: .float32))
    }
  }

  func testRejectsTruncatedMappingBeforeMetalAccess() throws {
    try fixture { directory in
      try Data(repeating: 0, count: 256).write(to: directory.appending(path: "weights.bin"))
      try writeManifest(
        directory, tensor: .init(offset: 0, bytes: 256, shape: [1, 64], dtype: "float32"))
      let weights = try MingTinyMappedWeights(directory: directory)
      XCTAssertThrowsError(try weights.array("test", shape: [1, 64], dtype: .float32))
    }
  }

  func testRejectsEscapingFilePathAndOverflowedByteCount() throws {
    try fixture { directory in
      try writeManifest(
        directory, tensor: .init(offset: 0, bytes: 256, shape: [1, 64], dtype: "float32"),
        file: "../weights.bin")
      XCTAssertThrowsError(try MingTinyMappedWeights(directory: directory))
      try writeManifest(
        directory, tensor: .init(offset: 0, bytes: Int.max, shape: [1, 64], dtype: "float32"))
      XCTAssertThrowsError(try MingTinyMappedWeights(directory: directory))
    }
  }

  func testRequiredArchitectureDescriptors() throws {
    let tensors = fullDescriptors()
    XCTAssertEqual(tensors.count, 657)
    XCTAssertEqual(quantization().count, 69)
    XCTAssertNoThrow(try manifest(tensors: tensors).validateLayout())
    var missing = tensors
    missing.removeValue(forKey: "model.model.word_embeddings.weight")
    XCTAssertThrowsError(try manifest(tensors: missing).validateLayout())
    var wrongShape = tensors
    let name = "model.model.layers.3.attention.kv_a_proj_with_mqa.weight"
    let original = try XCTUnwrap(tensors[name])
    wrongShape[name] = .init(
      offset: original.offset, bytes: original.bytes, shape: [288, 3072], dtype: original.dtype)
    XCTAssertThrowsError(try manifest(tensors: wrongShape).validateLayout())
    var renamed = quantization()
    let projection = "model.model.layers.1.mlp.experts.gate_proj"
    renamed[projection + "_typo"] = renamed.removeValue(forKey: projection)
    XCTAssertEqual(renamed.count, 69)
    XCTAssertThrowsError(try manifest(tensors: tensors, quantized: renamed).validateLayout())
  }

  func testRejectsInvalidAdditionalDescriptorsAndRanges() throws {
    let tensors = fullDescriptors(start: 16_384)
    let goodExtra = MingTinyMappedWeights.Tensor(
      offset: 0, bytes: 16, shape: [4], dtype: "float32")
    var extra = tensors
    extra["source.extra_buffer"] = goodExtra
    XCTAssertNoThrow(try manifest(tensors: extra).validateLayout())
    for bad in [
      MingTinyMappedWeights.Tensor(offset: 0, bytes: 16, shape: [4], dtype: "float16"),
      .init(offset: 0, bytes: 16, shape: [8], dtype: "float32"),
      .init(
        offset: 0, bytes: Int.max, shape: [999_999, 999_999, 999_999, 999_999], dtype: "float32"),
      .init(offset: Int.max - 16_383, bytes: 16, shape: [4], dtype: "float32"),
      .init(offset: 16_384, bytes: 16, shape: [4], dtype: "float32"),
    ] {
      extra["source.extra_buffer"] = bad
      XCTAssertThrowsError(try manifest(tensors: extra).validateLayout())
    }
    XCTAssertThrowsError(try manifest(tensors: tensors).validateLayout(fileSize: 16_384))
  }

  func testRejectsInvalidModelAndContextMetadata() throws {
    let good = MingTinyLanguageConfiguration(
      schemaVersion: 1, modelFamily: "ming_3_tts_tiny_language", activationDType: "bfloat16",
      maximumPositions: 4096, normalizationEpsilon: 1e-6, ropeTheta: 10_000,
      weights: "mapped-weights.json")
    XCTAssertNoThrow(try good.validate())
    let bad = MingTinyLanguageConfiguration(
      schemaVersion: 1, modelFamily: "ming_3_tts_tiny_language", activationDType: "float16",
      maximumPositions: 4096, normalizationEpsilon: 1e-6, ropeTheta: 10_000,
      weights: "mapped-weights.json")
    XCTAssertThrowsError(try bad.validate())
  }
}
