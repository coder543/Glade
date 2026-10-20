import Foundation
import Glade

package struct MingTinyAudioBundle: Sendable {
  struct Tensor: Decodable, Sendable {
    let offset, count: Int
    let shape: [Int]
  }
  struct Metadata: Decodable, Sendable {
    struct Asset: Decodable, Sendable {
      struct Function: Decodable, Sendable {
        let name: String
        let inputs, output_shapes: [String: [Int]]
        let outputs: [String]
      }
      let name: String
      let family: String?
      let layer_start, layers, cache_capacity, window: Int?
      let functions: [Function]
    }
    let schema_version, sample_rate, channels, latent_dimension, condition_dimension: Int
    let model_family: String
    let hidden_size, layers, attention_heads, kv_heads, head_dimension: Int
    let rope_theta, rms_norm_epsilon: Double
    let codec_cache_capacity, codec_frame_capacity, codec_attention_window: Int
    let codec_fft_size, codec_hop_length, codec_padding, codec_upsample_factor,
      codec_group_layers: Int
    let codec_upsample_align_corners: Bool
    let precision, normalization, attention, preferred_compute_unit_kind: String
    let projection_reduction_channels: Int
    let flow_projection_reduction_channels: Int?
    let flow_hidden_size, flow_layers, aggregator_hidden_size, aggregator_layers: Int
    let resources, resource_data, codec_window_resource, stop_projection, speaker_projection: String
    let time_features_resource, timesteps_resource: String
    let assets: [Asset]

    func validate() throws {
      guard schema_version == 1, model_family == "mingTinyTTSAudio",
        sample_rate == 44100, channels == 1, latent_dimension == 64, condition_dimension == 1536,
        hidden_size == 896, layers == 24, attention_heads == 14, kv_heads == 2,
        head_dimension == 64,
        rope_theta == 1_000_000, rms_norm_epsilon == 1e-6,
        codec_cache_capacity == 64, codec_frame_capacity == 32, codec_attention_window == 64,
        codec_fft_size == 3528, codec_hop_length == 882, codec_padding == 1323,
        codec_upsample_factor == 4, !codec_upsample_align_corners, codec_group_layers == 12,
        precision == "w8a16", normalization == "scaled-fp16", attention == "repeated-kv",
        ["ane", "gpu", "cpu"].contains(preferred_compute_unit_kind),
        projection_reduction_channels == 256, flow_projection_reduction_channels == nil,
        flow_hidden_size == 1024, flow_layers == 16, aggregator_hidden_size == 1024,
        aggregator_layers == 8, codec_window_resource == "audio.decoder.head.istft.window",
        stop_projection == "stop_head", speaker_projection == "spk_head",
        time_features_resource == "flow.time_features", timesteps_resource == "flow.timesteps"
      else { throw TTSError.invalidRequest("Unsupported Ming Tiny audio architecture") }
      let expected = Set([
        "flow", "aggregator", "codec-0", "codec-1", "encoder-0", "encoder-1",
        "encoder-aggregator-0",
      ])
      guard assets.count == expected.count, Set(assets.map(\.name)) == expected else {
        throw TTSError.invalidRequest("Missing or duplicate Ming Tiny audio graphs")
      }
      for asset in assets {
        guard asset.functions.count == 1, let function = asset.functions.first,
          function.name == "main"
        else {
          throw TTSError.invalidRequest("Invalid Ming Tiny audio entrypoint")
        }
        var inputs: [String: [Int]]
        var outputs: [String: [Int]]
        var order: [String]
        if asset.name == "aggregator" || asset.name == "flow" {
          guard asset.family == nil, asset.layer_start == nil, asset.layers == nil,
            asset.cache_capacity == nil, asset.window == nil
          else { throw TTSError.invalidRequest("Unexpected Ming Tiny feed-forward cache") }
          if asset.name == "aggregator" {
            inputs = ["latent": [1, 64, 1, 1]]
            outputs = ["hidden": [1, 1536, 1, 1]]
            order = ["hidden"]
          } else {
            inputs = [
              "noise": [1, 64, 1, 1], "history": [1, 64, 1, 1],
              "condition": [1, 1536, 1, 1], "time_features": [1, 1024, 1, 1],
            ]
            outputs = ["velocity": [2, 64, 1, 1]]
            order = ["velocity"]
          }
        } else {
          let aggregator = asset.name == "encoder-aggregator-0"
          let family =
            aggregator ? "encoder-aggregator" : asset.name.hasPrefix("codec") ? "codec" : "encoder"
          let group = aggregator ? 4 : 12
          let start = asset.name.hasSuffix("-1") ? 12 : 0
          let positions = aggregator ? 40 : 32
          guard asset.family == family, asset.layer_start == start, asset.layers == group,
            asset.cache_capacity == 64, asset.window == 64
          else { throw TTSError.invalidRequest("Invalid Ming Tiny audio graph grouping") }
          inputs = [
            "hidden": [1, 896, 1, positions], "cos": [1, 64, 1, positions],
            "sin": [1, 64, 1, positions],
            "mask": [1, 64 + positions, 1, positions],
            "keys": [1, group * 128, 1, 64], "values": [1, group * 128, 1, 64],
          ]
          outputs = [
            "hidden": [1, 896, 1, positions],
            "next_keys": [1, group * 128, 1, positions],
            "next_values": [1, group * 128, 1, positions],
          ]
          order = ["hidden", "next_keys", "next_values"]
          if asset.name == "codec-1" {
            outputs["spectrum"] = [1, 3530, 1, positions]
            order.append("spectrum")
          }
        }
        guard function.inputs == inputs, function.output_shapes == outputs,
          function.outputs == order
        else {
          throw TTSError.invalidRequest("Invalid Ming Tiny \(asset.name) tensor contract")
        }
      }
    }
  }
  let directory: URL
  let metadata: Metadata
  let tensors: [String: Tensor]
  let resourcesURL: URL

  init(directory: URL) throws {
    let metadata = try JSONDecoder().decode(
      Metadata.self,
      from: Data(contentsOf: MingTinyModelBundle.file("metadata.json", in: directory)))
    try metadata.validate()
    for asset in metadata.assets {
      let path = try CoreAIModelAsset.required(in: directory, named: asset.name)
      guard path.path.hasPrefix(directory.resolvingSymlinksInPath().path + "/") else {
        throw TTSError.invalidRequest("Escaped Ming Tiny audio asset")
      }
    }
    let tensors = try JSONDecoder().decode(
      [String: Tensor].self,
      from: Data(contentsOf: MingTinyModelBundle.file(metadata.resources, in: directory)))
    let resourcesURL = try MingTinyModelBundle.file(metadata.resource_data, in: directory)
    let bytes = try resourcesURL.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? -1
    guard bytes > 0, bytes.isMultiple(of: 4), bytes <= 128 * 1024 * 1024 else {
      throw TTSError.invalidRequest("Invalid Ming Tiny audio resource size")
    }
    var offset = 0
    for tensor in tensors.values.sorted(by: { $0.offset < $1.offset }) {
      guard tensor.offset == offset, tensor.count > 0, tensor.count <= bytes / 4 - offset,
        !tensor.shape.isEmpty, tensor.shape.count <= 4,
        tensor.shape.allSatisfy({ (1...1_000_000).contains($0) }),
        tensor.shape.reduce(1.0, { $0 * Double($1) }) == Double(tensor.count)
      else { throw TTSError.invalidRequest("Invalid Ming Tiny audio resource layout") }
      offset += tensor.count
    }
    guard offset == bytes / 4 else {
      throw TTSError.invalidRequest("Truncated Ming Tiny audio resources")
    }
    let shapes = [
      "flow.time_features": [10, 1024], "flow.timesteps": [11],
      "audio.decoder.fc1.weight": [896, 64], "audio.decoder.fc1.bias": [896],
      "audio.decoder.head.istft.window": [3528],
      "audio.encoder.fc1.weight": [896, 882], "audio.encoder.fc2.weight": [896, 896],
      "audio.encoder.fc2.bias": [896], "audio.encoder.fc3.weight": [128, 896],
      "audio.encoder.fc3.bias": [128], "audio.encoder.cls_embed": [1, 1, 896],
      "spk_head.weight": [1536, 192], "spk_head.bias": [1536],
      "stop_head.weight": [2, 1536], "stop_head.bias": [2],
    ]
    for (name, shape) in shapes where tensors[name]?.shape != shape {
      throw TTSError.invalidRequest("Missing or incorrectly sized Ming Tiny resource: \(name)")
    }
    self.directory = directory
    self.metadata = metadata
    self.tensors = tensors
    self.resourcesURL = resourcesURL
  }
}
