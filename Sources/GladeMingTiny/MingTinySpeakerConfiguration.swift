import Foundation
import Glade

struct MingTinySpeakerConfiguration: Decodable {
  struct Features: Decodable {
    let sample_rate, mel_bins, resampler_lowpass_filter_width: Int
    let mono, resampler, method, window: String
    let resampler_rolloff, frame_length_ms, frame_shift_ms, dither: Double
    let preemphasis_coefficient, low_freq, high_freq: Double
    let remove_dc_offset, snip_edges, round_to_power_of_two: Bool
    let use_log_fbank, use_power, use_energy: Bool
    let subtract_feature_mean_over_complete_reference, pad_or_trim_reference: Bool
  }
  let schema_version, embedding_dimension: Int
  let model_family, backend: String
  let dynamic_frame_count: Bool
  let feature_contract: Features

  func validate() throws {
    let f = feature_contract
    guard schema_version == 1, model_family == "campPlusSpeaker", backend == "mlx",
      embedding_dimension == 192, dynamic_frame_count,
      f.sample_rate == 16000, f.mel_bins == 80, f.resampler_lowpass_filter_width == 6,
      f.mono == "arithmetic_channel_mean", f.resampler == "sinc_interp_hann",
      f.method == "kaldi_fbank", f.window == "povey", f.resampler_rolloff == 0.99,
      f.frame_length_ms == 25, f.frame_shift_ms == 10, f.dither == 0,
      f.preemphasis_coefficient == 0.97, f.low_freq == 20, f.high_freq == 0,
      f.remove_dc_offset, f.snip_edges, f.round_to_power_of_two,
      f.use_log_fbank, f.use_power, !f.use_energy,
      f.subtract_feature_mean_over_complete_reference, !f.pad_or_trim_reference
    else { throw TTSError.invalidRequest("Unsupported Ming Tiny speaker feature contract") }
  }
}
