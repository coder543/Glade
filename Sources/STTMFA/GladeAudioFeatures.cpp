#include "include/GladeAudioFeatures.h"
#include "feat/feature-fbank.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <stdexcept>

int32_t glade_campplus_features(const float *pcm, int32_t samples,
                               float *output, int32_t output_count,
                               char *error, size_t error_capacity) {
    try {
        if (!pcm || !output || samples < 400 || samples > 16000 * 600)
            throw std::invalid_argument("Invalid CAMP+ reference length");
        const int32_t frames = 1 + (samples - 400) / 160;
        if (output_count != frames * 80)
            throw std::invalid_argument("Invalid CAMP+ feature buffer size");
        if (!std::all_of(pcm, pcm + samples, [](float x) { return std::isfinite(x); }))
            throw std::invalid_argument("Nonfinite CAMP+ reference audio");
        kaldi::FbankOptions options;
        options.frame_opts.samp_freq = 16000;
        options.frame_opts.frame_length_ms = 25;
        options.frame_opts.frame_shift_ms = 10;
        options.frame_opts.dither = 0;
        options.frame_opts.preemph_coeff = 0.97;
        options.frame_opts.remove_dc_offset = true;
        options.frame_opts.window_type = "povey";
        options.frame_opts.round_to_power_of_two = true;
        options.frame_opts.snip_edges = true;
        options.mel_opts.num_bins = 80;
        options.mel_opts.low_freq = 20;
        options.mel_opts.high_freq = 0;
        options.use_energy = false;
        options.use_log_fbank = true;
        options.use_power = true;
        kaldi::Fbank computer(options);
        kaldi::SubVector<kaldi::BaseFloat> waveform(pcm, samples);
        kaldi::Matrix<kaldi::BaseFloat> features;
        computer.ComputeFeatures(waveform, 16000, 1, &features);
        if (features.NumRows() != frames || features.NumCols() != 80)
            throw std::runtime_error("Unexpected CAMP+ feature dimensions");
        for (int32_t bin = 0; bin < 80; ++bin) {
            double sum = 0;
            for (int32_t frame = 0; frame < frames; ++frame)
                sum += features(frame, bin);
            const float mean = static_cast<float>(sum / frames);
            for (int32_t frame = 0; frame < frames; ++frame) {
                const float value = features(frame, bin) - mean;
                if (!std::isfinite(value))
                    throw std::runtime_error("Nonfinite CAMP+ feature");
                output[frame * 80 + bin] = value;
            }
        }
        return 0;
    } catch (const std::exception &failure) {
        if (error && error_capacity) std::snprintf(error, error_capacity, "%s", failure.what());
    } catch (...) {
        if (error && error_capacity) std::snprintf(error, error_capacity, "CAMP+ feature extraction failed");
    }
    return 1;
}
