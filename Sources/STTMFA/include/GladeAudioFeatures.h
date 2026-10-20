#ifndef GLADE_AUDIO_FEATURES_H
#define GLADE_AUDIO_FEATURES_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

// CAMP+ features: 16 kHz mono, 80 log-mel bins, 25 ms Povey window,
// 10 ms stride, no dither, and mean subtraction over the complete reference.
// No padding or truncation. The caller allocates exactly
// (1 + (samples - 400) / 160) * 80 floats. Returns zero on success.
// References are bounded to ten minutes; exceptions never cross this ABI.
int32_t glade_campplus_features(const float *pcm, int32_t samples,
                               float *output, int32_t output_count,
                               char *error, size_t error_capacity);

#ifdef __cplusplus
}
#endif
#endif
