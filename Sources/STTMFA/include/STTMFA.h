#ifndef STT_MFA_H
#define STT_MFA_H

#include <stdint.h>
#include <stddef.h>
#include "GladeTextFST.h"
#include "GladeAudioFeatures.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct STTMFAEngine STTMFAEngine;
typedef struct {
    double dither, frame_shift, frame_length, low_frequency, high_frequency;
    double preemphasis, cepstral_lifter, energy_floor;
    double silence_probability, initial_silence_probability;
    double final_silence_correction, final_non_silence_correction;
    int32_t snip_edges, num_coefficients, num_mel_bins, splice_context;
} STTMFAOptions;
typedef struct { int32_t start_frame, end_frame; } STTMFAWordSpan;

STTMFAEngine *stt_mfa_create(const char *directory, const char *dictionary,
                           STTMFAOptions options, char *error, size_t error_capacity);
void stt_mfa_destroy(STTMFAEngine *engine);
void stt_mfa_reset_cancellation(STTMFAEngine *engine);
void stt_mfa_cancel(STTMFAEngine *engine);
// words is a whitespace-separated normalized transcript. One output per word.
// Returns 0 on complete alignment, 3 on a verified complete-word prefix,
// 2 on cancellation, 1 on failure. Unresolved prefix-tail spans are {-1, -1}.
// Never crosses the C ABI with an exception.
int32_t stt_mfa_align(STTMFAEngine *engine, const float *pcm, int32_t samples,
                      const char *words, STTMFAWordSpan *spans, int32_t span_capacity,
                      char *error, size_t error_capacity);
// Independent wider search used to detect complete but unstable alignments.
int32_t stt_mfa_align_wide(STTMFAEngine *engine, const float *pcm, int32_t samples,
                      const char *words, STTMFAWordSpan *spans, int32_t span_capacity,
                      char *error, size_t error_capacity);
// Align only the acoustically supported prefix. Unlike forced alignment, this
// does not prefer a path reaching the end of the supplied transcript.
int32_t stt_mfa_align_prefix(STTMFAEngine *engine, const float *pcm, int32_t samples,
                      const char *words, STTMFAWordSpan *spans, int32_t span_capacity,
                      char *error, size_t error_capacity);

#ifdef __cplusplus
}
#endif
#endif
