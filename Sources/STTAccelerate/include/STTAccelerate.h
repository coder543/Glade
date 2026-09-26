#pragma once
#include <stdbool.h>
#include <stdint.h>

// Row-major FP32 operations. The implementation selects Accelerate's modern
// BLAS headers without requiring importing applications to set compiler flags.
void stt_sgemm(bool transpose_a, bool transpose_b, int32_t rows, int32_t columns,
               int32_t inner, float alpha, const float *a, int32_t a_stride,
               const float *b, int32_t b_stride, float beta, float *c, int32_t c_stride);
void stt_sgemv(bool transpose, int32_t rows, int32_t columns, float alpha,
               const float *a, int32_t a_stride, const float *x, int32_t x_stride,
               float beta, float *y, int32_t y_stride);
