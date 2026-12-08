/* ref_conv.h - float convolutions.
 *
 * "Depthwise" means each channel is filtered on its own, with its own
 * filter; nothing mixes the channels.
 */
#ifndef REF_CONV_H
#define REF_CONV_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 3x3 convolution, stride 2 on both axes, 'same' padding (taps outside the
 * image are left out).
 *
 * Over an image x[T][F][in_c], for output rows [o0, o0+on) only, so a tall
 * image can run in chunks: x holds just the input rows from global row i0
 * that those outputs need. Kernel k[9][C], index row*3 + column.
 * in_c == 1 fans one channel out to C; in_c == C is depthwise. act applies
 * SiLU. Output rows are split across both cores (parallel_rows). C <= 128. */
void ref_conv3x3_s2(const float *k, const float *x, uint32_t i0, uint32_t T,
                    uint32_t F, uint32_t in_c, uint32_t C, uint32_t o0,
                    uint32_t on, float *out, int act);

/* 9-tap depthwise convolution along time, centred; taps outside [0, T) are
 * left out. out[t][c] = sum_j dw[j][c] * g[t + j - 4][c]. g, out are [T][d]. */
void ref_dwconv9(const float *g, const float *dw, uint32_t T, uint32_t d, float *out);

#ifdef __cplusplus
}
#endif
#endif /* REF_CONV_H */
