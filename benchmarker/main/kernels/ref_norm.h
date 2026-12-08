/* ref_norm.h - RMS normalisations. */
#ifndef REF_NORM_H
#define REF_NORM_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* out = x / rms(x), rms = sqrt(mean(x^2) + 1e-6). */
void ref_rms_unit(const float *x, uint32_t n, float *out);

/* RMSNorm with a zero-centred gain: out = (1 + scale) * x / rms(x). scale is
 * fp16, one per element. */
void ref_zc_norm(const float *x, uint32_t n, const uint16_t *scale, float *out);

#ifdef __cplusplus
}
#endif
#endif /* REF_NORM_H */
