#include "ref_norm.h"

#include <math.h>

#include "ref_math.h"

/* One sum of squares in single precision, one reciprocal, then a multiply
 * per element. */
void ref_rms_unit(const float *x, uint32_t n, float *out)
{
    float    sum = 0.0f, inverse_rms;
    uint32_t k;
    for (k = 0; k < n; k++)
        sum += x[k] * x[k];
    inverse_rms = 1.0f / sqrtf(sum / (float)n + REF_RMS_EPSILON);
    for (k = 0; k < n; k++)
        out[k] = x[k] * inverse_rms;
}

void ref_zc_norm(const float *x, uint32_t n, const uint16_t *scale, float *out)
{
    uint32_t k;
    ref_rms_unit(x, n, out);                    /* unit rms first */
    for (k = 0; k < n; k++)
        out[k] *= 1.0f + ref_f16(scale[k]);     /* zero-centred gain */
}
