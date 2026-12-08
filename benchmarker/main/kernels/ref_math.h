/* ref_math.h - scalar helpers shared by the reference kernels. */
#ifndef REF_MATH_H
#define REF_MATH_H

#include <math.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define REF_RMS_EPSILON 1e-6f

/* fp16 -> float for subnormals, zero, inf and NaN (ref_math.c). */
float ref_f16_slow(uint16_t half);

/* fp16 -> float: inline for normal numbers, ref_f16_slow for the rest. */
static inline float ref_f16(uint16_t half)
{
    uint32_t exponent = (half >> 10) & 0x1Fu;
    uint32_t bits;
    float    value;

    if (exponent == 0u || exponent == 0x1Fu)
        return ref_f16_slow(half);

    bits = ((uint32_t)(half & 0x8000u) << 16) | ((exponent + (127u - 15u)) << 23) |
           ((uint32_t)(half & 0x3FFu) << 13);
    memcpy(&value, &bits, 4);
    return value;
}

/* exp(x), faster than libm's software routine. Range-reduce to 2^k * 2^f with
 * f in [-0.5, 0.5], evaluate 2^f with a degree-5 polynomial, and build 2^k
 * from its exponent bits. The generated sigmoid kernels compute exactly this
 * (compiler/lib/Kernels/Silu.cpp), so change both together. */
static inline float ref_expf(float x)
{
    float    z, f, p;
    int      k;
    uint32_t bits;
    float    scale;

    if (x > 88.0f)
        return 3.4028235e38f;
    if (x < -88.0f)
        return 0.0f;

    z = x * 1.44269504f;               /* x / ln 2 */
    k = (int)(z + (z >= 0.0f ? 0.5f : -0.5f));
    f = z - (float)k;

    p = 0.0013333f;
    p = p * f + 0.0096181f;
    p = p * f + 0.0555041f;
    p = p * f + 0.2402265f;
    p = p * f + 0.6931472f;
    p = p * f + 1.0f;

    bits = (uint32_t)(k + 127) << 23;  /* 2^k */
    memcpy(&scale, &bits, 4);
    return p * scale;
}

/* sigmoid(x) = 1 / (1 + e^-x), written two ways so the exp never
 * overflows: e^-x for x >= 0, e^x / (1 + e^x) for x < 0. */
static inline float ref_sigmoidf(float x)
{
    if (x >= 0.0f)
        return 1.0f / (1.0f + ref_expf(-x));    /* exp(-x) <= 1: no overflow */
    {
        float e = ref_expf(x);                  /* x < 0: exp(x) < 1 */
        return e / (1.0f + e);
    }
}

/* SiLU(x) = x * sigmoid(x). */
static inline float ref_siluf(float x) { return x * ref_sigmoidf(x); }

/* Softmax in place: subtract the max (so exp can't overflow), exponentiate
 * and sum, then divide each element by the sum. */
static inline void ref_softmax(float *x, uint32_t n)
{
    float    m = -3.4e38f, s = 0.0f;
    uint32_t k;
    for (k = 0; k < n; k++)                     /* max, for a stable exp */
        if (x[k] > m)
            m = x[k];
    for (k = 0; k < n; k++) {                   /* exponentiate and sum */
        x[k] = ref_expf(x[k] - m);
        s += x[k];
    }
    for (k = 0; k < n; k++)                     /* normalise */
        x[k] /= s;
}

#ifdef __cplusplus
}
#endif
#endif /* REF_MATH_H */
