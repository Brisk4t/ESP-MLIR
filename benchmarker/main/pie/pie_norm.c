/* pie_norm.c - PIE versions of the kernels in kernels/ref_norm.c.
 *
 * Both norms are a sum of squares, then one or two elementwise multiplies.
 * The sum stays one C chain, in order, so it rounds as the reference does;
 * the multiplies go four floats at a time (pie_f32_scale / pie_f32_mul).
 *
 * pie_zc_norm also keeps each core's last (1 + scale) vector: callers
 * normalise many rows with the same fp16 scales, and converting them per
 * element is most of the reference's cost. The cache is
 * keyed on the scale pointer, so it assumes a pointer's fp16 values do not
 * change (constant weights), and one caller per core.
 *
 * Shapes the vector code cannot take fall back to the reference.
 */
#include "pie_norm.h"

#include <math.h>

#include "pie_f32.h"
#include "ref_math.h"

#ifdef ESP_PLATFORM
#include "esp_cpu.h"
#define CURRENT_CORE() ((uint32_t)esp_cpu_get_core_id() & 1)
#else
#define CURRENT_CORE() 0u
#endif

#define MAX_GAINS 512

typedef struct {
    float           gains[MAX_GAINS] __attribute__((aligned(16)));
    const uint16_t *scale;              /* the tensor `gains` was made from */
    uint32_t        n;
} gain_cache;

static gain_cache s_gain_cache[2];      /* one per core */

/* 1 / rms(x), as ref_rms_unit: one sum, in order. */
static float inverse_rms(const float *x, uint32_t n)
{
    float    sum = 0.0f;
    uint32_t index;
    for (index = 0; index < n; index++)
        sum += x[index] * x[index];
    return 1.0f / sqrtf(sum / (float)n + REF_RMS_EPSILON);
}

void pie_rms_unit(const float *x, uint32_t n, float *out)
{
    float scale;
    if (n == 0 || n % 4 || PIE_MISALIGNED16(x) || PIE_MISALIGNED16(out)) {
        PIE_COUNT_FALLBACK();
        ref_rms_unit(x, n, out);
        return;
    }
    scale = inverse_rms(x, n);
    pie_f32_scale(x, &scale, out, n / 4);
}

void pie_zc_norm(const float *x, uint32_t n, const uint16_t *scale, float *out)
{
    gain_cache *cache = &s_gain_cache[CURRENT_CORE()];
    float       unit_scale;
    uint32_t    index;
    if (n == 0 || n % 4 || n > MAX_GAINS || PIE_MISALIGNED16(x) || PIE_MISALIGNED16(out)) {
        PIE_COUNT_FALLBACK();
        ref_zc_norm(x, n, scale, out);
        return;
    }
    if (cache->scale != scale || cache->n != n) {
        for (index = 0; index < n; index++)
            cache->gains[index] = 1.0f + ref_f16(scale[index]);
        cache->scale = scale;
        cache->n     = n;
    }
    unit_scale = inverse_rms(x, n);
    pie_f32_scale(x, &unit_scale, out, n / 4);      /* out = x * r */
    pie_f32_mul(out, cache->gains, out, n / 4);     /* out *= 1 + scale */
}
