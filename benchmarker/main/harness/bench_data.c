#include "bench_data.h"

#include <string.h>

#define CB_SCALE 0.08838834764831845f   /* codebooks are stored pre-scaled by 1/sqrt(128) */

/* Lloyd-Max levels for N(0, 1), at 2 and 4 bits. */
static const float s_codebook2[4] = {
    -1.5104f * CB_SCALE, -0.4528f * CB_SCALE, 0.4528f * CB_SCALE, 1.5104f * CB_SCALE,
};
static const float s_codebook4[16] = {
    -2.7326f * CB_SCALE, -2.0690f * CB_SCALE, -1.6181f * CB_SCALE, -1.2562f * CB_SCALE,
    -0.9424f * CB_SCALE, -0.6568f * CB_SCALE, -0.3881f * CB_SCALE, -0.1284f * CB_SCALE,
     0.1284f * CB_SCALE,  0.3881f * CB_SCALE,  0.6568f * CB_SCALE,  0.9424f * CB_SCALE,
     1.2562f * CB_SCALE,  1.6181f * CB_SCALE,  2.0690f * CB_SCALE,  2.7326f * CB_SCALE,
};

/* xorshift32: next pseudo-random number from state *s. */
uint32_t bench_rand(uint32_t *s)
{
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return *s = x;
}

/* Pseudo-random float in [0, 1) from the top 24 bits of bench_rand. */
float bench_randf(uint32_t *s)
{
    return (float)(bench_rand(s) >> 8) * (1.0f / 16777216.0f);    /* top 24 bits */
}

/* float -> fp16, rounded to nearest. Too small flushes to signed zero,
 * too large to infinity; subnormals are not produced. */
uint16_t bench_f16(float f)
{
    uint32_t b, sign, m;
    int32_t  e;

    memcpy(&b, &f, 4);
    sign = (b >> 16) & 0x8000u;
    e    = (int32_t)((b >> 23) & 0xFFu) - 127 + 15;     /* rebias the exponent */
    m    = b & 0x7FFFFFu;
    if (e <= 0)
        return (uint16_t)sign;                          /* too small: signed zero */
    if (e >= 31)
        return (uint16_t)(sign | 0x7C00u);              /* too large: infinity */
    m += 0x1000u;                                       /* round to nearest */
    if (m & 0x800000u) {                                /* mantissa carried out */
        m = 0;
        if (++e >= 31)
            return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)e << 10) | (m >> 13));
}

/* One random value in the range a fill kind asks for. */
static float fill_value(bench_fill fill, uint32_t *s)
{
    switch (fill) {
    case BF_SIGNED: return 2.0f * bench_randf(s) - 1.0f;
    case BF_UNIT:   return bench_randf(s);
    case BF_SMALL:  return 0.2f * (2.0f * bench_randf(s) - 1.0f);
    default:        return 0.0f;
    }
}

/* Fill n elements of a buffer: zeros, random bytes for integer types (and
 * BF_BITS), or random floats in the fill's range, stored as float or fp16. */
void bench_data_fill(void *p, bench_dtype dt, size_t n, bench_fill fill, uint32_t *seed)
{
    size_t i;

    if (fill == BF_ZERO) {
        memset(p, 0, n * bench_dtype_size(dt));
        return;
    }
    if (fill == BF_BITS || (dt != BT_F32 && dt != BT_F16)) {   /* integers: random bits */
        uint8_t *b = (uint8_t *)p;
        for (i = 0; i < n * bench_dtype_size(dt); i++)
            b[i] = (uint8_t)bench_rand(seed);
        return;
    }
    for (i = 0; i < n; i++) {
        float v = fill_value(fill, seed);
        if (dt == BT_F32)
            ((float *)p)[i] = v;
        else
            ((uint16_t *)p)[i] = bench_f16(v);
    }
}

/* Random packed indices, then one fp16 norm per group, in one allocation. */
int bench_q8_make(bench_run *r, uint32_t rows, uint32_t columns, uint32_t bits, bench_mem mem,
                  q8_tensor *tensor)
{
    uint32_t  groups, index;
    size_t    packed_bytes;
    uint8_t  *packed;
    uint16_t *norms;

    tensor->rows     = rows;
    tensor->columns  = columns;
    tensor->bits     = bits;
    tensor->codebook = bits == 2 ? s_codebook2 : s_codebook4;
    groups           = q8_padded_columns(tensor) / Q8_GROUP;
    packed_bytes     = (size_t)rows * q8_row_bytes(tensor); /* a multiple of 32 */

    packed = (uint8_t *)bench_alloc(r, packed_bytes + (size_t)rows * groups * sizeof(uint16_t),
                                    mem);
    if (!packed)
        return -1;
    bench_data_fill(packed, BT_U8, packed_bytes, BF_BITS, &r->seed);
    norms = (uint16_t *)(void *)(packed + packed_bytes);
    for (index = 0; index < rows * groups; index++)
        norms[index] = bench_f16(0.5f + bench_randf(&r->seed));
    tensor->packed = packed;
    tensor->norms  = norms;
    return 0;
}
