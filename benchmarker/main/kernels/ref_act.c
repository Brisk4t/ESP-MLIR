#include "ref_act.h"

#include "ref_math.h"

/* x = x * sigmoid(x) over n elements, in place. */
void ref_silu_inplace(float *x, size_t n)
{
    size_t k;
    for (k = 0; k < n; k++)
        x[k] = ref_siluf(x[k]);
}

/* o *= sigmoid(g), elementwise. */
void ref_gate_sigmoid(float *o, const float *g, size_t n)
{
    size_t t;
    for (t = 0; t < n; t++)
        o[t] *= ref_sigmoidf(g[t]);
}

/* Per row, the first d values times sigmoid of the second
 * d values, [T][2d] -> [T][d]. */
void ref_glu(const float *in, uint32_t T, uint32_t d, float *out)
{
    uint32_t t, c;
    for (t = 0; t < T; t++)
        for (c = 0; c < d; c++)                 /* first half gated by the second */
            out[(size_t)t * d + c] = in[(size_t)t * 2 * d + c] *
                                     ref_sigmoidf(in[(size_t)t * 2 * d + d + c]);
}
