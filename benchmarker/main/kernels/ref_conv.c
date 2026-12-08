#include "ref_conv.h"

#include <string.h>

#include "parallel_rows.h"
#include "ref_math.h"

typedef struct {
    const float *k, *x;
    float       *out;
    uint32_t     i0, T, F, in_c, C, o0;
    int          act;       /* apply SiLU before storing */
} conv_ctx;

/* Output rows [r0, r1) of the chunk. Each output pixel's C channels are
 * summed in a local buffer and stored once. */
static void conv_part(void *vc, uint32_t r0, uint32_t r1)
{
    const conv_ctx *cc = (const conv_ctx *)vc;
    uint32_t        Fo = (cc->F + 1) / 2, C = cc->C, r, fo, c, a, b;
    float           acc[128];
    for (r = r0; r < r1; r++) {
        uint32_t to = cc->o0 + r;               /* global output row */
        for (fo = 0; fo < Fo; fo++) {
            memset(acc, 0, C * sizeof(float));
            for (a = 0; a < 3; a++) {
                long tt = 2 * (long)to + a - 1;         /* input row under tap a */
                if (tt < 0 || tt >= (long)cc->T)
                    continue;                           /* row padding */
                for (b = 0; b < 3; b++) {
                    long         ff = 2 * (long)fo + b - 1;
                    const float *xi, *kk = cc->k + (a * 3 + b) * C;
                    if (ff < 0 || ff >= (long)cc->F)
                        continue;                       /* column padding */
                    xi = cc->x + ((size_t)(tt - cc->i0) * cc->F + ff) * cc->in_c;
                    if (cc->in_c == 1) {                /* one channel fans out */
                        float xv = xi[0];
                        for (c = 0; c < C; c++)
                            acc[c] += xv * kk[c];
                    }
                    else {                            /* depthwise */
                        for (c = 0; c < C; c++)
                            acc[c] += xi[c] * kk[c];
                    }
                }
            }
            if (cc->act)
                for (c = 0; c < C; c++)
                    acc[c] = ref_siluf(acc[c]);
            memcpy(cc->out + ((size_t)r * Fo + fo) * C, acc, C * sizeof(float));
        }
    }
}

/* Packs the arguments and hands conv_part to parallel_rows, which splits the
 * rows between the two cores. */
void ref_conv3x3_s2(const float *k, const float *x, uint32_t i0, uint32_t T,
                   uint32_t F, uint32_t in_c, uint32_t C, uint32_t o0,
                   uint32_t on, float *out, int act)
{
    conv_ctx cc;
    cc.k = k; cc.x = x; cc.out = out; cc.i0 = i0; cc.T = T; cc.F = F;
    cc.in_c = in_c; cc.C = C; cc.o0 = o0; cc.act = act;
    parallel_rows(conv_part, &cc, on);       /* rows split across cores */
}

/* Every output (t, c) is the dot product of channel c's 9 weights with g[t-4 .. t+4][c],
 * skipping taps that fall outside [0, T). */
void ref_dwconv9(const float *g, const float *dw, uint32_t T, uint32_t d, float *out)
{
    uint32_t t, c, j;
    for (t = 0; t < T; t++)
        for (c = 0; c < d; c++) {
            float s = 0.0f;
            for (j = 0; j < 9; j++) {
                long tt = (long)t + (long)j - 4;        /* centred: taps t-4 .. t+4 */
                if (tt >= 0 && tt < (long)T)
                    s += dw[j * d + c] * g[(size_t)tt * d + c];
            }
            out[(size_t)t * d + c] = s;
        }
}
