#include "ref_kron.h"

#include <stdint.h>
#include <string.h>

/* Kronecker mix out = a^T Z b, Z = z as 16x32, in two steps:
 * tmp = Z @ b (16x32 @ 32x32), then out = a^T @ tmp (16x16 transposed @ 16x32).
 * Both inner loops run along contiguous rows (axpy form). */
void ref_kron(const float *z, const float *a, const float *b, float *out)
{
    float    tmp[16 * 32];
    uint32_t i, j, k, l;
    for (i = 0; i < 16; i++) {                  /* tmp = Z @ b, axpy over b's rows */
        float *t = tmp + i * 32;
        memset(t, 0, 32 * sizeof(float));
        for (j = 0; j < 32; j++) {
            float        zz = z[i * 32 + j];
            const float *bj = b + j * 32;
            for (l = 0; l < 32; l++)
                t[l] += zz * bj[l];
        }
    }
    for (k = 0; k < 16; k++) {                  /* out = a^T @ tmp, axpy over tmp's rows */
        float *o = out + k * 32;
        memset(o, 0, 32 * sizeof(float));
        for (i = 0; i < 16; i++) {
            float        aa = a[i * 16 + k];    /* a read down a column: the transpose */
            const float *ti = tmp + i * 32;
            for (l = 0; l < 32; l++)
                o[l] += aa * ti[l];
        }
    }
}
