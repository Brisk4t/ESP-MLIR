/* pie_kron.c - PIE version of the kernel in kernels/ref_kron.c.
 *
 * The reference's two small matmuls are in axpy form, out[l] += s * row[l],
 * so every multiply-add loads and stores its accumulator. pie_f32_tiles8
 * keeps eight outputs in FPU registers for the whole sum and loads the
 * matrix four floats at a time; each output still sums its terms in the
 * reference's order, from the same start value.
 */
#include "pie_kron.h"

#include "pie_f32.h"

#define ROW_BYTES 128       /* a row of the 16x32 view, or of b: 32 floats */

void pie_kron(const float *z, const float *a, const float *b, float *out)
{
    float partial[16 * 32] __attribute__((aligned(16)));
    if (PIE_MISALIGNED16(b) || PIE_MISALIGNED16(out)) {
        PIE_COUNT_FALLBACK();
        ref_kron(z, a, b, out);
        return;
    }
    /* partial[i][l] = sum_j z[i][j] * b[j][l] */
    pie_tiles8(z, 4, ROW_BYTES, b, ROW_BYTES, partial, ROW_BYTES, 32, 4, 16, 0.0f);
    /* out[k][l] = sum_i a[i][k] * partial[i][l]: a read down column k */
    pie_tiles8(a, 16 * 4, 4, partial, ROW_BYTES, out, ROW_BYTES, 16, 4, 16, 0.0f);
}
