/* pie_act.c - PIE versions of the kernels in kernels/ref_act.c.
 *
 * All three run on the sigmoid kernels compiler/ generates
 * (lib/Kernels/Silu.cpp): ee_silu and ee_sigmoid_gate, each one element's
 * divide overlapping the next one's exp on the scalar FPU, bit-identical to
 * ref_siluf / ref_sigmoidf. They take any alignment, so there is no fallback.
 */
#include "pie_act.h"

#include <string.h>

#include "mlir_kernels.h"

/* x = x * sigmoid(x), in place. */
void pie_silu_inplace(float *x, size_t n)
{
    if (n)
        ee_silu(x, (uint32_t)n);
}

/* o *= sigmoid(g). */
void pie_gate_sigmoid(float *o, const float *g, size_t n)
{
    if (n)
        ee_sigmoid_gate(o, g, (uint32_t)n);
}

/* Per row, the first d values times sigmoid of the second d: copy the first
 * half to the output row, then gate it in place (the same multiply as
 * ref_glu's, on the same operands). */
void pie_glu(const float *in, uint32_t T, uint32_t d, float *out)
{
    uint32_t t;
    if (!d)
        return;
    for (t = 0; t < T; t++) {
        float       *row = out + (size_t)t * d;
        const float *first_half = in + (size_t)t * 2 * d;
        memcpy(row, first_half, (size_t)d * sizeof(float));
        ee_sigmoid_gate(row, first_half + d, d);
    }
}
