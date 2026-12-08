/* ref_act.h - activation kernels.
 *
 *   sigmoid(x) = 1 / (1 + e^-x), squashes to (0, 1): a soft on/off gate
 *   SiLU(x)    = x * sigmoid(x), a smooth ReLU
 */
#ifndef REF_ACT_H
#define REF_ACT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* x[i] = SiLU(x[i]), in place. */
void ref_silu_inplace(float *x, size_t n);

/* o[i] *= sigmoid(g[i]). */
void ref_gate_sigmoid(float *o, const float *g, size_t n);

/* GLU (gated linear unit): each row of in is two halves, values and gates.
 * out[t][c] = in[t][c] * sigmoid(in[t][d + c]); in is [T][2d], out [T][d]. */
void ref_glu(const float *in, uint32_t T, uint32_t d, float *out);

#ifdef __cplusplus
}
#endif
#endif /* REF_ACT_H */
