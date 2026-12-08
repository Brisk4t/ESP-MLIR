/* ref_kron.h - Kronecker-product matrix multiply. */
#ifndef REF_KRON_H
#define REF_KRON_H

#ifdef __cplusplus
extern "C" {
#endif

/* out[16x32] = a[16x16]^T @ z[16x32] @ b[32x32]: a 512-vector, viewed as a
 * 16x32 matrix, times the 512x512 matrix a (x) b, as two small matmuls. */
void ref_kron(const float *z, const float *a, const float *b, float *out);

#ifdef __cplusplus
}
#endif
#endif /* REF_KRON_H */
