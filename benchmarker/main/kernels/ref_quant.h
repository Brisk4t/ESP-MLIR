/* ref_quant.h - an int8 matrix multiply against 2- or 4-bit weights.
 *
 * Weights are stored as codebook indices in groups of 128, each group with
 * one fp16 norm, and in a rotated basis. The logical weights of a group are
 *
 *     w = (codebook[index] * norm) @ H,     H = Walsh-Hadamard(128) / sqrt(128)
 *
 * H is symmetric and orthonormal, so instead of rotating the weights back,
 * the input is rotated once (ref_fwht) and dotted with the stored levels:
 *
 *     <w, x> = <codebook[index] * norm, H @ x>
 *
 * ref_q8_prepare rotates a batch of input rows and quantises it to int8;
 * ref_q8_gemm decodes each weight row to int8 levels and takes one exact
 * integer dot per group. Everything here is plain C.
 */
#ifndef REF_QUANT_H
#define REF_QUANT_H

#include <stdint.h>

/* Puts a hot loop in IRAM, so it isn't fetched through the instruction cache
 * from flash. Definitions only: on a prototype too, GCC emits conflicting
 * section names. */
#ifdef ESP_PLATFORM
#include "esp_attr.h"
#define HOT_CODE IRAM_ATTR
#else
#define HOT_CODE
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define Q8_GROUP       128      /* weights per group */
#define Q8_MAX_GROUPS  16       /* groups per row: columns <= 2048 */

/* Quantised weights [rows][columns]. */
typedef struct {
    uint32_t        rows, columns;
    uint32_t        bits;       /* per weight: 2 or 4 */
    const float    *codebook;   /* 1 << bits levels */
    const uint8_t  *packed;     /* indices, LSB first, [rows][q8_row_bytes] */
    const uint16_t *norms;      /* fp16, [rows][groups] */
} q8_tensor;

/* A batch of input rows, rotated and quantised to int8. */
typedef struct {
    int8_t  *values;            /* [frames][padded_columns], 16-byte aligned */
    float   *scales;            /* [frames][groups]: int8 -> float */
    uint32_t frames, padded_columns;
    void    *memory;            /* what q8_batch_free frees */
} q8_batch;

/* Columns rounded up to whole groups. */
static inline uint32_t q8_padded_columns(const q8_tensor *tensor)
{
    return (tensor->columns + Q8_GROUP - 1) / Q8_GROUP * Q8_GROUP;
}

/* Bytes of packed indices per weight row. */
static inline uint32_t q8_row_bytes(const q8_tensor *tensor)
{
    return q8_padded_columns(tensor) * tensor->bits / 8;
}

/* Walsh-Hadamard transform in place, not normalised. n is a power of two. */
void ref_fwht(float *x, uint32_t n);

/* dots[row][group] = sum over j < 128 of
 *     activation[group][j] * weights[row][group][j]
 * One input row against a block of decoded weight rows. */
void ref_q8_block_dots(const int8_t *activation, const int8_t *weights, uint32_t rows,
                       uint32_t groups, int32_t *dots);

/* Fill `batch` from input[frames][columns] for tensors as wide as `tensor`.
 * Returns 0, or -1 if memory ran out. */
int  ref_q8_prepare(const q8_tensor *tensor, const float *input, uint32_t frames,
                    q8_batch *batch);

/* Get a batch's memory and set its pointers; 0, or -1 if memory ran out. */
int  q8_batch_allocate(const q8_tensor *tensor, uint32_t frames, q8_batch *batch);
void q8_batch_free(q8_batch *batch);

/* output[frame][row] = <weight row, input row of that frame>. Weight rows are
 * split across both cores (parallel_rows). */
void ref_q8_gemm(const q8_tensor *tensor, const q8_batch *batch, float *output);

#ifdef __cplusplus
}
#endif
#endif /* REF_QUANT_H */
