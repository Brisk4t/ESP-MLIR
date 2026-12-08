/* pie_f32.h - float building blocks in pie_f32.S, shared by the PIE kernels.
 *
 * PIE has no float lanes: the arithmetic is the FPU's madd.s / add.s /
 * mul.s, one value at a time. What PIE adds is ee.ldf.128 / ee.stf.128,
 * four floats between memory and FPU registers per instruction, and the
 * zero-overhead loops keep accumulators in registers instead of memory.
 *
 * Every sum below runs in the same order, from the same start value, as the
 * plain C loop it replaces (and GCC contracts those loops to the same fused
 * madd.s), so results match the reference bit for bit.
 *
 * Unless noted, float vectors loaded or stored 4 at a time must be 16-byte
 * aligned, and byte steps between rows multiples of 16.
 */
#ifndef PIE_F32_H
#define PIE_F32_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* out[row][column] = initial + sum over term of
 *     scalar(row, term) * matrix[term][column]       (term ascending)
 * for columns in 8-wide tiles: scalar(row, term) is read at
 * scalars + row * scalar_row_step + term * scalar_step (bytes; any 4-byte
 * alignment), matrix row `term` at matrix + term * matrix_row_step, output
 * row `row` at output + row * output_row_step. The eight sums of a tile live
 * in FPU registers for the whole term loop. Field order is fixed: pie_f32.S
 * reads it at byte offsets. */
typedef struct {
    const float *scalars;
    int32_t      scalar_step, scalar_row_step;  /* bytes */
    const float *matrix;
    int32_t      matrix_row_step;               /* bytes */
    float       *output;
    int32_t      output_row_step;               /* bytes */
    uint32_t     terms, tiles, rows;            /* rows, tiles >= 1 */
    float        initial;
} pie_tiles8_params;

void pie_f32_tiles8(const pie_tiles8_params *params);

/* dots[key] = sum over i < 4 * quads of query[i] * keys[key * key_step + i]
 * (bytes; i ascending), four keys at a time with one sum each. dots needs
 * only 4-byte alignment. */
void pie_f32_dots(const float *query, const float *keys, int32_t key_step, uint32_t key_count,
                  uint32_t quads, float *dots);

/* output[i] = a[i] * b[i] for i < 4 * quads. */
void pie_f32_mul(const float *a, const float *b, float *output, uint32_t quads);

/* output[i] = input[i] * *scale for i < 4 * quads. */
void pie_f32_scale(const float *input, const float *scale, float *output, uint32_t quads);

/* Walsh-Hadamard butterflies (as ref_fwht): pie_fwht_first2 does the len 1
 * and len 2 stages inside each of `quads` groups of four; pie_fwht_stage
 * one stage of half-width `half_bytes` (>= 16) over `blocks` blocks of
 * 2 * half_bytes. */
void pie_fwht_first2(float *x, uint32_t quads);
void pie_fwht_stage(float *x, uint32_t half_bytes, uint32_t blocks);

/* Convenience: fill a pie_tiles8_params and run it. */
static inline void pie_tiles8(const float *scalars, int32_t scalar_step, int32_t scalar_row_step,
                              const float *matrix, int32_t matrix_row_step, float *output,
                              int32_t output_row_step, uint32_t terms, uint32_t tiles,
                              uint32_t rows, float initial)
{
    pie_tiles8_params params;
    params.scalars         = scalars;
    params.scalar_step     = scalar_step;
    params.scalar_row_step = scalar_row_step;
    params.matrix          = matrix;
    params.matrix_row_step = matrix_row_step;
    params.output          = output;
    params.output_row_step = output_row_step;
    params.terms           = terms;
    params.tiles           = tiles;
    params.rows            = rows;
    params.initial         = initial;
    pie_f32_tiles8(&params);
}

#define PIE_MISALIGNED16(pointer) (((uintptr_t)(pointer)) & 15)

/* Calls the PIE kernels handed to the reference for a shape or alignment
 * they cannot take, so a PIE timing that is really the reference's can be
 * told apart in a debugger. */
extern uint32_t pie_kernel_fallback_calls;
#define PIE_COUNT_FALLBACK() __atomic_fetch_add(&pie_kernel_fallback_calls, 1, __ATOMIC_RELAXED)

#ifdef __cplusplus
}
#endif
#endif /* PIE_F32_H */
