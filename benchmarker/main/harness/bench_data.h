/* bench_data.h - deterministic test data: random fills, fp16, and
 * synthetic quantised weights. */
#ifndef BENCH_DATA_H
#define BENCH_DATA_H

#include <stddef.h>
#include <stdint.h>

#include "bench.h"
#include "ref_quant.h"

#ifdef __cplusplus
extern "C" {
#endif

/* xorshift32; *s must be non-zero. */
uint32_t bench_rand(uint32_t *s);
float    bench_randf(uint32_t *s);          /* [0, 1) */

uint16_t bench_f16(float f);                /* float -> IEEE half, nearest */

void     bench_data_fill(void *p, bench_dtype dt, size_t n, bench_fill fill, uint32_t *seed);

/* Make a random weight tensor [rows][columns] at 2 or 4 bits per weight.
 * Memory comes from bench_alloc. Returns 0, or -1 if it ran out. */
int      bench_q8_make(bench_run *r, uint32_t rows, uint32_t columns, uint32_t bits,
                       bench_mem mem, q8_tensor *tensor);

#ifdef __cplusplus
}
#endif
#endif /* BENCH_DATA_H */
