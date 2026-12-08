/* parallel_rows.h - splits a kernel's output rows between the two cores. */
#ifndef PARALLEL_ROWS_H
#define PARALLEL_ROWS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Computes output rows [row_begin, row_end) of the kernel `context` describes. */
typedef void (*row_function)(void *context, uint32_t row_begin, uint32_t row_end);

/* Run function over rows [0, rows). By default everything runs on the
 * calling task. The harness (bench_cores.c) installs a splitter that gives
 * core 1 the upper half. */
extern void (*parallel_rows)(row_function function, void *context, uint32_t rows);

#ifdef __cplusplus
}
#endif
#endif /* PARALLEL_ROWS_H */
