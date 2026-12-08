/* bench_mem.h - placed allocations and per-call memory measurement. */
#ifndef BENCH_MEM_H
#define BENCH_MEM_H

#include <stddef.h>

#include "bench.h"

#ifdef __cplusplus
extern "C" {
#endif

/* 16-byte aligned (PIE vector loads need it) in internal SRAM or PSRAM.
 * No fallback to the other heap: a misplaced buffer would skew timings. */
void *bench_mem_alloc(size_t bytes, bench_mem mem);
void  bench_mem_free(void *p);

/* Run fn(arg) once on a freshly created task and report the stack it used
 * (minus an empty call's) and the heap it allocated. Blocks until done. */
void  bench_mem_measure(void (*fn)(void *), void *arg, bench_memstat *out);

#ifdef __cplusplus
}
#endif
#endif /* BENCH_MEM_H */
