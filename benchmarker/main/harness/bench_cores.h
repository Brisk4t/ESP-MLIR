/* bench_cores.h - the second-core row splitter behind parallel_rows,
 * switchable at run time. */
#ifndef BENCH_CORES_H
#define BENCH_CORES_H

#ifdef __cplusplus
extern "C" {
#endif

/* Start the worker on core 1. Leaves the serial splitter in place. */
void bench_cores_init(void);

/* 1: split rows across both cores. 0: the default, everything on the calling task. */
void bench_cores_dual(int on);
int  bench_cores_is_dual(void);

#ifdef __cplusplus
}
#endif
#endif /* BENCH_CORES_H */
