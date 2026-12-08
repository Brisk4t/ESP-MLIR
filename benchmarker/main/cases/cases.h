/* cases.h - the benchmark's suites, one per kernel family. */
#ifndef CASES_H
#define CASES_H

#include "bench.h"

extern const bench_suite bench_suite_conv;      /* convolutions */
extern const bench_suite bench_suite_act;       /* SiLU, sigmoid gate, GLU */
extern const bench_suite bench_suite_norm;      /* RMS norms */
extern const bench_suite bench_suite_attn;      /* attention cores */
extern const bench_suite bench_suite_linear;    /* quantised and Kronecker matmuls */

#endif /* CASES_H */
