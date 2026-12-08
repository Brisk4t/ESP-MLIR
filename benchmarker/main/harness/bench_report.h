/* bench_report.h - console output: a table per case, CSV lines for scripts,
 * and a summary at the end. Lines starting "BENCH ", "META ", "RUN " and
 * "CSV," are the protocol kernel_bench.py reads; keep them stable. */
#ifndef BENCH_REPORT_H
#define BENCH_REPORT_H

#include <stdint.h>

#include "bench.h"

#ifdef __cplusplus
extern "C" {
#endif

void bench_report_ready(void);
void bench_report_header(uint32_t n_cases, uint32_t n_pie, uint32_t n_mlir, const char *filter);
void bench_report_begin(uint32_t k, uint32_t n_cases, const bench_case *bc);
void bench_report_case(const bench_case *bc, const bench_result res[IMPL_N]);
void bench_report_summary(void);

#ifdef __cplusplus
}
#endif
#endif /* BENCH_REPORT_H */
