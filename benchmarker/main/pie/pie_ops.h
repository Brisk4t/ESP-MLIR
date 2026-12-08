/* pie_ops.h - shared by the pie_<group>.h headers.
 *
 * pie/ mirrors kernels/: pie_<group>.c holds the PIE versions of the kernels
 * in kernels/ref_<group>.c. The PIE version of ref_op is pie_op, with exactly the reference's
 * type: pie_<group>.h declares it via __typeof__, so a signature that differs
 * is a compile error, not a silent mismatch.
 *
 * The benchmark picks a kernel up by name. One you have not defined is
 * reported UNIMPLEMENTED (cases/case_util.h references them weakly).
 *
 * Inputs and outputs are 16-byte aligned, so ee.vld.128 / ee.vst.128 work on
 * them directly; scalars and sizes are as the reference's header documents.
 * Row-parallel kernels may split work with parallel_rows (parallel_rows.h);
 * the benchmark times them with the second core enabled.
 */
#ifndef PIE_OPS_H
#define PIE_OPS_H

#include "ref_ops.h"

#define PIE_DECLARE(op) extern __typeof__(ref_##op) pie_##op;

#endif /* PIE_OPS_H */
