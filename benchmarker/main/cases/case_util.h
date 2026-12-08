/* case_util.h - shared by the case files only. */
#ifndef CASE_UTIL_H
#define CASE_UTIL_H

#include "bench.h"
#include "bench_data.h"
#include "ref_ops.h"
#include "shapes.h"

/* Declare every pie_ kernel weak: one you have not written links as NULL,
 * so the case's .pie is NULL and it reports UNIMPLEMENTED. Only here - your
 * own definitions stay strong. */
#define PIE_WEAK(op) extern __typeof__(ref_##op) pie_##op __attribute__((weak));
REF_OP_LIST(PIE_WEAK)
#undef PIE_WEAK

/* The kernel to call: ref_op or pie_op. Both have ref_op's type, so the
 * adapter's call is type-checked for either. Never NULL when called (the
 * runner skips IMPL_PIE without a symbol). A case with an MLIR kernel
 * handles IMPL_MLIR before reaching PICK. */
#define PICK(op, impl) ((impl) == IMPL_PIE ? pie_##op : ref_##op)

/* .pie initialiser for a case of kernel ref_op. */
#define PIE(op)        .pie = (const void *)pie_##op

/* .mlir initialiser: the generated kernel for the case's shape, from
 * mlir/mlir_kernels.h. Its own signature, so the case's run adapter calls it
 * by name for IMPL_MLIR (PICK only chooses between ref and pie). */
#define MLIR(kernel)   .mlir = (const void *)kernel

#define BUFS(a)        .bufs = (a), .n_bufs = (uint32_t)(sizeof(a) / sizeof((a)[0]))
#define BUF(r, i, T)   ((T *)(r)->buf[i])
#define LEN(r, i)      ((r)->len[i])
#define N_CASES(a)     ((uint32_t)(sizeof(a) / sizeof((a)[0])))
#define STR_(x)        #x
#define STR(x)         STR_(x)

/* Tolerances on max|pie - ref| / max|ref|. A PIE kernel may reorder sums
 * (vector lanes), use its own exp, or round int8 differently; these allow
 * that much and no more. Tighten per case if you want bit-exactness. */
#define TOL_EXACT  0.0f     /* integer outputs */
#define TOL_F32    1e-5f    /* elementwise float */
#define TOL_ACC    1e-4f    /* reductions: reordered float sums */
#define TOL_APPROX 1e-3f    /* exp / log / trig inside */
#define TOL_Q8     1e-2f    /* int8 quantised paths: +-1 level */

#endif /* CASE_UTIL_H */
