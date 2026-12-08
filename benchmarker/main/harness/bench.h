/* bench.h - the benchmark's case description and runner.
 *
 * A case is one kernel at one shape. It declares its buffers (bench_buf_spec)
 * and a `run` adapter that calls the reference kernel, its hand-written pie_
 * twin, or the kernel the MLIR compiler generated for that shape (compiler/,
 * see main/mlir/) with them. For each case the runner:
 *
 *   1. allocates and fills the buffers deterministically (16-byte aligned,
 *      in internal SRAM or PSRAM as the case asks),
 *   2. runs the reference once and keeps its outputs as the golden copy,
 *   3. runs the PIE and MLIR kernels (those linked) and compares their
 *      outputs,
 *   4. measures each implementation's stack and heap use in a fresh task,
 *   5. times each implementation over repeated calls.
 *
 * In/out buffers are restored from a pristine copy before every call, outside
 * the timed region, so in-place kernels see the same input each time.
 */
#ifndef BENCH_H
#define BENCH_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BENCH_MAX_BUFS 16   /* buffers per case */
#define BENCH_MAX_OUTS 8    /* extra outputs a collect hook may register */
#define BENCH_MAX_OWN  8    /* extra raw allocations per case */

typedef enum { BT_F32, BT_F16, BT_U16, BT_I8, BT_U8, BT_I32, BT_U32 } bench_dtype;

/* Where a buffer lives: internal SRAM or PSRAM. */
typedef enum { BM_INT, BM_EXT } bench_mem;

/* Initial contents. F16 buffers get the fp16 encoding of the float value. */
typedef enum {
    BF_ZERO,        /* 0 */
    BF_SIGNED,      /* uniform [-1, 1): activations */
    BF_UNIT,        /* uniform [0, 1) */
    BF_SMALL,       /* uniform [-0.2, 0.2): weights, norm scales */
    BF_BITS,        /* random bit patterns (integers, packed indices) */
} bench_fill;

typedef enum {
    BR_IN,          /* read only */
    BR_OUT,         /* written; compared; poisoned before the correctness runs */
    BR_INOUT,       /* updated in place; compared; restored before every call */
    BR_SCRATCH,     /* working space; neither compared nor restored */
} bench_role;

/* The C reference, the hand-written pie_ kernel, the MLIR-generated kernel. */
typedef enum { IMPL_REF, IMPL_PIE, IMPL_MLIR, IMPL_N } bench_impl;

typedef enum {
    ST_OK,          /* reference ran */
    ST_PASS,        /* PIE / MLIR output within tolerance of the reference */
    ST_FAIL,        /* PIE / MLIR output differs */
    ST_UNIMPL,      /* no pie_ / generated kernel linked */
    ST_SETUP_FAIL,  /* the case could not allocate its buffers */
} bench_status;

typedef struct {
    bench_dtype dt;
    size_t      n;          /* elements */
    bench_mem   mem;
    bench_fill  fill;
    bench_role  role;
} bench_buf_spec;

typedef struct {
    const void *p;
    size_t      n;
    bench_dtype dt;
} bench_view;

typedef struct bench_run  bench_run;
typedef struct bench_case bench_case;

struct bench_case {
    const char *group;      /* kernel family, e.g. "attn" */
    const char *name;       /* reference kernel name */
    const char *shape;      /* human-readable shape (no commas: it goes into CSV) */
    /* Call the reference (IMPL_REF), the pie_ kernel (IMPL_PIE) or the
     * MLIR-generated kernel (IMPL_MLIR). Timed. Only called with an impl
     * whose pointer below is set. */
    void      (*run)(bench_run *r, bench_impl impl);
    const void *pie;        /* address of the pie_ symbol; NULL = unimplemented */
    const void *mlir;       /* address of the generated kernel; NULL = none */
    const bench_buf_spec *bufs;
    uint32_t    n_bufs;
    /* Optional hooks, all untimed. init: after the spec buffers exist, for
     * custom data and private state (return non-zero on failure). reset:
     * before every call, after in/out buffers are restored. collect: after a
     * correctness run, to register outputs not in the spec (bench_out_add).
     * fini: before buffers are freed; must cope with a failed init. */
    int       (*init)(bench_run *r);
    void      (*reset)(bench_run *r);
    void      (*collect)(bench_run *r);
    void      (*fini)(bench_run *r);
    const void *arg;        /* case parameters, for shared adapters */
    float       tol;        /* max |pie - ref| / max |ref| to pass (same for mlir) */
};

struct bench_run {
    const bench_case *bc;
    uint32_t          n_buf;
    void             *buf[BENCH_MAX_BUFS];
    void             *orig[BENCH_MAX_BUFS];     /* pristine copy of BR_INOUT buffers */
    size_t            len[BENCH_MAX_BUFS];      /* elements */
    bench_dtype       dt[BENCH_MAX_BUFS];
    bench_role        role[BENCH_MAX_BUFS];
    uint32_t          n_own;
    void             *own[BENCH_MAX_OWN];
    uint32_t          n_out;
    bench_view        out[BENCH_MAX_OUTS];
    size_t            io_bytes;                 /* everything the kernel reads or writes */
    uint32_t          seed;                     /* data RNG state */
    void             *user;                     /* case-private state (bench_user) */
};

typedef struct {
    uint32_t iters;
    uint64_t cyc_min, cyc_med;
    float    us_min, us_med;
} bench_time;

typedef struct {
    int32_t stack;          /* bytes of stack the call used (above an empty call) */
    int32_t heap_int;       /* peak bytes it allocated from internal SRAM */
    int32_t heap_ext;       /* ... and from PSRAM */
    int32_t held;           /* bytes still allocated when it returned */
} bench_memstat;

typedef struct {
    bench_status  st;
    bench_time    t;
    bench_memstat m;
    float         max_abs, rel;     /* PIE / MLIR vs reference */
    uint32_t      io_bytes;
} bench_result;

typedef struct {
    const char       *name;
    const bench_case *cases;
    uint32_t          n;
} bench_suite;

/* ---- for case files (init hooks) ---- */

/* Allocate, fill and register a buffer; it becomes r->buf[r->n_buf - 1].
 * Returns NULL if memory ran out. */
void  *bench_buf_add(bench_run *r, bench_dtype dt, size_t n, bench_mem mem,
                     bench_fill fill, bench_role role);

/* Raw 16-byte aligned allocation, freed with the case, counted in io_bytes. */
void  *bench_alloc(bench_run *r, size_t bytes, bench_mem mem);

/* Zeroed private state for the case, freed with it; also sets r->user. */
void  *bench_user(bench_run *r, size_t bytes);

/* Register an output to compare (from a collect hook). */
void   bench_out_add(bench_run *r, const void *p, size_t n, bench_dtype dt);

size_t bench_dtype_size(bench_dtype dt);

/* ---- runner ---- */

void   bench_run_case(const bench_case *bc, bench_result res[IMPL_N]);

#ifdef __cplusplus
}
#endif
#endif /* BENCH_H */
