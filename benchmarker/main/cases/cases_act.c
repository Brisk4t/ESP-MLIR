/* SiLU, the sigmoid gate and the GLU. */
#include "case_util.h"
#include "mlir_kernels.h"

#define TD    ((size_t)FRAMES * WIDTH)                   /* one [T][d] activation */

/* --- silu_inplace: a conv stage's output */
static const bench_buf_spec b_silu[] = {
    { BT_F32, (size_t)CHUNK2_ROWS * STAGE2_COLUMNS * CHANNELS, BM_EXT, BF_SIGNED, BR_INOUT },
};

/* SiLU in place over one conv stage's activations (ref, pie, or the
 * generated ee_silu, which takes the same buffer and count). */
static void run_silu(bench_run *r, bench_impl impl)
{
    if (impl == IMPL_MLIR) {
        ee_silu(BUF(r, 0, float), (uint32_t)LEN(r, 0));
        return;
    }
    PICK(silu_inplace, impl)(BUF(r, 0, float), LEN(r, 0));
}

/* --- gate_sigmoid: an attention output gate */
static const bench_buf_spec b_gate[] = {
    { BT_F32, (size_t)FRAMES * HEADS * V_DIM, BM_EXT, BF_SIGNED, BR_INOUT }, /* o */
    { BT_F32, (size_t)FRAMES * HEADS * V_DIM, BM_EXT, BF_SIGNED, BR_IN },    /* gate */
};

/* Sigmoid-gate the attention output (ref, pie or the generated
 * ee_sigmoid_gate). */
static void run_gate(bench_run *r, bench_impl impl)
{
    if (impl == IMPL_MLIR) {
        ee_sigmoid_gate(BUF(r, 0, float), BUF(r, 1, const float), (uint32_t)LEN(r, 0));
        return;
    }
    PICK(gate_sigmoid, impl)(BUF(r, 0, float), BUF(r, 1, const float), LEN(r, 0));
}

/* --- glu */
static const bench_buf_spec b_glu[] = {
    { BT_F32, 2 * TD, BM_EXT, BF_SIGNED, BR_IN },  /* values | gates */
    { BT_F32, TD,     BM_EXT, BF_ZERO,   BR_OUT },
};

/* GLU over [FRAMES][2 * WIDTH] (ref or pie). */
static void run_glu(bench_run *r, bench_impl impl)
{
    PICK(glu, impl)(BUF(r, 0, const float), FRAMES, WIDTH, BUF(r, 1, float));
}

static const bench_case k_cases[] = {
    { .group = "act", .name = "silu_inplace", .shape = "17x20x128",
      .run = run_silu, PIE(silu_inplace), MLIR(ee_silu), BUFS(b_silu), .tol = TOL_APPROX },
    { .group = "act", .name = "gate_sigmoid", .shape = "[" STR(FRAMES) "][512]",
      .run = run_gate, PIE(gate_sigmoid), MLIR(ee_sigmoid_gate), BUFS(b_gate), .tol = TOL_APPROX },
    { .group = "act", .name = "glu", .shape = "[" STR(FRAMES) "][1024] -> [512]",
      .run = run_glu, PIE(glu), BUFS(b_glu), .tol = TOL_APPROX },
};

const bench_suite bench_suite_act = { "act", k_cases, N_CASES(k_cases) };
