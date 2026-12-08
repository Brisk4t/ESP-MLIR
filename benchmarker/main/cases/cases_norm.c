/* RMS norms. */
#include "case_util.h"

/* --- rms_unit: a wide row in PSRAM */
static const bench_buf_spec b_rms_wide[] = {
    { BT_F32, 4 * WIDTH, BM_EXT, BF_SIGNED, BR_IN },
    { BT_F32, 4 * WIDTH, BM_EXT, BF_ZERO,   BR_OUT },
};

/* --- rms_unit: one row in SRAM */
static const bench_buf_spec b_rms_d[] = {
    { BT_F32, WIDTH, BM_INT, BF_SIGNED, BR_IN },
    { BT_F32, WIDTH, BM_INT, BF_ZERO,   BR_OUT },
};

/* Unit-rms normalise the case's row (ref or pie). */
static void run_rms(bench_run *r, bench_impl impl)
{
    PICK(rms_unit, impl)(BUF(r, 0, const float), (uint32_t)LEN(r, 0), BUF(r, 1, float));
}

/* --- zc_norm: a whole row and one attention head */
static const bench_buf_spec b_zc_d[] = {
    { BT_F32, WIDTH, BM_INT, BF_SIGNED, BR_IN },
    { BT_F16, WIDTH, BM_EXT, BF_SMALL,  BR_IN },  /* scale */
    { BT_F32, WIDTH, BM_INT, BF_ZERO,   BR_OUT },
};

static const bench_buf_spec b_zc_h[] = {
    { BT_F32, QK_DIM, BM_INT, BF_SIGNED, BR_IN },
    { BT_F16, QK_DIM, BM_EXT, BF_SMALL,  BR_IN },
    { BT_F32, QK_DIM, BM_INT, BF_ZERO,   BR_OUT },
};

/* Zero-centred RMSNorm on the case's row with its fp16 gains (ref or pie). */
static void run_zc(bench_run *r, bench_impl impl)
{
    PICK(zc_norm, impl)(BUF(r, 0, const float), (uint32_t)LEN(r, 0),
                        BUF(r, 1, const uint16_t), BUF(r, 2, float));
}

static const bench_case k_cases[] = {
    { .group = "norm", .name = "rms_unit", .shape = "n=2048 psram",
      .run = run_rms, PIE(rms_unit), BUFS(b_rms_wide), .tol = TOL_ACC },
    { .group = "norm", .name = "rms_unit", .shape = "n=512",
      .run = run_rms, PIE(rms_unit), BUFS(b_rms_d), .tol = TOL_ACC },
    { .group = "norm", .name = "zc_norm", .shape = "n=512",
      .run = run_zc, PIE(zc_norm), BUFS(b_zc_d), .tol = TOL_ACC },
    { .group = "norm", .name = "zc_norm", .shape = "n=" STR(QK_DIM) " (one head)",
      .run = run_zc, PIE(zc_norm), BUFS(b_zc_h), .tol = TOL_ACC },
};

const bench_suite bench_suite_norm = { "norm", k_cases, N_CASES(k_cases) };
