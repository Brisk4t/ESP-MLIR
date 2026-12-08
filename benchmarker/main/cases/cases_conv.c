/* The 3x3 stride-2 convs (one interior chunk of an image) and the 9-tap
 * depthwise conv. */
#include "case_util.h"
#include "mlir_kernels.h"

#define C CHANNELS

_Static_assert(FRAMES == 25 && WIDTH == 512, "ee_dwconv9_t25_c512 is fixed to this shape");

/* --- stage 1: 1 -> 128 channels, 3x3 stride 2, SiLU */
static const bench_buf_spec b_conv0[] = {
    { BT_F32, 9 * C,                                    BM_EXT, BF_SMALL,  BR_IN },  /* [9][C] */
    { BT_F32, (size_t)IMAGE_ROWS * IMAGE_COLUMNS,       BM_EXT, BF_SIGNED, BR_IN },  /* image */
    { BT_F32, (size_t)CHUNK1_ROWS * STAGE1_COLUMNS * C, BM_EXT, BF_ZERO,   BR_OUT }, /* stage 1 */
};

/* Stage 1: the image's one channel fanned out to 128, with SiLU
 * (ref or pie). */
static void run_conv0(bench_run *r, bench_impl impl)
{
    PICK(conv3x3_s2, impl)(BUF(r, 0, const float), BUF(r, 1, const float), 0, IMAGE_ROWS,
                           IMAGE_COLUMNS, 1, C, CHUNK1_FIRST, CHUNK1_ROWS, BUF(r, 2, float), 1);
}

/* --- stage 2: depthwise 3x3 stride 2 */
static const bench_buf_spec b_conv1[] = {
    { BT_F32, 9 * C,                                    BM_EXT, BF_SMALL,  BR_IN },
    { BT_F32, (size_t)CHUNK1_ROWS * STAGE1_COLUMNS * C, BM_EXT, BF_SIGNED, BR_IN },  /* stage 1 */
    { BT_F32, (size_t)CHUNK2_ROWS * STAGE2_COLUMNS * C, BM_EXT, BF_ZERO,   BR_OUT },
};

/* Stage 2: depthwise over stage 1's output rows (ref, pie or mlir).
 * The generated kernel is fixed to this shape: the 35 input rows are
 * exactly the ones the 17 output rows' taps read (CHUNK1_FIRST = 2 * CHUNK2_FIRST - 1). */
static void run_conv1(bench_run *r, bench_impl impl)
{
    if (impl == IMPL_MLIR) {
        ee_dwconv3x3_s2_o17_w40_c128(BUF(r, 1, const float), BUF(r, 0, const float),
                                     BUF(r, 2, float));
        return;
    }
    PICK(conv3x3_s2, impl)(BUF(r, 0, const float), BUF(r, 1, const float), CHUNK1_FIRST,
                           STAGE1_ROWS, STAGE1_COLUMNS, C, C, CHUNK2_FIRST, CHUNK2_ROWS, BUF(r, 2, float), 0);
}

/* --- stage 3: depthwise 3x3 stride 2 */
static const bench_buf_spec b_conv2[] = {
    { BT_F32, 9 * C,                                    BM_EXT, BF_SMALL,  BR_IN },
    { BT_F32, (size_t)CHUNK2_ROWS * STAGE2_COLUMNS * C, BM_EXT, BF_SIGNED, BR_IN },  /* stage 2 */
    { BT_F32, (size_t)CHUNK3_ROWS * STAGE3_COLUMNS * C, BM_EXT, BF_ZERO,   BR_OUT },
};

/* Stage 3: depthwise over stage 2's output rows (ref, pie or mlir).
 * As stage 2: 17 input rows for 8 output rows (CHUNK2_FIRST = 2 * CHUNK3_FIRST - 1). */
static void run_conv2(bench_run *r, bench_impl impl)
{
    if (impl == IMPL_MLIR) {
        ee_dwconv3x3_s2_o8_w20_c128(BUF(r, 1, const float), BUF(r, 0, const float),
                                    BUF(r, 2, float));
        return;
    }
    PICK(conv3x3_s2, impl)(BUF(r, 0, const float), BUF(r, 1, const float), CHUNK2_FIRST,
                           STAGE2_ROWS, STAGE2_COLUMNS, C, C, CHUNK3_FIRST, CHUNK3_ROWS, BUF(r, 2, float), 0);
}

/* --- what buffer placement costs. These pairs run the same conv work with
 * the stage input and output in PSRAM or in internal SRAM. Fewer output rows
 * than the chunk cases above, so the SRAM side fits (80-120 KB per case); the
 * image and the kernel stay in PSRAM. */
#define MEM_N1 4    /* stage 1 output rows */
#define MEM_N2 2    /* stage 2: input rows 2 * MEM_N2 + 1 */
#define MEM_N3 4    /* stage 3: input rows 2 * MEM_N3 + 1 */

#define MEM_STAGE1_BUFS(mem) {                                                          \
    { BT_F32, 9 * C,                               BM_EXT, BF_SMALL,  BR_IN },          \
    { BT_F32, (size_t)IMAGE_ROWS * IMAGE_COLUMNS,  BM_EXT, BF_SIGNED, BR_IN },          \
    { BT_F32, (size_t)MEM_N1 * STAGE1_COLUMNS * C, (mem),  BF_ZERO,   BR_OUT },         \
}
#define MEM_STAGE2_BUFS(mem) {                                                          \
    { BT_F32, 9 * C,                                         BM_EXT, BF_SMALL,  BR_IN },\
    { BT_F32, (size_t)(2 * MEM_N2 + 1) * STAGE1_COLUMNS * C, (mem),  BF_SIGNED, BR_IN },\
    { BT_F32, (size_t)MEM_N2 * STAGE2_COLUMNS * C,           (mem),  BF_ZERO,   BR_OUT },\
}
#define MEM_STAGE3_BUFS(mem) {                                                          \
    { BT_F32, 9 * C,                                         BM_EXT, BF_SMALL,  BR_IN },\
    { BT_F32, (size_t)(2 * MEM_N3 + 1) * STAGE2_COLUMNS * C, (mem),  BF_SIGNED, BR_IN },\
    { BT_F32, (size_t)MEM_N3 * STAGE3_COLUMNS * C,           (mem),  BF_ZERO,   BR_OUT },\
}
static const bench_buf_spec b_mem1_ext[] = MEM_STAGE1_BUFS(BM_EXT);
static const bench_buf_spec b_mem1_int[] = MEM_STAGE1_BUFS(BM_INT);
static const bench_buf_spec b_mem2_ext[] = MEM_STAGE2_BUFS(BM_EXT);
static const bench_buf_spec b_mem2_int[] = MEM_STAGE2_BUFS(BM_INT);
static const bench_buf_spec b_mem3_ext[] = MEM_STAGE3_BUFS(BM_EXT);
static const bench_buf_spec b_mem3_int[] = MEM_STAGE3_BUFS(BM_INT);

/* Stage 1 (fan-out + SiLU) for MEM_N1 interior output rows (ref or pie). */
static void run_mem1(bench_run *r, bench_impl impl)
{
    PICK(conv3x3_s2, impl)(BUF(r, 0, const float), BUF(r, 1, const float), 0, IMAGE_ROWS,
                           IMAGE_COLUMNS, 1, C, CHUNK1_FIRST, MEM_N1, BUF(r, 2, float), 1);
}

/* The same without the SiLU (act 0), so the pair "fan-out 4 rows SRAM" /
 * "... no silu" splits stage 1's time into the conv and the activation
 * (ref or pie). */
static void run_mem1_no_silu(bench_run *r, bench_impl impl)
{
    PICK(conv3x3_s2, impl)(BUF(r, 0, const float), BUF(r, 1, const float), 0, IMAGE_ROWS,
                           IMAGE_COLUMNS, 1, C, CHUNK1_FIRST, MEM_N1, BUF(r, 2, float), 0);
}

/* Stage 2 (depthwise) for MEM_N2 interior output rows from CHUNK2_FIRST; the
 * input holds exactly the rows their taps read (ref or pie). */
static void run_mem2(bench_run *r, bench_impl impl)
{
    PICK(conv3x3_s2, impl)(BUF(r, 0, const float), BUF(r, 1, const float), 2 * CHUNK2_FIRST - 1,
                           STAGE1_ROWS, STAGE1_COLUMNS, C, C, CHUNK2_FIRST, MEM_N2,
                           BUF(r, 2, float), 0);
}

/* Stage 3 (depthwise) for MEM_N3 interior output rows from CHUNK3_FIRST (ref or
 * pie). */
static void run_mem3(bench_run *r, bench_impl impl)
{
    PICK(conv3x3_s2, impl)(BUF(r, 0, const float), BUF(r, 1, const float), 2 * CHUNK3_FIRST - 1,
                           STAGE2_ROWS, STAGE2_COLUMNS, C, C, CHUNK3_FIRST, MEM_N3,
                           BUF(r, 2, float), 0);
}

#define MEM_CASE(adapter, bufs, sh) { .group = "conv", .name = "conv3x3_s2", .shape = sh, \
    .run = adapter, PIE(conv3x3_s2), BUFS(bufs), .tol = TOL_APPROX }

/* --- 9-tap depthwise conv over time */
static const bench_buf_spec b_dw9[] = {
    { BT_F32, (size_t)FRAMES * WIDTH, BM_EXT, BF_SIGNED, BR_IN },  /* input */
    { BT_F32, 9 * WIDTH,              BM_INT, BF_SMALL,  BR_IN },  /* taps */
    { BT_F32, (size_t)FRAMES * WIDTH, BM_EXT, BF_ZERO,   BR_OUT },
};

/* The 9-tap depthwise conv over the sequence (ref, pie or mlir). */
static void run_dw9(bench_run *r, bench_impl impl)
{
    if (impl == IMPL_MLIR) {
        ee_dwconv9_t25_c512(BUF(r, 0, const float), BUF(r, 1, const float), BUF(r, 2, float));
        return;
    }

    PICK(dwconv9, impl)(BUF(r, 0, const float), BUF(r, 1, const float), FRAMES, WIDTH,
                        BUF(r, 2, float));
}

static const bench_case k_cases[] = {
    {
        .group = "conv",
        .name = "conv3x3_s2",
        .shape = "fan-out 1->128 +silu 35 rows",
        .run = run_conv0,
        PIE(conv3x3_s2),
        BUFS(b_conv0),
        .tol = TOL_APPROX,
    },
    {
        .group = "conv",
        .name = "conv3x3_s2",
        .shape = "depthwise 128 40->20 17 rows",
        .run = run_conv1,
        PIE(conv3x3_s2),
        MLIR(ee_dwconv3x3_s2_o17_w40_c128),
        BUFS(b_conv1),
        .tol = TOL_ACC,
    },
    {
        .group = "conv",
        .name = "conv3x3_s2",
        .shape = "depthwise 128 20->10 8 rows",
        .run = run_conv2,
        PIE(conv3x3_s2),
        MLIR(ee_dwconv3x3_s2_o8_w20_c128),
        BUFS(b_conv2),
        .tol = TOL_ACC,
    },
    /* The same work per pair, stage buffers in PSRAM then in SRAM. */
    MEM_CASE(run_mem1, b_mem1_ext, "fan-out 4 rows PSRAM"),
    MEM_CASE(run_mem1, b_mem1_int, "fan-out 4 rows SRAM"),
    MEM_CASE(run_mem1_no_silu, b_mem1_int, "fan-out 4 rows SRAM no silu"),
    MEM_CASE(run_mem2, b_mem2_ext, "depthwise 40->20 2 rows PSRAM"),
    MEM_CASE(run_mem2, b_mem2_int, "depthwise 40->20 2 rows SRAM"),
    MEM_CASE(run_mem3, b_mem3_ext, "depthwise 20->10 4 rows PSRAM"),
    MEM_CASE(run_mem3, b_mem3_int, "depthwise 20->10 4 rows SRAM"),
    {
        .group = "conv",
        .name = "dwconv9",
        .shape = "[" STR(FRAMES) "][512] 9 taps",
        .run = run_dw9,
        PIE(dwconv9),
        MLIR(ee_dwconv9_t25_c512),
        BUFS(b_dw9),
        .tol = TOL_ACC,
    },
};

const bench_suite bench_suite_conv = { "conv", k_cases, N_CASES(k_cases) };
