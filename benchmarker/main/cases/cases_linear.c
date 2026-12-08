/* Matrix multiplies: the int8 matmul against 2- and 4-bit weights
 * (ref_quant.h), its pieces, and the Kronecker product.
 *
 * The weights are synthetic and sit in PSRAM.
 */
#include "case_util.h"
#include "mlir_kernels.h"

typedef struct {
    uint32_t  rows, columns, bits;  /* weights [rows][columns] */
    uint32_t  frames;               /* input rows */
    bench_mem output_mem;
} linear_shape;

typedef struct {
    q8_tensor tensor;
    q8_batch  batch;
    float    *input, *output;
} linear_state;

#define SHAPE(r) ((const linear_shape *)(r)->bc->arg)
#define STATE(r) ((linear_state *)(r)->user)

/* The weights and a random input batch [frames][columns]. */
static int init_prepare(bench_run *r)
{
    const linear_shape *shape = SHAPE(r);
    linear_state       *state = (linear_state *)bench_user(r, sizeof(linear_state));
    if (!state ||
        bench_q8_make(r, shape->rows, shape->columns, shape->bits, BM_EXT, &state->tensor) != 0)
        return -1;
    state->input = (float *)bench_buf_add(r, BT_F32, (size_t)shape->frames * shape->columns,
                                          BM_EXT, BF_SIGNED, BR_IN);
    return state->input ? 0 : -1;
}

/* Free the int8 batch, if init got far enough to make one. */
static void fini_linear(bench_run *r)
{
    if (STATE(r))
        q8_batch_free(&STATE(r)->batch);
}

/* --- fwht: one group of 128 */
static const bench_buf_spec b_fwht[] = {
    { BT_F32, Q8_GROUP, BM_INT, BF_SIGNED, BR_INOUT },
};

/* One Walsh-Hadamard transform in place (ref or pie). */
static void run_fwht(bench_run *r, bench_impl impl)
{
    PICK(fwht, impl)(BUF(r, 0, float), Q8_GROUP);
}

/* --- q8_prepare: input rows -> rotated int8 + scales (allocates) */

/* Before each call, untimed: free the batch the previous call made. */
static void reset_prepare(bench_run *r)
{
    q8_batch_free(&STATE(r)->batch);
}

/* Compare the batch itself: its int8 rows and group scales. */
static void collect_prepare(bench_run *r)
{
    const q8_batch *batch = &STATE(r)->batch;
    if (!batch->memory)
        return;                                 /* prepare failed: no outputs to compare */
    bench_out_add(r, batch->values, (size_t)batch->frames * batch->padded_columns, BT_I8);
    bench_out_add(r, batch->scales, (size_t)batch->frames * (batch->padded_columns / Q8_GROUP),
                  BT_F32);
}

/* Rotate and quantise the input batch (ref or pie). */
static void run_prepare(bench_run *r, bench_impl impl)
{
    (void)PICK(q8_prepare, impl)(&STATE(r)->tensor, STATE(r)->input, SHAPE(r)->frames,
                                 &STATE(r)->batch);
}

/* --- q8_gemm: the matmul, on a batch prepared by the reference */
static int init_gemm(bench_run *r)
{
    const linear_shape *shape = SHAPE(r);
    linear_state       *state;
    if (init_prepare(r) != 0)
        return -1;
    state = STATE(r);
    if (ref_q8_prepare(&state->tensor, state->input, shape->frames, &state->batch) != 0)
        return -1;
    r->io_bytes += (size_t)shape->frames * state->batch.padded_columns +      /* int8 rows */
                   (size_t)shape->frames * (state->batch.padded_columns / Q8_GROUP) * sizeof(float);
    state->output = (float *)bench_buf_add(r, BT_F32, (size_t)shape->frames * shape->rows,
                                           shape->output_mem, BF_ZERO, BR_OUT);
    return state->output ? 0 : -1;
}

/* The int8 matmul (ref or pie). */
static void run_gemm(bench_run *r, bench_impl impl)
{
    PICK(q8_gemm, impl)(&STATE(r)->tensor, &STATE(r)->batch, STATE(r)->output);
}

/* --- q8_block_dots: the matmul's inner loop on its own, one input row
 * against a block of 16 decoded weight rows, 4 groups of 128 each. */
#define BLOCK_ROWS   16
#define BLOCK_GROUPS 4

static const bench_buf_spec b_block_dots[] = {
    { BT_I8,  BLOCK_GROUPS * Q8_GROUP,              BM_INT, BF_BITS, BR_IN },  /* activation */
    { BT_I8,  BLOCK_ROWS * BLOCK_GROUPS * Q8_GROUP, BM_INT, BF_BITS, BR_IN },  /* weights */
    { BT_I32, BLOCK_ROWS * BLOCK_GROUPS,            BM_INT, BF_ZERO, BR_OUT }, /* dots */
};

/* The block's dots (ref, pie, or the generated kernel for this shape). */
static void run_block_dots(bench_run *r, bench_impl impl)
{
    if (impl == IMPL_MLIR) {
        ee_q8_block_dots_r16_g4(BUF(r, 0, const int8_t), BUF(r, 1, const int8_t),
                                BUF(r, 2, int32_t));
        return;
    }
    PICK(q8_block_dots, impl)(BUF(r, 0, const int8_t), BUF(r, 1, const int8_t), BLOCK_ROWS,
                              BLOCK_GROUPS, BUF(r, 2, int32_t));
}

/* --- kron: one 16x32 Kronecker product */
static const bench_buf_spec b_kron[] = {
    { BT_F32, 512,  BM_INT, BF_SIGNED, BR_IN },  /* z */
    { BT_F32, 256,  BM_INT, BF_SMALL,  BR_IN },  /* a [16][16] */
    { BT_F32, 1024, BM_INT, BF_SMALL,  BR_IN },  /* b [32][32] */
    { BT_F32, 512,  BM_INT, BF_ZERO,   BR_OUT },
};

/* One Kronecker product (ref or pie). */
static void run_kron(bench_run *r, bench_impl impl)
{
    PICK(kron, impl)(BUF(r, 0, const float), BUF(r, 1, const float), BUF(r, 2, const float),
                     BUF(r, 3, float));
}

/* rows, columns, bits, frames, where the output lives */
static const linear_shape PREPARE_512   = { 1,    512,  2, FRAMES, BM_EXT };
static const linear_shape PREPARE_2048  = { 1,    2048, 2, FRAMES, BM_EXT };
static const linear_shape PREPARE_128   = { 1,    128,  2, 340,    BM_EXT };
static const linear_shape PREPARE_ONE   = { 1,    512,  2, 1,      BM_EXT };
static const linear_shape GEMM_384_2BIT = { 384,  512,  2, FRAMES, BM_EXT };
static const linear_shape GEMM_384_4BIT = { 384,  512,  4, FRAMES, BM_EXT };
static const linear_shape GEMM_1024     = { 1024, 512,  2, FRAMES, BM_EXT };
static const linear_shape GEMM_WIDE     = { 16,   2048, 2, FRAMES, BM_EXT };
static const linear_shape GEMM_TILED    = { 128,  128,  2, 340,    BM_EXT };
static const linear_shape GEMM_1280     = { 512,  1280, 2, 8,      BM_EXT };
static const linear_shape GEMM_ONE_384  = { 384,  512,  2, 1,      BM_INT };
static const linear_shape GEMM_ONE_512  = { 512,  1024, 2, 1,      BM_INT };
static const linear_shape GEMM_ONE_8192 = { 8192, 512,  4, 1,      BM_EXT };

#define PREPARE_CASE(linear, text) { .group = "linear", .name = "q8_prepare", .shape = text,     \
    .run = run_prepare, PIE(q8_prepare), .init = init_prepare, .reset = reset_prepare,           \
    .collect = collect_prepare, .fini = fini_linear, .arg = &(linear), .tol = TOL_Q8 }
#define GEMM_CASE(linear, text) { .group = "linear", .name = "q8_gemm", .shape = text,           \
    .run = run_gemm, PIE(q8_gemm), .init = init_gemm, .fini = fini_linear, .arg = &(linear),     \
    .tol = TOL_ACC }

static const bench_case k_cases[] = {
    { .group = "linear", .name = "q8_block_dots", .shape = "16 rows x 512 1 frame",
      .run = run_block_dots, PIE(q8_block_dots), MLIR(ee_q8_block_dots_r16_g4),
      BUFS(b_block_dots), .tol = TOL_EXACT },

    GEMM_CASE(GEMM_384_2BIT, "384x512 T=" STR(FRAMES) " 2b"),
    GEMM_CASE(GEMM_384_4BIT, "384x512 T=" STR(FRAMES) " 4b"),
    GEMM_CASE(GEMM_1024,     "1024x512 T=" STR(FRAMES) " 2b"),
    GEMM_CASE(GEMM_WIDE,     "16x2048 T=" STR(FRAMES) " 2b"),
    GEMM_CASE(GEMM_TILED,    "128x128 T=340 2b"),
    GEMM_CASE(GEMM_1280,     "512x1280 T=8 2b"),
    GEMM_CASE(GEMM_ONE_384,  "384x512 T=1 2b"),
    GEMM_CASE(GEMM_ONE_512,  "512x1024 T=1 2b"),
    GEMM_CASE(GEMM_ONE_8192, "8192x512 T=1 4b"),

    PREPARE_CASE(PREPARE_512,  "[" STR(FRAMES) "][512]"),
    PREPARE_CASE(PREPARE_2048, "[" STR(FRAMES) "][2048]"),
    PREPARE_CASE(PREPARE_128,  "[340][128]"),
    PREPARE_CASE(PREPARE_ONE,  "[1][512]"),

    { .group = "linear", .name = "fwht", .shape = "n=128",
      .run = run_fwht, PIE(fwht), BUFS(b_fwht), .tol = TOL_ACC },
    { .group = "linear", .name = "kron", .shape = "16x32 . 16x16 . 32x32",
      .run = run_kron, PIE(kron), BUFS(b_kron), .tol = TOL_ACC },
};

const bench_suite bench_suite_linear = { "linear", k_cases, N_CASES(k_cases) };
