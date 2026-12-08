/* The three attention cores. */
#include "case_util.h"

#define POSITIONS (CACHE_POSITION + 1)   /* cached positions 0..pos */

/* --- attn_full: every frame attends to every frame */
static const bench_buf_spec b_full[] = {
    { BT_F32, (size_t)FRAMES * (HEADS * QK_DIM),    BM_EXT, BF_SIGNED, BR_IN },      /* q */
    { BT_F32, (size_t)FRAMES * (KV_HEADS * QK_DIM), BM_EXT, BF_SIGNED, BR_IN },      /* k */
    { BT_F32, (size_t)FRAMES * (KV_HEADS * V_DIM),  BM_EXT, BF_SIGNED, BR_IN },      /* v */
    { BT_F32, FRAMES,                               BM_EXT, BF_ZERO,   BR_SCRATCH }, /* scores */
    { BT_F32, (size_t)FRAMES * HEADS * V_DIM,       BM_EXT, BF_ZERO,   BR_OUT },     /* o */
};

/* Attention over the whole sequence (ref or pie). */
static void run_full(bench_run *r, bench_impl impl)
{
    PICK(attn_full, impl)(BUF(r, 0, const float), BUF(r, 1, const float),
                          BUF(r, 2, const float), FRAMES, HEADS, KV_HEADS, QK_DIM, V_DIM,
                          BUF(r, 3, float), BUF(r, 4, float));
}

/* --- attn_cached: one token over a KV cache */
static const bench_buf_spec b_cached[] = {
    { BT_F32, HEADS * QK_DIM,                          BM_INT, BF_SIGNED, BR_IN },      /* q */
    { BT_F32, (size_t)POSITIONS * (KV_HEADS * QK_DIM), BM_EXT, BF_SIGNED, BR_IN },      /* k cache */
    { BT_F32, (size_t)POSITIONS * (KV_HEADS * V_DIM),  BM_EXT, BF_SIGNED, BR_IN },      /* v cache */
    { BT_F32, POSITIONS,                               BM_EXT, BF_ZERO,   BR_SCRATCH }, /* scores */
    { BT_F32, HEADS * V_DIM,                           BM_INT, BF_ZERO,   BR_OUT },     /* o */
};

/* Causal attention for one token over its KV cache (ref or pie). */
static void run_cached(bench_run *r, bench_impl impl)
{
    PICK(attn_cached, impl)(BUF(r, 0, const float), BUF(r, 1, const float),
                            BUF(r, 2, const float), CACHE_POSITION, HEADS, KV_HEADS, QK_DIM, V_DIM,
                            BUF(r, 3, float), BUF(r, 4, float));
}

/* --- attn_cross: one token over another sequence */
static const bench_buf_spec b_cross[] = {
    { BT_F32, HEADS * QK_DIM,                  BM_INT, BF_SIGNED, BR_IN },      /* q */
    { BT_F32, (size_t)HEADS * FRAMES * QK_DIM, BM_EXT, BF_SIGNED, BR_IN },      /* K [nh][T][qk] */
    { BT_F32, (size_t)HEADS * FRAMES * V_DIM,  BM_EXT, BF_SIGNED, BR_IN },      /* V [nh][T][vd] */
    { BT_F32, FRAMES,                          BM_EXT, BF_ZERO,   BR_SCRATCH },
    { BT_F32, HEADS * V_DIM,                   BM_INT, BF_ZERO,   BR_OUT },
};

/* Cross attention for one token over FRAMES frames (ref or pie). */
static void run_cross(bench_run *r, bench_impl impl)
{
    PICK(attn_cross, impl)(BUF(r, 0, const float), BUF(r, 1, const float),
                           BUF(r, 2, const float), FRAMES, HEADS, QK_DIM, V_DIM,
                           BUF(r, 3, float), BUF(r, 4, float));
}

static const bench_case k_cases[] = {
    { .group = "attn", .name = "attn_full", .shape = "T=" STR(FRAMES) " 8q/2kv heads",
      .run = run_full, PIE(attn_full), BUFS(b_full), .tol = TOL_APPROX },
    { .group = "attn", .name = "attn_cached", .shape = "pos=" STR(CACHE_POSITION) " 8q/2kv heads",
      .run = run_cached, PIE(attn_cached), BUFS(b_cached), .tol = TOL_APPROX },
    { .group = "attn", .name = "attn_cross", .shape = "T=" STR(FRAMES) " 8 heads",
      .run = run_cross, PIE(attn_cross), BUFS(b_cross), .tol = TOL_APPROX },
};

const bench_suite bench_suite_attn = { "attn", k_cases, N_CASES(k_cases) };
