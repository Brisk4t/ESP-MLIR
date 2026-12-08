/* pie_attn.c - PIE versions of the kernels in kernels/ref_attn.c.
 *
 * Attention is two passes per query head: a score per key (a 48-term dot
 * product), then a softmax-weighted sum of the value rows. pie_f32_dots
 * scores four keys at a time, each dot one madd.s chain in the reference's
 * order, so the FPU's latency is hidden without reordering any sum;
 * pie_f32_tiles8 does the value sum with each output's terms in key order,
 * as both the reference's row form (attn_full) and column form (the
 * other two) do.
 * The softmax is the reference's C.
 *
 * pie_attn_full also splits its query frames across both cores
 * (parallel_rows), each with its own score row; the reference runs on
 * one. Shapes the assembly cannot take fall back to the reference.
 */
#include "pie_attn.h"

#include <math.h>
#include <stdlib.h>

#include "parallel_rows.h"
#include "pie_f32.h"
#include "ref_math.h"

#ifdef ESP_PLATFORM
#include "esp_heap_caps.h"
#define SCORES_ALLOC(bytes) heap_caps_malloc((bytes), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)
#define SCORES_FREE(ptr)    heap_caps_free(ptr)
#else
#define SCORES_ALLOC(bytes) malloc(bytes)
#define SCORES_FREE(ptr)    free(ptr)
#endif

/* One head: scores of `query` against key_count keys, softmax, and the
 * value sum into `output`. */
static void attend(const float *query, const float *keys, int32_t key_step, const float *values,
                   int32_t value_step, uint32_t key_count, uint32_t qk_dim, uint32_t v_dim,
                   float scale, float *scores, float *output)
{
    uint32_t key;
    pie_f32_dots(query, keys, key_step, key_count, qk_dim / 4, scores);
    for (key = 0; key < key_count; key++)
        scores[key] = scores[key] * scale;
    ref_softmax(scores, key_count);
    pie_tiles8(scores, 4, 0, values, value_step, output, 0, key_count, v_dim / 8, 1, 0.0f);
}

/* The vector code's needs: 4-float dot steps, 8-float value tiles, aligned
 * rows. */
static int vector_shape_ok(const float *q, const float *k, const float *v, const float *o,
                           uint32_t qk_dim, uint32_t v_dim)
{
    return qk_dim && v_dim && qk_dim % 4 == 0 && v_dim % 8 == 0 && !PIE_MISALIGNED16(q) &&
           !PIE_MISALIGNED16(k) && !PIE_MISALIGNED16(v) && !PIE_MISALIGNED16(o);
}

typedef struct {
    const float *q, *k, *v;
    float       *o;
    float       *scores[2];             /* one score row per core */
    uint32_t     frames, heads, kv_heads, qk_dim, v_dim;
} attn_full_ctx;

static void attn_full_part(void *context, uint32_t frame_begin, uint32_t frame_end)
{
    const attn_full_ctx *attn   = (const attn_full_ctx *)context;
    float              *scores = attn->scores[frame_begin == 0 ? 0 : 1];
    uint32_t            heads_per_kv = attn->heads / attn->kv_heads, frame, head;
    float               scale = 1.0f / sqrtf((float)attn->qk_dim);
    for (frame = frame_begin; frame < frame_end; frame++)
        for (head = 0; head < attn->heads; head++) {
            uint32_t kv_head = head / heads_per_kv;
            attend(attn->q + ((size_t)frame * attn->heads + head) * attn->qk_dim,
                   attn->k + (size_t)kv_head * attn->qk_dim,
                   (int32_t)(attn->kv_heads * attn->qk_dim * 4),
                   attn->v + (size_t)kv_head * attn->v_dim,
                   (int32_t)(attn->kv_heads * attn->v_dim * 4), attn->frames, attn->qk_dim,
                   attn->v_dim, scale, scores,
                   attn->o + ((size_t)frame * attn->heads + head) * attn->v_dim);
        }
}

void pie_attn_full(const float *q, const float *k, const float *v, uint32_t T, uint32_t nh,
                  uint32_t nkv, uint32_t qk, uint32_t vd, float *sc, float *o)
{
    attn_full_ctx attn;
    if (!nkv || nh % nkv || !vector_shape_ok(q, k, v, o, qk, vd)) {
        PIE_COUNT_FALLBACK();
        ref_attn_full(q, k, v, T, nh, nkv, qk, vd, sc, o);
        return;
    }
    attn.q = q; attn.k = k; attn.v = v; attn.o = o;
    attn.frames = T; attn.heads = nh; attn.kv_heads = nkv; attn.qk_dim = qk; attn.v_dim = vd;
    attn.scores[0] = sc;
    attn.scores[1] = (float *)SCORES_ALLOC((size_t)T * sizeof(float));
    if (attn.scores[1]) {
        parallel_rows(attn_full_part, &attn, T);
        SCORES_FREE(attn.scores[1]);
    }
    else {
        attn_full_part(&attn, 0, T);     /* one core, the caller's score row */
    }
}

void pie_attn_cached(const float *q, const float *k_cache, const float *v_cache, uint32_t pos,
                   uint32_t nh, uint32_t nkv, uint32_t qk, uint32_t vd, float *sc, float *o)
{
    uint32_t heads_per_kv, head;
    float    scale = 1.0f / sqrtf((float)qk);
    if (!nkv || nh % nkv || !vector_shape_ok(q, k_cache, v_cache, o, qk, vd)) {
        PIE_COUNT_FALLBACK();
        ref_attn_cached(q, k_cache, v_cache, pos, nh, nkv, qk, vd, sc, o);
        return;
    }
    heads_per_kv = nh / nkv;
    for (head = 0; head < nh; head++) {
        uint32_t kv_head = head / heads_per_kv;
        attend(q + (size_t)head * qk, k_cache + (size_t)kv_head * qk, (int32_t)(nkv * qk * 4),
               v_cache + (size_t)kv_head * vd, (int32_t)(nkv * vd * 4), pos + 1, qk, vd, scale,
               sc, o + (size_t)head * vd);
    }
}

void pie_attn_cross(const float *q, const float *K, const float *V, uint32_t T, uint32_t nh,
                    uint32_t qk, uint32_t vd, float *sc, float *o)
{
    uint32_t head;
    float    scale = 1.0f / sqrtf((float)qk);
    if (!vector_shape_ok(q, K, V, o, qk, vd)) {
        PIE_COUNT_FALLBACK();
        ref_attn_cross(q, K, V, T, nh, qk, vd, sc, o);
        return;
    }
    for (head = 0; head < nh; head++)
        attend(q + (size_t)head * qk, K + (size_t)head * T * qk, (int32_t)(qk * 4),
               V + (size_t)head * T * vd, (int32_t)(vd * 4), T, qk, vd, scale, sc,
               o + (size_t)head * vd);
}
