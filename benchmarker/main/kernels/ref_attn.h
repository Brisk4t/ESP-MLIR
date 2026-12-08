/* ref_attn.h - attention cores.
 *
 * Each query q scores every key k by q . k / sqrt(qk), softmaxes the scores
 * into weights, and takes the weighted sum of the values v. This runs as nh
 * independent heads. With grouped-query attention, the nh query heads share
 * nkv key / value heads (head h uses kv head h / (nh / nkv)).
 */
#ifndef REF_ATTN_H
#define REF_ATTN_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Self attention over a whole sequence, non-causal: each of the T frames
 * attends to all T frames.
 * q [T][nh][qk], k [T][nkv][qk], v [T][nkv][vd] -> o [T][nh][vd].
 * sc is T floats of scratch for one row of scores. */
void ref_attn_full(const float *q, const float *k, const float *v, uint32_t T,
                   uint32_t nh, uint32_t nkv, uint32_t qk, uint32_t vd,
                   float *sc, float *o);

/* Causal self attention for one new token at position `pos`, over a KV cache
 * of positions 0 .. pos.
 * q [nh][qk]; k_cache [pos+1][nkv*qk]; v_cache [pos+1][nkv*vd]
 * -> o [nh][vd]. sc is pos+1 floats of scratch. */
void ref_attn_cached(const float *q, const float *k_cache, const float *v_cache,
                     uint32_t pos, uint32_t nh, uint32_t nkv, uint32_t qk,
                     uint32_t vd, float *sc, float *o);

/* Cross attention for one token over T frames of another sequence, K and V
 * stored per head (no grouping).
 * q [nh][qk], K [nh][T][qk], V [nh][T][vd] -> o [nh][vd]. sc is T floats of
 * scratch. */
void ref_attn_cross(const float *q, const float *K, const float *V, uint32_t T,
                    uint32_t nh, uint32_t qk, uint32_t vd, float *sc, float *o);

#ifdef __cplusplus
}
#endif
#endif /* REF_ATTN_H */
