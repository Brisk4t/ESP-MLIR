#include "ref_attn.h"

#include <math.h>
#include <string.h>

#include "ref_math.h"

/* For each frame t and query head h: score every
 * frame s as q_t . k_s / sqrt(qk) against kv head h / (nh/nkv), softmax the
 * T scores, then accumulate the weighted v rows into o (row-wise, so v is
 * read contiguously). */
void ref_attn_full(const float *q, const float *k, const float *v, uint32_t T,
                 uint32_t nh, uint32_t nkv, uint32_t qk, uint32_t vd,
                 float *sc, float *o)
{
    uint32_t rep = nh / nkv, t, h, s, e;
    float    scale = 1.0f / sqrtf((float)qk);

    for (t = 0; t < T; t++)
        for (h = 0; h < nh; h++) {
            const float *qh = q + ((size_t)t * nh + h) * qk;
            uint32_t     kh = h / rep;                  /* GQA: shared kv head */
            float       *oh = o + ((size_t)t * nh + h) * vd;
            for (s = 0; s < T; s++) {                   /* every key: non-causal */
                const float *ks = k + ((size_t)s * nkv + kh) * qk;
                float        a  = 0.0f;
                for (e = 0; e < qk; e++)                /* q . k */
                    a += qh[e] * ks[e];
                sc[s] = a * scale;
            }
            ref_softmax(sc, T);
            memset(oh, 0, vd * sizeof(float));
            for (s = 0; s < T; s++) {                   /* o += p_s * v_s, row-wise */
                const float *vs = v + ((size_t)s * nkv + kh) * vd;
                for (e = 0; e < vd; e++)
                    oh[e] += sc[s] * vs[e];
            }
        }
}

/* Per query head: score the cached
 * keys 0..pos (its GQA kv head), softmax, then each output element is the
 * weighted sum down one column of the value cache. */
void ref_attn_cached(const float *q, const float *k_cache, const float *v_cache,
                  uint32_t pos, uint32_t nh, uint32_t nkv, uint32_t qk,
                  uint32_t vd, float *sc, float *o)
{
    uint32_t rep = nh / nkv, nk = nkv * qk, nv = nkv * vd, h, s, e;
    float    scale = 1.0f / sqrtf((float)qk);

    for (h = 0; h < nh; h++) {
        uint32_t kh = h / rep;                          /* GQA: shared kv head */
        for (s = 0; s <= pos; s++) {                    /* causal: cached 0..pos */
            const float *ks = k_cache + (size_t)s * nk + kh * qk;
            float        a  = 0.0f;
            for (e = 0; e < qk; e++)
                a += q[h * qk + e] * ks[e];
            sc[s] = a * scale;
        }
        ref_softmax(sc, pos + 1);
        for (e = 0; e < vd; e++) {                      /* dot form: walks v down a column */
            float acc = 0.0f;
            for (s = 0; s <= pos; s++)
                acc += sc[s] * v_cache[(size_t)s * nv + kh * vd + e];
            o[h * vd + e] = acc;
        }
    }
}

/* Per head: score all T
 * frames with that head's K, softmax, then each output element is the
 * weighted sum down one column of that head's V. */
void ref_attn_cross(const float *q, const float *K, const float *V, uint32_t T,
                   uint32_t nh, uint32_t qk, uint32_t vd, float *sc, float *o)
{
    uint32_t h, s, e;
    float    scale = 1.0f / sqrtf((float)qk);

    for (h = 0; h < nh; h++) {
        const float *Kh = K + (size_t)h * T * qk;       /* head-major */
        const float *Vh = V + (size_t)h * T * vd;
        const float *qh = q + h * qk;
        for (s = 0; s < T; s++) {                       /* every frame */
            float a = 0.0f;
            for (e = 0; e < qk; e++)
                a += qh[e] * Kh[(size_t)s * qk + e];
            sc[s] = a * scale;
        }
        ref_softmax(sc, T);
        for (e = 0; e < vd; e++) {                      /* dot form, column walk */
            float acc = 0.0f;
            for (s = 0; s < T; s++)
                acc += sc[s] * Vh[(size_t)s * vd + e];
            o[h * vd + e] = acc;
        }
    }
}
