#include "bench.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "esp_cpu.h"
#include "esp_rom_sys.h"
#include "esp_timer.h"
#include "sdkconfig.h"

#include "bench_cores.h"
#include "bench_data.h"
#include "bench_mem.h"
#include "ref_math.h"

#define BENCH_MIN_ITERS 3
#define WALL_LIMIT_US   10000000LL      /* the 32-bit cycle counter wraps after ~17 s */
#define MAX_VIEWS       (BENCH_MAX_BUFS + BENCH_MAX_OUTS)

typedef struct {
    bench_view v[MAX_VIEWS];
    uint32_t   n;
} golden;

static uint64_t s_samples[CONFIG_BENCH_ITERS];

/* ------------------------------------------------------------ case API */

/* Bytes per element of a buffer type. */
size_t bench_dtype_size(bench_dtype dt)
{
    switch (dt) {
    case BT_F32: case BT_I32: case BT_U32: return 4;
    case BT_F16: case BT_U16:              return 2;
    default:                               return 1;
    }
}

/* Allocate one of the case's kernel buffers (16-byte aligned, in SRAM or
 * PSRAM), fill it from the case's seed and record its role so the runner
 * knows what to restore, poison and compare. Counts toward io_bytes. */
void *bench_buf_add(bench_run *r, bench_dtype dt, size_t n, bench_mem mem,
                    bench_fill fill, bench_role role)
{
    size_t bytes = n * bench_dtype_size(dt);
    void  *p;

    if (r->n_buf >= BENCH_MAX_BUFS)
        return NULL;
    p = bench_mem_alloc(bytes, mem);
    if (!p)
        return NULL;
    bench_data_fill(p, dt, n, fill, &r->seed);
    r->buf[r->n_buf]  = p;
    r->len[r->n_buf]  = n;
    r->dt[r->n_buf]   = dt;
    r->role[r->n_buf] = role;
    r->n_buf++;
    r->io_bytes += bytes;
    return p;
}

/* Extra memory a case's init needs (weights, tables, quantised blobs).
 * Freed at teardown; counts toward io_bytes but is not compared. */
void *bench_alloc(bench_run *r, size_t bytes, bench_mem mem)
{
    void *p;
    if (r->n_own >= BENCH_MAX_OWN)
        return NULL;
    p = bench_mem_alloc(bytes, mem);
    if (!p)
        return NULL;
    r->own[r->n_own++] = p;
    r->io_bytes += bytes;
    return p;
}

/* Zeroed scratch for the case's own bookkeeping (calloc), freed at
 * teardown. Not counted as kernel memory. */
void *bench_user(bench_run *r, size_t bytes)
{
    r->user = calloc(1, bytes);                 /* harness bookkeeping, not counted */
    return r->user;
}

/* Register an extra output to compare, besides the spec's OUT / INOUT
 * buffers. Called from a case's collect hook. */
void bench_out_add(bench_run *r, const void *p, size_t n, bench_dtype dt)
{
    if (r->n_out >= BENCH_MAX_OUTS)
        return;
    r->out[r->n_out].p  = p;
    r->out[r->n_out].n  = n;
    r->out[r->n_out].dt = dt;
    r->n_out++;
}

/* --------------------------------------------------------- setup / prep */

/* FNV-1a over a string, continuing from h. */
static uint32_t hash_str(uint32_t h, const char *s)
{
    while (*s)                                  /* FNV-1a */
        h = (h ^ (uint8_t)*s++) * 0x01000193u;
    return h;
}

/* Build a case's run state: seed the data from the case's name and shape
 * (so every run, and ref vs pie, sees the same inputs), allocate and fill
 * the spec's buffers, run the case's init, then keep a pristine copy of
 * every INOUT buffer for prep() to restore. Returns -1 if memory runs out. */
static int setup(bench_run *r, const bench_case *bc)
{
    uint32_t i;

    memset(r, 0, sizeof(*r));
    r->bc   = bc;
    r->seed = hash_str(hash_str(0x811C9DC5u, bc->name), bc->shape) | 1u;  /* per-case data */
    for (i = 0; i < bc->n_bufs; i++) {
        const bench_buf_spec *s = &bc->bufs[i];
        if (!bench_buf_add(r, s->dt, s->n, s->mem, s->fill, s->role))
            return -1;
    }
    if (bc->init && bc->init(r) != 0)
        return -1;
    for (i = 0; i < r->n_buf; i++)              /* snapshot in/out buffers after init */
        if (r->role[i] == BR_INOUT) {
            size_t bytes = r->len[i] * bench_dtype_size(r->dt[i]);
            r->orig[i] = bench_mem_alloc(bytes, BM_EXT);   /* PSRAM; not part of io */
            if (!r->orig[i])
                return -1;
            memcpy(r->orig[i], r->buf[i], bytes);
        }
    return 0;
}

/* Undo setup: the case's fini, then free every buffer, copy and extra
 * allocation, and clear the run. */
static void teardown(bench_run *r)
{
    uint32_t i;
    if (r->bc && r->bc->fini)
        r->bc->fini(r);
    for (i = 0; i < r->n_buf; i++) {
        bench_mem_free(r->buf[i]);
        if (r->orig[i])
            bench_mem_free(r->orig[i]);
    }
    for (i = 0; i < r->n_own; i++)
        bench_mem_free(r->own[i]);
    free(r->user);
    memset(r, 0, sizeof(*r));
}

/* Before every call: restore in/out buffers; for correctness runs, poison
 * outputs so a kernel that skips an element cannot pass on stale data. */
static void prep(bench_run *r, int poison)
{
    uint32_t i;
    for (i = 0; i < r->n_buf; i++) {
        size_t bytes = r->len[i] * bench_dtype_size(r->dt[i]);
        if (r->role[i] == BR_INOUT)
            memcpy(r->buf[i], r->orig[i], bytes);
        else if (poison && r->role[i] == BR_OUT)
            memset(r->buf[i], r->dt[i] == BT_F32 ? 0xFF : 0xA5, bytes);   /* NaN for floats */
    }
    if (r->bc->reset)
        r->bc->reset(r);
}

/* ---------------------------------------------------------- correctness */

/* Collect the views to compare after a call: the spec's OUT and INOUT
 * buffers in order, then any the case registers in its collect hook. */
static uint32_t outputs(bench_run *r, bench_view *v)
{
    uint32_t i, n = 0;
    for (i = 0; i < r->n_buf; i++)              /* spec outputs, in order */
        if (r->role[i] == BR_OUT || r->role[i] == BR_INOUT) {
            v[n].p  = r->buf[i];
            v[n].n  = r->len[i];
            v[n].dt = r->dt[i];
            n++;
        }
    r->n_out = 0;
    if (r->bc->collect)                         /* plus whatever the case registers */
        r->bc->collect(r);
    for (i = 0; i < r->n_out; i++)
        v[n++] = r->out[i];
    return n;
}

/* Free the reference's saved outputs. */
static void golden_free(golden *g)
{
    uint32_t i;
    for (i = 0; i < g->n; i++)
        bench_mem_free((void *)g->v[i].p);
    g->n = 0;
}

/* Copy the reference's outputs into PSRAM as the golden result the PIE
 * and MLIR kernels are checked against. */
static int snapshot(bench_run *r, golden *g)
{
    bench_view v[MAX_VIEWS];
    uint32_t   i, n = outputs(r, v);

    g->n = 0;
    for (i = 0; i < n; i++) {
        size_t bytes = v[i].n * bench_dtype_size(v[i].dt);
        void  *c     = bench_mem_alloc(bytes, BM_EXT);
        if (!c)
            return -1;
        memcpy(c, v[i].p, bytes);
        g->v[i]   = v[i];
        g->v[i].p = c;
        g->n++;
    }
    return 0;
}

/* Element k of a view as a float, whatever its type, for comparing. */
static float elem(const bench_view *v, size_t k)
{
    switch (v->dt) {
    case BT_F32: return ((const float *)v->p)[k];
    case BT_F16: return ref_f16(((const uint16_t *)v->p)[k]);
    case BT_U16: return (float)((const uint16_t *)v->p)[k];
    case BT_I8:  return (float)((const int8_t *)v->p)[k];
    case BT_U8:  return (float)((const uint8_t *)v->p)[k];
    case BT_I32: return (float)((const int32_t *)v->p)[k];
    default:     return (float)((const uint32_t *)v->p)[k];
    }
}

/* Check a PIE or MLIR kernel's outputs against the golden copy. Records the largest
 * absolute difference and divides it by the largest reference magnitude
 * (rel). Any count/type mismatch, or NaN / inf on one side only, makes
 * both infinite. PASS when rel <= the case's tolerance. */
static void compare(bench_run *r, const golden *g, bench_result *res)
{
    bench_view v[MAX_VIEWS];
    uint32_t   n = outputs(r, v), i;
    float      max_abs = 0.0f, max_ref = 0.0f;
    int        bad = n != g->n;                         /* a missing output fails */
    size_t     k;

    for (i = 0; i < n && i < g->n; i++) {
        if (v[i].n != g->v[i].n || v[i].dt != g->v[i].dt) {
            bad = 1;
            continue;
        }
        for (k = 0; k < v[i].n; k++) {
            float a = elem(&g->v[i], k), b = elem(&v[i], k);
            if (isfinite(a) && fabsf(a) > max_ref)
                max_ref = fabsf(a);
            if (a == b || (isnan(a) && isnan(b)))       /* equal, or both left unwritten */
                continue;
            if (!isfinite(a) || !isfinite(b)) {         /* NaN / inf on one side only */
                bad = 1;
                continue;
            }
            if (fabsf(a - b) > max_abs)
                max_abs = fabsf(a - b);
        }
    }
    res->max_abs = bad ? INFINITY : max_abs;
    res->rel     = bad ? INFINITY
                 : max_ref > 0.0f ? max_abs / max_ref : (max_abs > 0.0f ? INFINITY : 0.0f);
    res->st      = res->rel <= r->bc->tol ? ST_PASS : ST_FAIL;
}

/* -------------------------------------------------------------- timing */

/* Time one call in CPU cycles. prep() runs first, untimed. Uses the
 * cycle counter, or wall time x MHz for calls long enough that the 32-bit
 * counter could have wrapped. */
static uint64_t once(bench_run *r, bench_impl impl, uint32_t mhz)
{
    uint32_t c0, c1;
    int64_t  t0, t1;

    prep(r, 0);                                 /* untimed */
    t0 = esp_timer_get_time();
    c0 = esp_cpu_get_cycle_count();
    r->bc->run(r, impl);
    c1 = esp_cpu_get_cycle_count();
    t1 = esp_timer_get_time();
    if (t1 - t0 >= WALL_LIMIT_US)               /* counter may have wrapped */
        return (uint64_t)(t1 - t0) * mhz;
    return (uint32_t)(c1 - c0);                 /* modular: right across one wrap */
}

/* qsort comparator for uint64_t, ascending. */
static int cmp_u64(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return x < y ? -1 : x > y;
}

/* Time one implementation. A warm-up call fills the caches and measures
 * how long a call takes; that sets the iteration count to fit the time
 * budget (CONFIG_BENCH_BUDGET_MS), between 3 and CONFIG_BENCH_ITERS. The
 * samples are sorted for the min and median. */
static void time_impl(bench_run *r, bench_impl impl, bench_time *t)
{
    uint32_t mhz    = esp_rom_get_cpu_ticks_per_us();
    uint64_t budget = (uint64_t)CONFIG_BENCH_BUDGET_MS * 1000u * mhz;
    uint64_t warm   = once(r, impl, mhz);       /* warms caches, sizes the run */
    uint64_t fit    = warm ? budget / warm : CONFIG_BENCH_ITERS;
    uint32_t iters  = fit < CONFIG_BENCH_ITERS ? (uint32_t)fit : CONFIG_BENCH_ITERS;
    uint32_t i;

    if (iters < BENCH_MIN_ITERS)
        iters = BENCH_MIN_ITERS;
    if (iters > CONFIG_BENCH_ITERS)             /* the sample buffer's size wins */
        iters = CONFIG_BENCH_ITERS;
    for (i = 0; i < iters; i++)
        s_samples[i] = once(r, impl, mhz);
    qsort(s_samples, iters, sizeof(s_samples[0]), cmp_u64);
    t->iters   = iters;
    t->cyc_min = s_samples[0];
    t->cyc_med = s_samples[iters / 2];
    t->us_min  = (float)t->cyc_min / (float)mhz;
    t->us_med  = (float)t->cyc_med / (float)mhz;
}

/* -------------------------------------------------------------- memory */

typedef struct {
    bench_run *r;
    bench_impl impl;
} mem_job;

/* bench_mem_measure callback: run the case's kernel once. */
static void mem_call(void *arg)
{
    mem_job *j = (mem_job *)arg;
    j->r->bc->run(j->r, j->impl);
}

/* Measure one implementation's stack and heap use for a single call. Runs
 * single-core so every row executes on the measured task's stack. */
static void mem_impl(bench_run *r, bench_impl impl, bench_memstat *m)
{
    mem_job j    = { r, impl };
    int     dual = bench_cores_is_dual();

    prep(r, 0);                                 /* outside the measured task */
    bench_cores_dual(0);                        /* all rows on the measured stack */
    bench_mem_measure(mem_call, &j, m);
    bench_cores_dual(dual);
}

/* -------------------------------------------------------------- runner */

/* Whether the case has a kernel for impl. The reference always exists; the
 * others are there when their symbol is linked. */
static int has_impl(const bench_case *bc, bench_impl impl)
{
    switch (impl) {
    case IMPL_PIE:  return bc->pie != NULL;
    case IMPL_MLIR: return bc->mlir != NULL;
    default:        return 1;
    }
}

/* Run one case end to end. Setup; run the reference once to get the
 * golden outputs, then the PIE and MLIR kernels (those linked) to compare
 * against them; then measure memory and time for each implementation that
 * can run; teardown. Results go into res[IMPL_REF .. IMPL_MLIR]. */
void bench_run_case(const bench_case *bc, bench_result res[IMPL_N])
{
    static bench_run r;                         /* ~0.6 KB: off the task stack */
    golden           g = { .n = 0 };
    int              impl;

    memset(res, 0, sizeof(bench_result) * IMPL_N);
    if (setup(&r, bc) != 0) {
        for (impl = 0; impl < IMPL_N; impl++)
            res[impl].st = ST_SETUP_FAIL;
        teardown(&r);
        return;
    }
    for (impl = 0; impl < IMPL_N; impl++) {
        if (impl == IMPL_REF)
            res[impl].st = ST_OK;
        else
            res[impl].st = has_impl(bc, (bench_impl)impl) ? ST_PASS : ST_UNIMPL;
        res[impl].io_bytes = (uint32_t)r.io_bytes;
    }

    /* Correctness: the reference's outputs are the golden copy, and every
     * other kernel linked is checked against them. */
    prep(&r, 1);
    bc->run(&r, IMPL_REF);
    if (snapshot(&r, &g) != 0) {
        for (impl = IMPL_REF + 1; impl < IMPL_N; impl++)
            if (res[impl].st != ST_UNIMPL)
                res[impl].st = ST_SETUP_FAIL;
    }
    else {
        for (impl = IMPL_REF + 1; impl < IMPL_N; impl++)
            if (res[impl].st != ST_UNIMPL) {
                prep(&r, 1);
                bc->run(&r, (bench_impl)impl);
                compare(&r, &g, &res[impl]);
            }
    }
    golden_free(&g);

    for (impl = 0; impl < IMPL_N; impl++) {
        if (res[impl].st == ST_UNIMPL || res[impl].st == ST_SETUP_FAIL)
            continue;
        mem_impl(&r, (bench_impl)impl, &res[impl].m);
        time_impl(&r, (bench_impl)impl, &res[impl].t);
    }
    teardown(&r);
}
