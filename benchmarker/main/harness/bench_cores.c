#include "bench_cores.h"

#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"

#include "parallel_rows.h"

/* Core 1 takes the upper half of every row range. */
static SemaphoreHandle_t s_go, s_done;
static row_function      s_fn;
static void             *s_ctx;
static uint32_t          s_r0, s_r1;
static void            (*s_serial)(row_function, void *, uint32_t);   /* the default */

/* Core 1's worker: waits for a half of a row range, runs it, signals done. */
static void worker_task(void *arg)
{
    (void)arg;
    for (;;) {
        xSemaphoreTake(s_go, portMAX_DELAY);    /* wait for a half */
        s_fn(s_ctx, s_r0, s_r1);
        xSemaphoreGive(s_done);
    }
}

/* parallel_rows replacement: core 1 runs rows [half, nrows) while this
 * core runs [0, half), then waits for core 1. Fewer than 4 rows run here
 * alone, since the handoff would cost more than it saves. */
static void rows_dual_core(row_function fn, void *ctx, uint32_t nrows)
{
    uint32_t half = nrows / 2;
    if (half < 2 || !s_go) {                    /* too few rows to be worth a handoff */
        fn(ctx, 0, nrows);
        return;
    }
    s_fn  = fn;
    s_ctx = ctx;
    s_r0  = half;
    s_r1  = nrows;
    xSemaphoreGive(s_go);                       /* core 1: [half, nrows) */
    fn(ctx, 0, half);                           /* this core: [0, half) */
    xSemaphoreTake(s_done, portMAX_DELAY);
}

/* Remember the single-core parallel_rows and start the core 1
 * worker. Call once before any case runs. */
void bench_cores_init(void)
{
    s_serial = parallel_rows;
    s_go     = xSemaphoreCreateBinary();
    s_done   = xSemaphoreCreateBinary();
    xTaskCreatePinnedToCore(worker_task, "row_worker", 16384, NULL,
                            configMAX_PRIORITIES - 2, NULL, 1);
}

/* Switch row splitting between both cores (on) and one (off). */
void bench_cores_dual(int on)
{
    parallel_rows = on ? rows_dual_core : s_serial;
}

/* 1 if row splitting currently uses both cores. */
int bench_cores_is_dual(void)
{
    return parallel_rows == rows_dual_core;
}
