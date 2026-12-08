#include "bench_mem.h"

#include "esp_heap_caps.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "sdkconfig.h"

#define CAP_INT (MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)
#define CAP_EXT MALLOC_CAP_SPIRAM

/* Static stack and TCB: creating and deleting the measuring task then never
 * touches the heaps being measured. */
static StackType_t  s_stack[CONFIG_BENCH_MEM_STACK];
static StaticTask_t s_tcb;
static int32_t      s_base_stack = -1;      /* stack an empty call uses */

typedef struct {
    void          (*fn)(void *);
    void           *arg;
    bench_memstat  *out;
    TaskHandle_t    parent;
} mem_job;

/* 16-byte aligned allocation in internal SRAM (BM_INT) or PSRAM (BM_EXT). */
void *bench_mem_alloc(size_t bytes, bench_mem mem)
{
    return heap_caps_aligned_alloc(16, bytes ? bytes : 1, mem == BM_INT ? CAP_INT : CAP_EXT);
}

/* Free a bench_mem_alloc allocation. */
void bench_mem_free(void *p)
{
    heap_caps_free(p);                      /* also frees aligned allocations */
}

/* Body of the measuring task: note free heap, run fn with the heap
 * low-water mark armed, then work out the peak heap it used (internal and
 * PSRAM), what it still holds, and how deep its stack went. Signals the
 * parent and suspends. */
static void mem_task(void *a)
{
    mem_job *j = (mem_job *)a;
    size_t   fi0, fe0, mi, me, fi1, fe1;

    fi0 = heap_caps_get_free_size(CAP_INT);             /* free before the call */
    fe0 = heap_caps_get_free_size(CAP_EXT);
    heap_caps_monitor_local_minimum_free_size_start();  /* watermark from now */
    j->fn(j->arg);
    mi = heap_caps_get_minimum_free_size(CAP_INT);      /* lowest free during it */
    me = heap_caps_get_minimum_free_size(CAP_EXT);
    heap_caps_monitor_local_minimum_free_size_stop();
    fi1 = heap_caps_get_free_size(CAP_INT);             /* free after it returned */
    fe1 = heap_caps_get_free_size(CAP_EXT);

    j->out->heap_int = (int32_t)(fi0 - mi);
    j->out->heap_ext = (int32_t)(fe0 - me);
    j->out->held     = (int32_t)((fi0 - fi1) + (fe0 - fe1));
    /* IDF stacks are byte-addressed: the high-water mark is in bytes */
    j->out->stack    = (int32_t)(sizeof(s_stack) - uxTaskGetStackHighWaterMark(NULL));

    xTaskNotifyGive(j->parent);
    vTaskSuspend(NULL);                     /* parent deletes us */
}

/* Run fn on a fresh task with a static stack (so the stack measurement
 * starts clean), same core, one priority up so it finishes before we
 * resume. Waits for it, then deletes it. */
static void run_on_task(void (*fn)(void *), void *arg, bench_memstat *out)
{
    mem_job      j = { fn, arg, out, xTaskGetCurrentTaskHandle() };
    TaskHandle_t h;

    /* Same core, one priority up: it runs to completion before we resume. */
    h = xTaskCreateStaticPinnedToCore(mem_task, "bench_mem", sizeof(s_stack), &j,
                                      uxTaskPriorityGet(NULL) + 1, s_stack, &s_tcb,
                                      xPortGetCoreID());
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
    vTaskDelete(h);                         /* suspended, not running: deleted at once */
}

/* An empty call, to measure the measuring task's own stack use. */
static void noop(void *arg) { (void)arg; }

/* Measure one call of fn. The first use measures an empty call, and that
 * baseline stack is subtracted from every result. */
void bench_mem_measure(void (*fn)(void *), void *arg, bench_memstat *out)
{
    if (s_base_stack < 0) {                 /* first use: what the harness itself costs */
        bench_memstat base;
        run_on_task(noop, NULL, &base);
        s_base_stack = base.stack;
    }
    run_on_task(fn, arg, out);
    out->stack -= s_base_stack;
}
