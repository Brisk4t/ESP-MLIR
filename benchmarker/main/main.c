/* ESP32-S3 kernel benchmark: a plain C reference beside a hand-written PIE
 * version and, where compiler/ generated one, the MLIR kernel, timed,
 * memory-profiled and checked.
 *
 * Waits on the console (UART0) for a command, then runs and prints to it:
 *   start [filter]   run every case whose "group/op" contains filter
 *                    (no filter: CONFIG_BENCH_FILTER)
 *   ping             reply "BENCH READY"
 * tools/kernel_bench.py drives this and charts the results. See ../README.md.
 */
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "sdkconfig.h"

#include "bench.h"
#include "bench_cores.h"
#include "bench_report.h"
#include "cases.h"

#define CMD_MAX 96      /* longest command line kept; the rest is dropped */

static const bench_suite *const SUITES[] = {
    &bench_suite_conv, &bench_suite_act, &bench_suite_norm, &bench_suite_attn,
    &bench_suite_linear,
};

#define N_SUITES (sizeof(SUITES) / sizeof(SUITES[0]))

/* 1 if the case's "group/op" contains filter; an empty filter selects all. */
static int selected(const bench_case *bc, const char *filter)
{
    char key[96];
    if (!filter[0])
        return 1;
    snprintf(key, sizeof(key), "%s/%s", bc->group, bc->name);   /* "group/op" */
    return strstr(key, filter) != NULL;
}

/* One full pass over the selected cases. */
static void run_all(const char *filter)
{
    static bench_result res[IMPL_N];
    uint32_t            s, i, n_cases = 0, n_pie = 0, n_mlir = 0, k = 0;

    for (s = 0; s < N_SUITES; s++)              /* count what will run */
        for (i = 0; i < SUITES[s]->n; i++)
            if (selected(&SUITES[s]->cases[i], filter)) {
                n_cases++;
                n_pie += SUITES[s]->cases[i].pie != NULL;
                n_mlir += SUITES[s]->cases[i].mlir != NULL;
            }
    bench_report_header(n_cases, n_pie, n_mlir, filter);

    for (s = 0; s < N_SUITES; s++)
        for (i = 0; i < SUITES[s]->n; i++) {
            const bench_case *bc = &SUITES[s]->cases[i];
            if (!selected(bc, filter))
                continue;
            bench_report_begin(++k, n_cases, bc);   /* progress, before the slow part */
            bench_run_case(bc, res);
            bench_report_case(bc, res);
        }
    bench_report_summary();
}

/* Block until the console delivers a line; returns it without the newline. */
static void read_line(char *buf, size_t cap)
{
    size_t len = 0;
    char   c;

    for (;;) {
        if (read(STDIN_FILENO, &c, 1) != 1) {   /* nothing waiting: stdin is non-blocking */
            vTaskDelay(pdMS_TO_TICKS(20));
            continue;
        }
        if (c == '\r' || c == '\n')             /* IDF turns the terminal's CR into LF */
            break;
        if (c < ' ' || c > '~')                 /* line noise (NULs on reset): a leading NUL */
            continue;                           /* would make the line look empty */
        if (len < cap - 1)
            buf[len++] = c;
    }
    buf[len] = '\0';
}

/* The benchmark task: set up, announce BENCH READY, then serve commands
 * from the console forever. */
static void bench_task(void *arg)
{
    char line[CMD_MAX];
    (void)arg;

    fcntl(STDIN_FILENO, F_SETFL, fcntl(STDIN_FILENO, F_GETFL) | O_NONBLOCK);
    bench_cores_init();
#ifdef CONFIG_BENCH_DUAL_CORE
    bench_cores_dual(1);
#endif
    bench_report_ready();

    for (;;) {
        read_line(line, sizeof(line));
        if (!line[0])                           /* bare enter, or LF after a CR */
            continue;
        if (!strcmp(line, "ping")) {
            bench_report_ready();
        }
        else if (!strncmp(line, "start", 5) && (line[5] == '\0' || line[5] == ' ')) {
            const char *f = line[5] ? line + 6 : CONFIG_BENCH_FILTER;   /* text after "start " */
            run_all(f);
            bench_report_ready();               /* ready for the next run */
        }
        else {
            printf("BENCH ERR unknown command \"%s\"\n", line);
            bench_report_ready();
        }
    }
}

/* Start the benchmark task on core 0, below the row worker on core 1. */
void app_main(void)
{
    xTaskCreatePinnedToCore(bench_task, "bench", CONFIG_BENCH_TASK_STACK, NULL,
                            configMAX_PRIORITIES - 3, NULL, 0);
}
