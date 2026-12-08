#include "parallel_rows.h"

/* The default splitter: every row on the calling task. */
static void rows_serial(row_function function, void *context, uint32_t rows)
{
    function(context, 0, rows);
}

void (*parallel_rows)(row_function function, void *context, uint32_t rows) = rows_serial;
