#include "ref_quant.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "parallel_rows.h"
#include "ref_math.h"

#ifdef ESP_PLATFORM
#include "esp_heap_caps.h"
#define ALLOCATE_SRAM(bytes)  heap_caps_malloc((bytes), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)
#define ALLOCATE_PSRAM(bytes) heap_caps_malloc((bytes), MALLOC_CAP_SPIRAM)
#define RELEASE(pointer)      heap_caps_free(pointer)
#else
#define ALLOCATE_SRAM(bytes)  malloc(bytes)
#define ALLOCATE_PSRAM(bytes) malloc(bytes)
#define RELEASE(pointer)      free(pointer)
#endif

#define BATCH_SRAM_BYTES (64 * 1024)    /* a bigger batch goes to PSRAM */
#define TILE_BYTES       (32 * 1024)    /* activation tile in SRAM */

static void *align16(void *pointer)
{
    return (void *)(((uintptr_t)pointer + 15) & ~(uintptr_t)15);
}

/* Round half away from zero with the FPU's float -> int conversion. */
static inline int8_t round_to_int8(float value)
{
    return (int8_t)(int)(value + (value >= 0.0f ? 0.5f : -0.5f));
}

/* Butterflies of growing width: each pair (a, b) becomes (a + b, a - b). */
HOT_CODE void ref_fwht(float *x, uint32_t n)
{
    uint32_t half, block, index;
    for (half = 1; half < n; half <<= 1)
        for (block = 0; block < n; block += half << 1)
            for (index = block; index < block + half; index++) {
                float a = x[index], b = x[index + half];
                x[index]        = a + b;
                x[index + half] = a - b;
            }
}

/* Sum of 128 int8 products; at most 2^21 in magnitude. */
static HOT_CODE int32_t dot128(const int8_t *a, const int8_t *b)
{
    int32_t  sum = 0;
    uint32_t index;
    for (index = 0; index < Q8_GROUP; index++)
        sum += (int32_t)a[index] * b[index];
    return sum;
}

HOT_CODE void ref_q8_block_dots(const int8_t *activation, const int8_t *weights, uint32_t rows,
                                uint32_t groups, int32_t *dots)
{
    uint32_t row, group;
    for (row = 0; row < rows; row++)
        for (group = 0; group < groups; group++)
            dots[row * groups + group] =
                dot128(weights + ((size_t)row * groups + group) * Q8_GROUP,
                       activation + (size_t)group * Q8_GROUP);
}

/* -------------------------------------------------------- input batches */

int q8_batch_allocate(const q8_tensor *tensor, uint32_t frames, q8_batch *batch)
{
    uint32_t padded_columns = q8_padded_columns(tensor), groups = padded_columns / Q8_GROUP;
    size_t   bytes = (size_t)frames * (padded_columns + groups * sizeof(float)) + 32;

    /* SRAM when it fits: every weight row reads the whole batch. */
    batch->memory = bytes <= BATCH_SRAM_BYTES ? ALLOCATE_SRAM(bytes) : NULL;
    if (!batch->memory)
        batch->memory = ALLOCATE_PSRAM(bytes);
    if (!batch->memory)
        return -1;
    batch->values         = (int8_t *)align16(batch->memory);
    batch->scales         = (float *)align16(batch->values + (size_t)frames * padded_columns);
    batch->frames         = frames;
    batch->padded_columns = padded_columns;
    return 0;
}

void q8_batch_free(q8_batch *batch)
{
    if (batch->memory)
        RELEASE(batch->memory);
    batch->memory = NULL;
}

/* Per input row and group: zero-pad, rotate, scale to orthonormal, then
 * quantise to int8 with the group's own scale. */
int ref_q8_prepare(const q8_tensor *tensor, const float *input, uint32_t frames, q8_batch *batch)
{
    uint32_t columns = tensor->columns, groups = q8_padded_columns(tensor) / Q8_GROUP;
    uint32_t frame, group, index;
    float    block[Q8_GROUP];

    if (q8_batch_allocate(tensor, frames, batch) != 0)
        return -1;
    for (frame = 0; frame < frames; frame++)
        for (group = 0; group < groups; group++) {
            int8_t *quantized =
                batch->values + (size_t)frame * batch->padded_columns + group * Q8_GROUP;
            float peak = 0.0f, step, inverse_step;
            for (index = 0; index < Q8_GROUP; index++) {
                uint32_t column = group * Q8_GROUP + index;
                block[index] = column < columns ? input[(size_t)frame * columns + column] : 0.0f;
            }
            ref_fwht(block, Q8_GROUP);
            for (index = 0; index < Q8_GROUP; index++) {
                block[index] *= 0.08838834764831845f;   /* 1/sqrt(128) */
                if (fabsf(block[index]) > peak)
                    peak = fabsf(block[index]);
            }
            step         = peak > 0.0f ? peak / 127.0f : 1.0f;
            inverse_step = 1.0f / step;
            for (index = 0; index < Q8_GROUP; index++)
                quantized[index] = round_to_int8(block[index] * inverse_step);
            batch->scales[(size_t)frame * groups + group] = step;
        }
    return 0;
}

/* ---------------------------------------------------------------- matmul */

typedef struct {
    const q8_tensor *tensor;
    const int8_t    *values;            /* [frames][padded_columns] */
    const float     *scales;            /* [frames][groups] */
    float           *output;            /* [frames][tensor->rows] */
    uint32_t         frames;
    int8_t          *decoded_row[2];    /* one per core */
    int8_t           levels[16];        /* codebook as int8 */
    float            level_to_codebook;
} gemm_context;

/* Weight rows [row_begin, row_end): decode each row to int8 levels, then per
 * frame add up norm * scale * integer dot over its groups. */
static HOT_CODE void gemm_rows(void *context, uint32_t row_begin, uint32_t row_end)
{
    const gemm_context *gemm           = (const gemm_context *)context;
    const q8_tensor    *tensor         = gemm->tensor;
    uint32_t            padded_columns = q8_padded_columns(tensor);
    uint32_t            groups         = padded_columns / Q8_GROUP;
    uint32_t            row_bytes      = q8_row_bytes(tensor);
    uint32_t            bits           = tensor->bits, mask = (1u << bits) - 1u;
    int8_t             *weights        = gemm->decoded_row[row_begin == 0 ? 0 : 1];
    float               norms[Q8_MAX_GROUPS];
    uint32_t            row, frame, group, byte, shift;

    for (row = row_begin; row < row_end; row++) {
        const uint8_t *packed  = tensor->packed + (size_t)row * row_bytes;
        int8_t        *decoded = weights;
        for (byte = 0; byte < row_bytes; byte++)        /* LSB first */
            for (shift = 0; shift < 8; shift += bits)
                *decoded++ = gemm->levels[(packed[byte] >> shift) & mask];
        for (group = 0; group < groups; group++)
            norms[group] =
                ref_f16(tensor->norms[(size_t)row * groups + group]) * gemm->level_to_codebook;
        for (frame = 0; frame < gemm->frames; frame++) {
            const int8_t *values = gemm->values + (size_t)frame * padded_columns;
            const float  *scales = gemm->scales + (size_t)frame * groups;
            float         sum    = 0.0f;
            for (group = 0; group < groups; group++)
                sum += norms[group] * scales[group] *
                       (float)dot128(weights + group * Q8_GROUP, values + group * Q8_GROUP);
            gemm->output[(size_t)frame * tensor->rows + row] = sum;
        }
    }
}

void ref_q8_gemm(const q8_tensor *tensor, const q8_batch *batch, float *output)
{
    uint32_t     padded_columns = batch->padded_columns, groups = padded_columns / Q8_GROUP;
    uint32_t     level_count = 1u << tensor->bits, tile_frames, first_frame, index;
    float        codebook_max = 0.0f, codebook_to_level;
    size_t       tile_bytes = 0;
    uint8_t     *memory;
    gemm_context gemm;

    /* A batch too big for the data cache runs in tiles copied to SRAM, since
     * every weight row reads all of it. */
    tile_frames = batch->frames;
    if ((size_t)batch->frames * padded_columns > TILE_BYTES) {
        tile_frames = TILE_BYTES / padded_columns;
        tile_bytes  = (size_t)tile_frames * (padded_columns + groups * sizeof(float));
    }
    memory = (uint8_t *)ALLOCATE_SRAM(16 + 2 * (size_t)padded_columns + tile_bytes);
    if (!memory)
        abort();                                /* no result to compare against */
    gemm.decoded_row[0] = (int8_t *)align16(memory);
    gemm.decoded_row[1] = gemm.decoded_row[0] + padded_columns;

    for (index = 0; index < level_count; index++)   /* codebook -> int8 levels */
        if (fabsf(tensor->codebook[index]) > codebook_max)
            codebook_max = fabsf(tensor->codebook[index]);
    codebook_to_level = 127.0f / codebook_max;
    for (index = 0; index < level_count; index++)
        gemm.levels[index] = round_to_int8(tensor->codebook[index] * codebook_to_level);
    gemm.level_to_codebook = 1.0f / codebook_to_level;
    gemm.tensor            = tensor;

    for (first_frame = 0; first_frame < batch->frames; first_frame += tile_frames) {
        gemm.values = batch->values + (size_t)first_frame * padded_columns;
        gemm.scales = batch->scales + (size_t)first_frame * groups;
        gemm.output = output + (size_t)first_frame * tensor->rows;
        gemm.frames = batch->frames - first_frame < tile_frames ? batch->frames - first_frame
                                                                : tile_frames;
        if (tile_bytes) {
            int8_t *tile_values = gemm.decoded_row[1] + padded_columns;
            float  *tile_scales =
                (float *)(void *)(tile_values + (size_t)tile_frames * padded_columns);
            memcpy(tile_values, gemm.values, (size_t)gemm.frames * padded_columns);
            memcpy(tile_scales, gemm.scales, (size_t)gemm.frames * groups * sizeof(float));
            gemm.values = tile_values;
            gemm.scales = tile_scales;
        }
        parallel_rows(gemm_rows, &gemm, tensor->rows);
    }
    RELEASE(memory);
}
