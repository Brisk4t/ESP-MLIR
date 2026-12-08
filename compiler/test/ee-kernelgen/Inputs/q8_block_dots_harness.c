/* Host harness for q8-block-dots-matches-reference.test: runs the generated
 * int8 block dots (ee-kernelgen's output, lowered to host code with
 * upstream MLIR -> LLVM) and the computation pie_q8_block_dots
 * (benchmarker/main/pie/pie_q8_gemm.S) documents, on the same inputs,
 * and checks every dot is identical. Exits non-zero on any mismatch.
 *
 * The inputs: random int8; every value at -128, the largest sums
 * (128 * 128 * 128 = 2^21; the matmul's levels and activations stop at
 * +-127, so this is past anything it feeds the kernel); activation -128
 * against weights 127, the most negative sums; and all zero. The sums are
 * exact integers, so "identical" is the only acceptable result. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ROWS       16
#define GROUPS     4
#define GROUP_SIZE 128

/* MLIR's C interface for a ranked memref. */
typedef struct { int8_t *allocated, *aligned; int64_t offset, sizes[2], strides[2]; } memref2_i8;
typedef struct { int8_t *allocated, *aligned; int64_t offset, sizes[3], strides[3]; } memref3_i8;
typedef struct { int32_t *allocated, *aligned; int64_t offset, sizes[2], strides[2]; } memref2_i32;

void _mlir_ciface_ee_q8_block_dots_r16_g4(memref2_i8 *, memref3_i8 *, memref2_i32 *);

/* pie_q8_block_dots, as its header comment states it:
 *   dots[row * groups + group] = sum over 128 j of
 *       activation[group * 128 + j] * weights[(row * groups + group) * 128 + j] */
static void reference_block_dots(const int8_t *activation, const int8_t *weights, uint32_t rows,
                                 uint32_t groups, int32_t *dots) {
    for (uint32_t row = 0; row < rows; row++)
        for (uint32_t group = 0; group < groups; group++) {
            const int8_t *x = activation + (size_t)group * GROUP_SIZE;
            const int8_t *w = weights + ((size_t)row * groups + group) * GROUP_SIZE;
            int32_t sum = 0;
            for (uint32_t j = 0; j < GROUP_SIZE; j++)
                sum += (int32_t)x[j] * w[j];
            dots[row * groups + group] = sum;
        }
}

static uint32_t rng = 12345;
static int8_t random_int8(void) {
    rng = rng * 1664525u + 1013904223u;
    return (int8_t)(rng >> 24);
}

enum fill_kind { FILL_RANDOM, FILL_MINIMUM, FILL_OPPOSITE, FILL_ZERO };
static const char *fill_name[] = { "random", "minimum", "opposite", "zero" };

/* FILL_OPPOSITE: the activation is all -128 and the weights all 127. */
static void fill(int8_t *p, size_t n, enum fill_kind kind, int is_weights) {
    for (size_t i = 0; i < n; i++) {
        switch (kind) {
        case FILL_RANDOM:   p[i] = random_int8(); break;
        case FILL_MINIMUM:  p[i] = -128; break;
        case FILL_OPPOSITE: p[i] = is_weights ? 127 : -128; break;
        case FILL_ZERO:     p[i] = 0; break;
        }
    }
}

static int check(enum fill_kind kind) {
    /* 16-byte aligned, as on the S3 (the host code doesn't need it, but the
     * buffers are then laid out as the kernel's callers lay them out). */
    static int8_t activation[GROUPS * GROUP_SIZE] __attribute__((aligned(16)));
    static int8_t weights[ROWS * GROUPS * GROUP_SIZE] __attribute__((aligned(16)));
    static int32_t want[ROWS * GROUPS], got[ROWS * GROUPS];
    fill(activation, sizeof activation, kind, 0);
    fill(weights, sizeof weights, kind, 1);
    /* Poison the generated kernel's output, so a dot it never writes shows
     * up as a mismatch. */
    memset(got, 0xa5, sizeof got);

    reference_block_dots(activation, weights, ROWS, GROUPS, want);
    memref2_i8 activation_view = { activation, activation, 0, { GROUPS, GROUP_SIZE },
                                   { GROUP_SIZE, 1 } };
    memref3_i8 weights_view = { weights, weights, 0, { ROWS, GROUPS, GROUP_SIZE },
                                { GROUPS * GROUP_SIZE, GROUP_SIZE, 1 } };
    memref2_i32 dots_view = { got, got, 0, { ROWS, GROUPS }, { GROUPS, 1 } };
    _mlir_ciface_ee_q8_block_dots_r16_g4(&activation_view, &weights_view, &dots_view);

    size_t mismatches = 0;
    int32_t smallest = INT32_MAX, largest = INT32_MIN;
    for (size_t i = 0; i < ROWS * GROUPS; i++) {
        mismatches += want[i] != got[i];
        if (want[i] < smallest) smallest = want[i];
        if (want[i] > largest) largest = want[i];
    }
    printf("ee_q8_block_dots_r16_g4 %-8s %d dots: %zu differ (reference range %d .. %d)\n",
           fill_name[kind], ROWS * GROUPS, mismatches, (int)smallest, (int)largest);
    return mismatches != 0;
}

int main(void) {
    int failures = 0;
    for (int kind = FILL_RANDOM; kind <= FILL_ZERO; kind++)
        failures += check((enum fill_kind)kind);
    return failures != 0;
}
