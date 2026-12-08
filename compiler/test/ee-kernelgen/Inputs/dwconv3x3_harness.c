/* Host harness for dwconv3x3-matches-reference.test: runs the generated
 * 3x3 depthwise kernels (ee-kernelgen's output, lowered to host code with
 * upstream MLIR -> LLVM) and the C reference ref_conv3x3_s2 on the same random,
 * large-magnitude and all-zero inputs, and checks every output is
 * bit-identical. Exits non-zero on any mismatch.
 *
 * Build the reference with FMA contraction (-ffp-contract=fast), as GCC
 * does for the S3 (madd.s): the generated kernel uses fused multiply-adds,
 * in the same order as the reference's loops. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ref_conv.h"

/* MLIR's C interface for a ranked memref. */
typedef struct { float *allocated, *aligned; int64_t offset, sizes[4], strides[4]; } memref4;
typedef struct { float *allocated, *aligned; int64_t offset, sizes[3], strides[3]; } memref3;

void _mlir_ciface_ee_dwconv3x3_s2_o17_w40_c128(memref4 *, memref3 *, memref4 *);
void _mlir_ciface_ee_dwconv3x3_s2_o8_w20_c128(memref4 *, memref3 *, memref4 *);

static memref4 view4(float *p, int64_t a, int64_t b, int64_t c, int64_t d) {
    memref4 m = { p, p, 0, { a, b, c, d }, { b * c * d, c * d, d, 1 } };
    return m;
}
static memref3 view3(float *p, int64_t a, int64_t b, int64_t c) {
    memref3 m = { p, p, 0, { a, b, c }, { b * c, c, 1 } };
    return m;
}

static uint32_t rng = 12345;
static float random_float(float scale) {
    rng = rng * 1664525u + 1013904223u;
    return ((float)(rng >> 8) / 16777216.0f * 2.0f - 1.0f) * scale;
}

enum fill_kind { FILL_RANDOM, FILL_LARGE, FILL_ZERO };
static const char *fill_name[] = { "random", "large", "zero" };

static void fill(float *p, size_t n, enum fill_kind kind) {
    for (size_t i = 0; i < n; i++)
        p[i] = kind == FILL_ZERO ? 0.0f : random_float(kind == FILL_LARGE ? 1e18f : 4.0f);
}

/* Output rows [o0, o0 + rows) of an image T rows tall, F wide. */
static int check(const char *name, uint32_t rows, uint32_t F, uint32_t T, uint32_t o0,
                 void (*generated)(memref4 *, memref3 *, memref4 *), enum fill_kind kind) {
    const uint32_t C = 128, in_rows = 2 * rows + 1, Fo = F / 2, i0 = 2 * o0 - 1;
    size_t n_in = (size_t)in_rows * F * C, n_out = (size_t)rows * Fo * C;
    float *x = malloc(n_in * 4), *k = malloc(9 * C * 4);
    float *want = malloc(n_out * 4), *got = malloc(n_out * 4);
    fill(x, n_in, kind);
    fill(k, 9 * C, kind == FILL_ZERO ? FILL_ZERO : FILL_RANDOM);
    /* Poison the generated kernel's output, so an element it never writes
     * shows up as a mismatch. */
    memset(got, 0xff, n_out * 4);

    ref_conv3x3_s2(k, x, i0, T, F, C, C, o0, rows, want, /*act=*/0);
    memref4 input = view4(x, 1, in_rows, F, C), output = view4(got, 1, rows, Fo, C);
    memref3 filter = view3(k, 3, 3, C);
    generated(&input, &filter, &output);

    size_t mismatches = 0;
    double max_diff = 0;
    for (size_t i = 0; i < n_out; i++) {
        if (memcmp(&want[i], &got[i], 4) != 0) {
            mismatches++;
            double d = fabs((double)want[i] - (double)got[i]);
            if (!(d <= max_diff)) max_diff = d;
        }
    }
    printf("%-34s %-6s %6zu outputs: %zu not bit-identical (max |diff| %g)\n", name,
           fill_name[kind], n_out, mismatches, max_diff);
    free(x); free(k); free(want); free(got);
    return mismatches != 0;
}

int main(void) {
    int failures = 0;
    for (int kind = FILL_RANDOM; kind <= FILL_ZERO; kind++) {
        /* Output rows [15, 32) from input rows [29, 64), then [8, 16) from
         * [15, 32), as in cases_conv.c. */
        failures += check("ee_dwconv3x3_s2_o17_w40_c128", 17, 40, 128, 15,
                          _mlir_ciface_ee_dwconv3x3_s2_o17_w40_c128, kind);
        failures += check("ee_dwconv3x3_s2_o8_w20_c128", 8, 20, 64, 8,
                          _mlir_ciface_ee_dwconv3x3_s2_o8_w20_c128, kind);
    }
    return failures != 0;
}
