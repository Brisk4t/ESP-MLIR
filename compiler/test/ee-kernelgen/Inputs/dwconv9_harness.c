/* Host harness for dwconv9-matches-reference.test: runs the generated 9-tap
 * depthwise conv (ee-kernelgen's output, lowered to host code with upstream
 * MLIR -> LLVM) and the C reference ref_dwconv9 on the same random,
 * large-magnitude and all-zero inputs, and checks every output is
 * bit-identical. Exits non-zero on any mismatch.
 *
 * As for the 3x3 conv, the reference is built with -ffp-contract=fast (madd.s
 * on the S3): the generated kernel sums each frame's taps in the same order
 * with fused multiply-adds. It is also built without vectorization, as GCC
 * builds it for the S3 (see the .test file for why that matters here). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ref_conv.h"

/* MLIR's C interface for a ranked memref. */
typedef struct { float *allocated, *aligned; int64_t offset, sizes[3], strides[3]; } memref3;
typedef struct { float *allocated, *aligned; int64_t offset, sizes[2], strides[2]; } memref2;

void _mlir_ciface_ee_dwconv9_t25_c512(memref3 *, memref2 *, memref3 *);

static memref3 view3(float *p, int64_t a, int64_t b, int64_t c) {
    memref3 m = { p, p, 0, { a, b, c }, { b * c, c, 1 } };
    return m;
}
static memref2 view2(float *p, int64_t a, int64_t b) {
    memref2 m = { p, p, 0, { a, b }, { b, 1 } };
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

/* The whole sequence: frames x channels, 9 taps. */
static int check(const char *name, uint32_t frames, uint32_t channels,
                 void (*generated)(memref3 *, memref2 *, memref3 *), enum fill_kind kind) {
    size_t n = (size_t)frames * channels;
    float *g = malloc(n * 4), *dw = malloc(9 * channels * 4);
    float *want = malloc(n * 4), *got = malloc(n * 4);
    fill(g, n, kind);
    fill(dw, 9 * channels, kind == FILL_ZERO ? FILL_ZERO : FILL_RANDOM);
    /* Poison the generated kernel's output, so an element it never writes
     * shows up as a mismatch. */
    memset(got, 0xff, n * 4);

    ref_dwconv9(g, dw, frames, channels, want);
    memref3 input = view3(g, 1, frames, channels), output = view3(got, 1, frames, channels);
    memref2 filter = view2(dw, 9, channels);
    generated(&input, &filter, &output);

    size_t mismatches = 0;
    double max_diff = 0;
    for (size_t i = 0; i < n; i++) {
        if (memcmp(&want[i], &got[i], 4) != 0) {
            mismatches++;
            double d = fabs((double)want[i] - (double)got[i]);
            if (!(d <= max_diff)) max_diff = d;
        }
    }
    printf("%-22s %-6s %6zu outputs: %zu not bit-identical (max |diff| %g)\n", name,
           fill_name[kind], n, mismatches, max_diff);
    free(g); free(dw); free(want); free(got);
    return mismatches != 0;
}

int main(void) {
    int failures = 0;
    for (int kind = FILL_RANDOM; kind <= FILL_ZERO; kind++)
        failures += check("ee_dwconv9_t25_c512", 25, 512, _mlir_ciface_ee_dwconv9_t25_c512, kind);
    return failures != 0;
}
