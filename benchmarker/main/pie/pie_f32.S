/* pie_f32.S - float building blocks for the PIE kernels; see pie_f32.h.
 *
 * Register use follows pie_conv_px.S: ee.ldf.128 fD, fC, fB, fA loads the
 * four floats at the address into fA (lowest address) .. fD, and
 * ee.stf.128 stores the same way round. Every sum is one madd.s chain in the
 * reference's order, so results match it bit for bit.
 */

/* pie_tiles8_params byte offsets (pie_f32.h); keep in step. */
#define T_SCALARS     0
#define T_SCALAR_STEP 4
#define T_SCALAR_ROW  8
#define T_MATRIX      12
#define T_MATRIX_ROW  16
#define T_OUTPUT      20
#define T_OUTPUT_ROW  24
#define T_TERMS       28
#define T_TILES       32
#define T_ROWS        36
#define T_INITIAL     40

    .section .iram1.pie_f32_tiles8, "ax", @progbits
    .global pie_f32_tiles8
    .type   pie_f32_tiles8, @function
    .balign 4
pie_f32_tiles8:
    /* a2 params. a3 scalar row, a4 scalar step, a5 tiles left, a6 matrix,
     * a7 matrix row step - 16, a8 output, a9 output row, a10 terms,
     * a11 this tile's matrix column, a12 rows left, a13 initial (bits),
     * a14 scalar, a15 matrix */
    entry   sp, 32
    l32i    a3, a2, T_SCALARS
    l32i    a4, a2, T_SCALAR_STEP
    l32i    a6, a2, T_MATRIX
    l32i    a7, a2, T_MATRIX_ROW
    addi    a7, a7, -16                 /* .xp step after the .ip load */
    l32i    a9, a2, T_OUTPUT
    l32i    a10, a2, T_TERMS
    l32i    a12, a2, T_ROWS
    l32i    a13, a2, T_INITIAL
.Ltiles8_row:
    mov     a8, a9
    l32i    a5, a2, T_TILES
    mov     a11, a6
.Ltiles8_tile:
    wfr     f0, a13
    wfr     f1, a13
    wfr     f2, a13
    wfr     f3, a13
    wfr     f4, a13
    wfr     f5, a13
    wfr     f6, a13
    wfr     f7, a13
    mov     a14, a3
    mov     a15, a11
    loopnez a10, .Ltiles8_terms_end
    lsxp    f12, a14, a4                            /* this term's scalar */
    ee.ldf.128.ip f11, f10, f9, f8, a15, 16         /* matrix columns 0-3 */
    madd.s  f0, f12, f8
    madd.s  f1, f12, f9
    madd.s  f2, f12, f10
    madd.s  f3, f12, f11
    ee.ldf.128.xp f11, f10, f9, f8, a15, a7         /* columns 4-7, then the next row */
    madd.s  f4, f12, f8
    madd.s  f5, f12, f9
    madd.s  f6, f12, f10
    madd.s  f7, f12, f11
.Ltiles8_terms_end:
    ee.stf.128.ip f3, f2, f1, f0, a8, 16
    ee.stf.128.ip f7, f6, f5, f4, a8, 16
    addi    a11, a11, 32
    addi    a5, a5, -1
    bnez    a5, .Ltiles8_tile
    l32i    a14, a2, T_SCALAR_ROW
    add     a3, a3, a14
    l32i    a14, a2, T_OUTPUT_ROW
    add     a9, a9, a14
    addi    a12, a12, -1
    bnez    a12, .Ltiles8_row
    retw
    .size pie_f32_tiles8, .-pie_f32_tiles8

    .section .iram1.pie_f32_dots, "ax", @progbits
    .global pie_f32_dots
    .type   pie_f32_dots, @function
    .balign 4
pie_f32_dots:
    /* a2 query, a3 keys, a4 key step, a5 key count, a6 quads, a7 dots */
    entry   sp, 32
    movi    a14, 0
    srli    a8, a5, 2                   /* groups of four keys */
    beqz    a8, .Ldots_tail
.Ldots_four:
    mov     a9, a3                      /* key 0 .. key 3 */
    add     a10, a9, a4
    add     a11, a10, a4
    add     a12, a11, a4
    mov     a13, a2
    wfr     f0, a14
    wfr     f1, a14
    wfr     f2, a14
    wfr     f3, a14
    loopnez a6, .Ldots_four_end
    ee.ldf.128.ip f7, f6, f5, f4, a13, 16           /* query, 4 elements */
    ee.ldf.128.ip f11, f10, f9, f8, a9, 16          /* key 0 */
    ee.ldf.128.ip f15, f14, f13, f12, a10, 16       /* key 1 */
    madd.s  f0, f4, f8
    madd.s  f1, f4, f12
    madd.s  f0, f5, f9
    madd.s  f1, f5, f13
    madd.s  f0, f6, f10
    madd.s  f1, f6, f14
    madd.s  f0, f7, f11
    madd.s  f1, f7, f15
    ee.ldf.128.ip f11, f10, f9, f8, a11, 16         /* key 2 */
    ee.ldf.128.ip f15, f14, f13, f12, a12, 16       /* key 3 */
    madd.s  f2, f4, f8
    madd.s  f3, f4, f12
    madd.s  f2, f5, f9
    madd.s  f3, f5, f13
    madd.s  f2, f6, f10
    madd.s  f3, f6, f14
    madd.s  f2, f7, f11
    madd.s  f3, f7, f15
.Ldots_four_end:
    ssi     f0, a7, 0
    ssi     f1, a7, 4
    ssi     f2, a7, 8
    ssi     f3, a7, 12
    addi    a7, a7, 16
    slli    a15, a4, 2
    add     a3, a3, a15
    addi    a8, a8, -1
    bnez    a8, .Ldots_four
.Ldots_tail:
    extui   a8, a5, 0, 2                /* the last 0-3 keys, one at a time */
    beqz    a8, .Ldots_done
.Ldots_one:
    mov     a9, a3
    mov     a13, a2
    wfr     f0, a14
    loopnez a6, .Ldots_one_end
    ee.ldf.128.ip f7, f6, f5, f4, a13, 16
    ee.ldf.128.ip f11, f10, f9, f8, a9, 16
    madd.s  f0, f4, f8
    madd.s  f0, f5, f9
    madd.s  f0, f6, f10
    madd.s  f0, f7, f11
.Ldots_one_end:
    ssi     f0, a7, 0
    addi    a7, a7, 4
    add     a3, a3, a4
    addi    a8, a8, -1
    bnez    a8, .Ldots_one
.Ldots_done:
    retw
    .size pie_f32_dots, .-pie_f32_dots

    .section .iram1.pie_f32_mul, "ax", @progbits
    .global pie_f32_mul
    .type   pie_f32_mul, @function
    .balign 4
pie_f32_mul:
    /* a2 a, a3 b, a4 output, a5 quads */
    entry   sp, 32
    loopnez a5, .Lmul_end
    ee.ldf.128.ip f3, f2, f1, f0, a2, 16
    ee.ldf.128.ip f7, f6, f5, f4, a3, 16
    mul.s   f0, f0, f4
    mul.s   f1, f1, f5
    mul.s   f2, f2, f6
    mul.s   f3, f3, f7
    ee.stf.128.ip f3, f2, f1, f0, a4, 16
.Lmul_end:
    retw
    .size pie_f32_mul, .-pie_f32_mul

    .section .iram1.pie_f32_scale, "ax", @progbits
    .global pie_f32_scale
    .type   pie_f32_scale, @function
    .balign 4
pie_f32_scale:
    /* a2 input, a3 scale (pointer), a4 output, a5 quads */
    entry   sp, 32
    lsi     f8, a3, 0
    loopnez a5, .Lscale_end
    ee.ldf.128.ip f3, f2, f1, f0, a2, 16
    mul.s   f0, f0, f8
    mul.s   f1, f1, f8
    mul.s   f2, f2, f8
    mul.s   f3, f3, f8
    ee.stf.128.ip f3, f2, f1, f0, a4, 16
.Lscale_end:
    retw
    .size pie_f32_scale, .-pie_f32_scale

    .section .iram1.pie_fwht_first2, "ax", @progbits
    .global pie_fwht_first2
    .type   pie_fwht_first2, @function
    .balign 4
pie_fwht_first2:
    /* a2 x, a3 quads. Per quad x0..x3: len 1 pairs (0,1) (2,3), then
     * len 2 pairs (0,2) (1,3); each result is a + b or a - b as ref_fwht. */
    entry   sp, 32
    mov     a4, a2
    loopnez a3, .Lfirst2_end
    ee.ldf.128.ip f3, f2, f1, f0, a2, 16
    add.s   f4, f0, f1
    sub.s   f5, f0, f1
    add.s   f6, f2, f3
    sub.s   f7, f2, f3
    add.s   f0, f4, f6
    add.s   f1, f5, f7
    sub.s   f2, f4, f6
    sub.s   f3, f5, f7
    ee.stf.128.ip f3, f2, f1, f0, a4, 16
.Lfirst2_end:
    retw
    .size pie_fwht_first2, .-pie_fwht_first2

    .section .iram1.pie_fwht_stage, "ax", @progbits
    .global pie_fwht_stage
    .type   pie_fwht_stage, @function
    .balign 4
pie_fwht_stage:
    /* a2 x, a3 half_bytes, a4 blocks. Per block: a = x[j], b = x[j + half];
     * x[j] = a + b, x[j + half] = a - b. */
    entry   sp, 32
    srli    a5, a3, 4                   /* quads per half */
    slli    a10, a3, 1                  /* block bytes */
.Lstage_block:
    mov     a6, a2
    add     a7, a2, a3
    mov     a8, a6
    mov     a9, a7
    loopnez a5, .Lstage_quads_end
    ee.ldf.128.ip f3, f2, f1, f0, a6, 16
    ee.ldf.128.ip f7, f6, f5, f4, a7, 16
    add.s   f8, f0, f4
    add.s   f9, f1, f5
    add.s   f10, f2, f6
    add.s   f11, f3, f7
    sub.s   f12, f0, f4
    sub.s   f13, f1, f5
    sub.s   f14, f2, f6
    sub.s   f15, f3, f7
    ee.stf.128.ip f11, f10, f9, f8, a8, 16
    ee.stf.128.ip f15, f14, f13, f12, a9, 16
.Lstage_quads_end:
    add     a2, a2, a10
    addi    a4, a4, -1
    bnez    a4, .Lstage_block
    retw
    .size pie_fwht_stage, .-pie_fwht_stage
