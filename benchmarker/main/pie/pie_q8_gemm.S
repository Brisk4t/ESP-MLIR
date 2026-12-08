/* pie_q8_gemm.S - the inner loops of pie_q8_gemm (pie_quant.c).
 *
 * void pie_q8_block_dots(const int8_t *activation, const int8_t *weights,
 *                        uint32_t rows, uint32_t groups, int32_t *dots);
 *
 *   dots[row * groups + group] = sum over 128 j of
 *       activation[group * 128 + j] * weights[(row * groups + group) * 128 + j]
 *
 *   One frame's int8 activation against a block of decoded weight rows,
 *   stored back to back. Shaped after esp-dl's dl_tie728_dotprod_i8k8o16:
 *   ee.vmulas.s8.accx.ld.ip multiplies 16 pairs into ACCX and loads the next
 *   weights in the same instruction, so 16 multiply-adds cost two
 *   instructions; activation and weights ping-pong between q0/q2 and q1/q3
 *   so a load is never used by the instruction right after it. ACCX holds
 *   40 bits; a 128-term int8 dot is at most 128 * 127 * 127 < 2^31, so its
 *   low 32 bits (rur.accx_0) are the exact signed sum. rows, groups >= 1;
 *   both inputs 16-byte aligned.
 *
 * void pie_q8_decode2(const uint32_t *packed, const uint32_t *byte_to_levels,
 *                     int8_t *levels, uint32_t packed_words);
 * void pie_q8_decode4(const uint32_t *packed, const uint16_t *byte_to_levels,
 *                     int8_t *levels, uint32_t packed_words);
 *
 *   Unpack packed_words 32-bit words of 2-bit (4-bit) codebook indices into
 *   int8 levels through a 256-entry table: one packed byte becomes four
 *   (two) levels. One 32-bit load per four packed bytes, the bytes split
 *   with extui, in a zero-overhead loop. TIE728 has no vector gather (see
 *   esp-dl's dl_tie728_s8_lut.S), so the lookups stay scalar. packed,
 *   byte_to_levels and levels 4-byte aligned.
 */

    .section .iram1.pie_q8_block_dots, "ax", @progbits
    .global pie_q8_block_dots
    .type   pie_q8_block_dots, @function
    .balign 4
pie_q8_block_dots:
    /* a2 activation, a3 weights (advances through the whole block),
     * a4 rows, a5 groups, a6 dots */
    entry   sp, 32
.Lrow:
    mov     a7, a2                      /* this row's activation pointer */
    loopgtz a5, .Lgroups_end            /* one 128-term dot per iteration */
    ee.zero.accx
    ee.vld.128.ip q0, a7, 16                        /* x0 */
    ee.vld.128.ip q1, a3, 16                        /* w0 */
    ee.vld.128.ip q2, a7, 16                        /* x1 */
    ee.vmulas.s8.accx.ld.ip q3, a3, 16, q0, q1      /* x0 w0, load w1 */
    ee.vld.128.ip q0, a7, 16                        /* x2 */
    ee.vmulas.s8.accx.ld.ip q1, a3, 16, q2, q3      /* x1 w1, load w2 */
    ee.vld.128.ip q2, a7, 16                        /* x3 */
    ee.vmulas.s8.accx.ld.ip q3, a3, 16, q0, q1      /* x2 w2, load w3 */
    ee.vld.128.ip q0, a7, 16                        /* x4 */
    ee.vmulas.s8.accx.ld.ip q1, a3, 16, q2, q3      /* x3 w3, load w4 */
    ee.vld.128.ip q2, a7, 16                        /* x5 */
    ee.vmulas.s8.accx.ld.ip q3, a3, 16, q0, q1      /* x4 w4, load w5 */
    ee.vld.128.ip q0, a7, 16                        /* x6 */
    ee.vmulas.s8.accx.ld.ip q1, a3, 16, q2, q3      /* x5 w5, load w6 */
    ee.vld.128.ip q2, a7, 16                        /* x7 */
    ee.vmulas.s8.accx.ld.ip q3, a3, 16, q0, q1      /* x6 w6, load w7 */
    ee.vmulas.s8.accx q2, q3                        /* x7 w7 */
    rur.accx_0 a8
    s32i    a8, a6, 0
    addi    a6, a6, 4
.Lgroups_end:
    addi    a4, a4, -1
    bnez    a4, .Lrow
    retw
    .size pie_q8_block_dots, .-pie_q8_block_dots

    .section .iram1.pie_q8_decode2, "ax", @progbits
    .global pie_q8_decode2
    .type   pie_q8_decode2, @function
    .balign 4
pie_q8_decode2:
    /* a2 packed, a3 byte_to_levels (uint32 per byte), a4 levels, a5 words */
    entry   sp, 32
    loopnez a5, .Ldecode2_end
    l32i    a6, a2, 0
    addi    a2, a2, 4
    extui   a7, a6, 0, 8
    extui   a8, a6, 8, 8
    extui   a9, a6, 16, 8
    extui   a10, a6, 24, 8
    addx4   a7, a7, a3
    addx4   a8, a8, a3
    addx4   a9, a9, a3
    addx4   a10, a10, a3
    l32i    a7, a7, 0
    l32i    a8, a8, 0
    l32i    a9, a9, 0
    l32i    a10, a10, 0
    s32i    a7, a4, 0
    s32i    a8, a4, 4
    s32i    a9, a4, 8
    s32i    a10, a4, 12
    addi    a4, a4, 16
.Ldecode2_end:
    retw
    .size pie_q8_decode2, .-pie_q8_decode2

    .section .iram1.pie_q8_decode4, "ax", @progbits
    .global pie_q8_decode4
    .type   pie_q8_decode4, @function
    .balign 4
pie_q8_decode4:
    /* a2 packed, a3 byte_to_levels (uint16 per byte), a4 levels, a5 words */
    entry   sp, 32
    loopnez a5, .Ldecode4_end
    l32i    a6, a2, 0
    addi    a2, a2, 4
    extui   a7, a6, 0, 8
    extui   a8, a6, 8, 8
    extui   a9, a6, 16, 8
    extui   a10, a6, 24, 8
    addx2   a7, a7, a3
    addx2   a8, a8, a3
    addx2   a9, a9, a3
    addx2   a10, a10, a3
    l16ui   a7, a7, 0
    l16ui   a8, a8, 0
    l16ui   a9, a9, 0
    l16ui   a10, a10, 0
    slli    a8, a8, 16                  /* little endian: byte 1's levels go after byte 0's */
    or      a7, a7, a8
    slli    a10, a10, 16
    or      a9, a9, a10
    s32i    a7, a4, 0
    s32i    a9, a4, 4
    addi    a4, a4, 8
.Ldecode4_end:
    retw
    .size pie_q8_decode4, .-pie_q8_decode4
