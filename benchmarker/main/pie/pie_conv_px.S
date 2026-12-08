/* pie_conv_px.S - one output pixel of a depthwise-style float conv, for
 * pie_conv.c. Shaped after esp-dl's dl_xtensa_s16_depthwise_conv2d.S.
 *
 * void pie_conv_px_dw (const float *input, const float *weights,
 *                      const pie_conv_prm *params, float *output);
 * void pie_conv_px_fan(const float *input, const float *weights,
 *                      const pie_conv_prm *params, float *output);
 *
 * output[channel] = sum over the params->tap_rows x params->tap_cols taps of
 *   input_tap[channel] * weight_tap[channel]   (dw: depthwise), or
 *   input_tap[0]       * weight_tap[channel]   (fan: one input channel
 *                                               fanned out to all outputs),
 * for channel < 8 * params->channel_groups. Taps run row by row; input and
 * weights point at the first valid tap, and the byte strides in params step
 * between them:
 *
 *   params->input_col_stride   next tap in the row (dw: minus the 16 bytes
 *                              ee.ldf.128.ip already stepped)
 *   params->input_row_stride   end of one tap row to the start of the next
 *   params->weight_col_stride, params->weight_row_stride   the same for weights
 *
 * PIE has no float lanes, so the sums are the FPU's madd.s. What PIE adds
 * is ee.ldf.128 / ee.stf.128: four floats between memory and f registers
 * per instruction. Eight channels at a time: accumulators f0-f7, input in
 * f8-f11, weights in f12-f15, the taps in a zero-overhead loop per tap row.
 * input (dw only), weights and output must be 16-byte aligned; tap_rows and
 * tap_cols >= 1.
 */

/* Byte offsets of the pie_conv_prm fields in pie_conv.c; keep in step with
 * its field order. */
#define P_GROUPS 0      /* channel_groups */
#define P_ROWS   4      /* tap_rows */
#define P_COLS   8      /* tap_cols */
#define P_X_COL  12     /* input_col_stride */
#define P_X_ROW  16     /* input_row_stride */
#define P_W_COL  20     /* weight_col_stride */
#define P_W_ROW  24     /* weight_row_stride */

.macro pie_conv_px name, fan
    .section .iram1.\name, "ax", @progbits
    .global \name
    .type \name, @function
    .align 4
\name:
    /* a2 input, a3 weights, a4 params, a5 output */
    entry   sp, 32
    l32i    a6, a4, P_GROUPS
    l32i    a8, a4, P_COLS
    l32i    a9, a4, P_X_COL
    l32i    a10, a4, P_X_ROW
    l32i    a11, a4, P_W_COL
    l32i    a12, a4, P_W_ROW
    movi    a7, 0
1:                                      /* per group of 8 channels */
    wfr     f0, a7
    wfr     f1, a7
    wfr     f2, a7
    wfr     f3, a7
    wfr     f4, a7
    wfr     f5, a7
    wfr     f6, a7
    wfr     f7, a7
    mov     a13, a2                     /* current input tap */
    mov     a14, a3                     /* current weight tap */
    l32i    a15, a4, P_ROWS
2:                                      /* per tap row */
    loopnez a8, 3f
.if \fan
    lsxp    f8, a13, a9                 /* the one input channel */
    ee.ldf.128.ip f15, f14, f13, f12, a14, 16
    madd.s  f0, f8, f12
    madd.s  f1, f8, f13
    madd.s  f2, f8, f14
    madd.s  f3, f8, f15
    ee.ldf.128.xp f15, f14, f13, f12, a14, a11
    madd.s  f4, f8, f12
    madd.s  f5, f8, f13
    madd.s  f6, f8, f14
    madd.s  f7, f8, f15
.else
    ee.ldf.128.ip f11, f10, f9, f8, a13, 16
    ee.ldf.128.ip f15, f14, f13, f12, a14, 16
    madd.s  f0, f8, f12
    madd.s  f1, f9, f13
    madd.s  f2, f10, f14
    madd.s  f3, f11, f15
    ee.ldf.128.xp f11, f10, f9, f8, a13, a9
    ee.ldf.128.xp f15, f14, f13, f12, a14, a11
    madd.s  f4, f8, f12
    madd.s  f5, f9, f13
    madd.s  f6, f10, f14
    madd.s  f7, f11, f15
.endif
3:
    add     a13, a13, a10
    add     a14, a14, a12
    addi    a15, a15, -1
    bnez    a15, 2b
    ee.stf.128.ip f3, f2, f1, f0, a5, 16
    ee.stf.128.ip f7, f6, f5, f4, a5, 16
.if !\fan
    addi    a2, a2, 32                  /* fan: every group reads the same input */
.endif
    addi    a3, a3, 32
    addi    a6, a6, -1
    bnez    a6, 1b
    retw
    .size \name, .-\name
.endm

    pie_conv_px pie_conv_px_dw, 0
    pie_conv_px pie_conv_px_fan, 1
