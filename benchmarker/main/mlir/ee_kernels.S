/* Generated from esppie IR by the ee compiler. Do not edit. */

    .section .iram1.ee_dwconv3x3_s2_o17_w40_c128, "ax", @progbits
    .global ee_dwconv3x3_s2_o17_w40_c128
    .type ee_dwconv3x3_s2_o17_w40_c128, @function
    .align 4
ee_dwconv3x3_s2_o17_w40_c128:
    entry   sp, 32
    movi    a5, 512
    add     a5, a3, a5
    movi    a6, 17
    mov     a7, a2
    mov     a8, a4
.Lee_dwconv3x3_s2_o17_w40_c128_0:
    movi    a9, 16
.Lee_dwconv3x3_s2_o17_w40_c128_1:
    movi    a10, 0
    wfr     f0, a10
    wfr     f1, a10
    wfr     f2, a10
    wfr     f3, a10
    wfr     f4, a10
    wfr     f5, a10
    wfr     f6, a10
    wfr     f7, a10
    movi    a10, 3
    movi    a11, 496
    movi    a12, 1247
    slli    a12, a12, 4
    movi    a13, 1008
    loopnez a10, .Lee_dwconv3x3_s2_o17_w40_c128_2
    ee.ldf.128.ip f11, f10, f9, f8, a7, 16
    ee.ldf.128.ip f15, f14, f13, f12, a5, 16
    madd.s  f0, f8, f12
    madd.s  f1, f9, f13
    madd.s  f2, f10, f14
    madd.s  f3, f11, f15
    ee.ldf.128.xp f11, f10, f9, f8, a7, a11
    ee.ldf.128.xp f15, f14, f13, f12, a5, a11
    madd.s  f4, f8, f12
    madd.s  f5, f9, f13
    madd.s  f6, f10, f14
    madd.s  f7, f11, f15
    ee.ldf.128.ip f11, f10, f9, f8, a7, 16
    ee.ldf.128.ip f15, f14, f13, f12, a5, 16
    madd.s  f0, f8, f12
    madd.s  f1, f9, f13
    madd.s  f2, f10, f14
    madd.s  f3, f11, f15
    ee.ldf.128.xp f11, f10, f9, f8, a7, a12
    ee.ldf.128.xp f15, f14, f13, f12, a5, a13
    madd.s  f4, f8, f12
    madd.s  f5, f9, f13
    madd.s  f6, f10, f14
    madd.s  f7, f11, f15
.Lee_dwconv3x3_s2_o17_w40_c128_2:
    ee.stf.128.ip f3, f2, f1, f0, a8, 16
    ee.stf.128.ip f7, f6, f5, f4, a8, 16
    movi    a10, -1919
    slli    a10, a10, 5
    add     a7, a7, a10
    movi    a10, -143
    slli    a10, a10, 5
    add     a5, a5, a10
    addi    a9, a9, -1
    bnez    a9, .Lee_dwconv3x3_s2_o17_w40_c128_1
    movi    a9, 79
    slli    a9, a9, 9
    add     a7, a7, a9
    movi    a9, -512
    add     a5, a5, a9
    movi    a9, 19
    slli    a9, a9, 9
    add     a8, a8, a9
    addi    a6, a6, -1
    bnez    a6, .Lee_dwconv3x3_s2_o17_w40_c128_0
    movi    a5, 512
    add     a2, a2, a5
    movi    a5, 512
    add     a4, a4, a5
    movi    a5, 17
.Lee_dwconv3x3_s2_o17_w40_c128_3:
    movi    a6, 19
.Lee_dwconv3x3_s2_o17_w40_c128_4:
    movi    a7, 16
.Lee_dwconv3x3_s2_o17_w40_c128_5:
    movi    a8, 0
    wfr     f0, a8
    wfr     f1, a8
    wfr     f2, a8
    wfr     f3, a8
    wfr     f4, a8
    wfr     f5, a8
    wfr     f6, a8
    wfr     f7, a8
    movi    a8, 3
    movi    a9, 496
    movi    a10, 1215
    slli    a10, a10, 4
    loopnez a8, .Lee_dwconv3x3_s2_o17_w40_c128_6
    ee.ldf.128.ip f11, f10, f9, f8, a2, 16
    ee.ldf.128.ip f15, f14, f13, f12, a3, 16
    madd.s  f0, f8, f12
    madd.s  f1, f9, f13
    madd.s  f2, f10, f14
    madd.s  f3, f11, f15
    ee.ldf.128.xp f11, f10, f9, f8, a2, a9
    ee.ldf.128.xp f15, f14, f13, f12, a3, a9
    madd.s  f4, f8, f12
    madd.s  f5, f9, f13
    madd.s  f6, f10, f14
    madd.s  f7, f11, f15
    ee.ldf.128.ip f11, f10, f9, f8, a2, 16
    ee.ldf.128.ip f15, f14, f13, f12, a3, 16
    madd.s  f0, f8, f12
    madd.s  f1, f9, f13
    madd.s  f2, f10, f14
    madd.s  f3, f11, f15
    ee.ldf.128.xp f11, f10, f9, f8, a2, a9
    ee.ldf.128.xp f15, f14, f13, f12, a3, a9
    madd.s  f4, f8, f12
    madd.s  f5, f9, f13
    madd.s  f6, f10, f14
    madd.s  f7, f11, f15
    ee.ldf.128.ip f11, f10, f9, f8, a2, 16
    ee.ldf.128.ip f15, f14, f13, f12, a3, 16
    madd.s  f0, f8, f12
    madd.s  f1, f9, f13
    madd.s  f2, f10, f14
    madd.s  f3, f11, f15
    ee.ldf.128.xp f11, f10, f9, f8, a2, a10
    ee.ldf.128.xp f15, f14, f13, f12, a3, a9
    madd.s  f4, f8, f12
    madd.s  f5, f9, f13
    madd.s  f6, f10, f14
    madd.s  f7, f11, f15
.Lee_dwconv3x3_s2_o17_w40_c128_6:
    ee.stf.128.ip f3, f2, f1, f0, a4, 16
    ee.stf.128.ip f7, f6, f5, f4, a4, 16
    movi    a8, -1919
    slli    a8, a8, 5
    add     a2, a2, a8
    movi    a8, -143
    slli    a8, a8, 5
    add     a3, a3, a8
    addi    a7, a7, -1
    bnez    a7, .Lee_dwconv3x3_s2_o17_w40_c128_5
    movi    a7, 512
    add     a2, a2, a7
    movi    a7, -512
    add     a3, a3, a7
    addi    a6, a6, -1
    bnez    a6, .Lee_dwconv3x3_s2_o17_w40_c128_4
    movi    a6, 21
    slli    a6, a6, 10
    add     a2, a2, a6
    movi    a6, 512
    add     a4, a4, a6
    addi    a5, a5, -1
    bnez    a5, .Lee_dwconv3x3_s2_o17_w40_c128_3
    retw
    .size ee_dwconv3x3_s2_o17_w40_c128, .-ee_dwconv3x3_s2_o17_w40_c128

    .section .iram1.ee_dwconv3x3_s2_o8_w20_c128, "ax", @progbits
    .global ee_dwconv3x3_s2_o8_w20_c128
    .type ee_dwconv3x3_s2_o8_w20_c128, @function
    .align 4
ee_dwconv3x3_s2_o8_w20_c128:
    entry   sp, 32
    movi    a5, 512
    add     a5, a3, a5
    movi    a6, 8
    mov     a7, a2
    mov     a8, a4
.Lee_dwconv3x3_s2_o8_w20_c128_0:
    movi    a9, 16
.Lee_dwconv3x3_s2_o8_w20_c128_1:
    movi    a10, 0
    wfr     f0, a10
    wfr     f1, a10
    wfr     f2, a10
    wfr     f3, a10
    wfr     f4, a10
    wfr     f5, a10
    wfr     f6, a10
    wfr     f7, a10
    movi    a10, 3
    movi    a11, 496
    movi    a12, 607
    slli    a12, a12, 4
    movi    a13, 1008
    loopnez a10, .Lee_dwconv3x3_s2_o8_w20_c128_2
    ee.ldf.128.ip f11, f10, f9, f8, a7, 16
    ee.ldf.128.ip f15, f14, f13, f12, a5, 16
    madd.s  f0, f8, f12
    madd.s  f1, f9, f13
    madd.s  f2, f10, f14
    madd.s  f3, f11, f15
    ee.ldf.128.xp f11, f10, f9, f8, a7, a11
    ee.ldf.128.xp f15, f14, f13, f12, a5, a11
    madd.s  f4, f8, f12
    madd.s  f5, f9, f13
    madd.s  f6, f10, f14
    madd.s  f7, f11, f15
    ee.ldf.128.ip f11, f10, f9, f8, a7, 16
    ee.ldf.128.ip f15, f14, f13, f12, a5, 16
    madd.s  f0, f8, f12
    madd.s  f1, f9, f13
    madd.s  f2, f10, f14
    madd.s  f3, f11, f15
    ee.ldf.128.xp f11, f10, f9, f8, a7, a12
    ee.ldf.128.xp f15, f14, f13, f12, a5, a13
    madd.s  f4, f8, f12
    madd.s  f5, f9, f13
    madd.s  f6, f10, f14
    madd.s  f7, f11, f15
.Lee_dwconv3x3_s2_o8_w20_c128_2:
    ee.stf.128.ip f3, f2, f1, f0, a8, 16
    ee.stf.128.ip f7, f6, f5, f4, a8, 16
    movi    a10, -959
    slli    a10, a10, 5
    add     a7, a7, a10
    movi    a10, -143
    slli    a10, a10, 5
    add     a5, a5, a10
    addi    a9, a9, -1
    bnez    a9, .Lee_dwconv3x3_s2_o8_w20_c128_1
    movi    a9, 39
    slli    a9, a9, 9
    add     a7, a7, a9
    movi    a9, -512
    add     a5, a5, a9
    movi    a9, 9
    slli    a9, a9, 9
    add     a8, a8, a9
    addi    a6, a6, -1
    bnez    a6, .Lee_dwconv3x3_s2_o8_w20_c128_0
    movi    a5, 512
    add     a2, a2, a5
    movi    a5, 512
    add     a4, a4, a5
    movi    a5, 8
.Lee_dwconv3x3_s2_o8_w20_c128_3:
    movi    a6, 9
.Lee_dwconv3x3_s2_o8_w20_c128_4:
    movi    a7, 16
.Lee_dwconv3x3_s2_o8_w20_c128_5:
    movi    a8, 0
    wfr     f0, a8
    wfr     f1, a8
    wfr     f2, a8
    wfr     f3, a8
    wfr     f4, a8
    wfr     f5, a8
    wfr     f6, a8
    wfr     f7, a8
    movi    a8, 3
    movi    a9, 496
    movi    a10, 575
    slli    a10, a10, 4
    loopnez a8, .Lee_dwconv3x3_s2_o8_w20_c128_6
    ee.ldf.128.ip f11, f10, f9, f8, a2, 16
    ee.ldf.128.ip f15, f14, f13, f12, a3, 16
    madd.s  f0, f8, f12
    madd.s  f1, f9, f13
    madd.s  f2, f10, f14
    madd.s  f3, f11, f15
    ee.ldf.128.xp f11, f10, f9, f8, a2, a9
    ee.ldf.128.xp f15, f14, f13, f12, a3, a9
    madd.s  f4, f8, f12
    madd.s  f5, f9, f13
    madd.s  f6, f10, f14
    madd.s  f7, f11, f15
    ee.ldf.128.ip f11, f10, f9, f8, a2, 16
    ee.ldf.128.ip f15, f14, f13, f12, a3, 16
    madd.s  f0, f8, f12
    madd.s  f1, f9, f13
    madd.s  f2, f10, f14
    madd.s  f3, f11, f15
    ee.ldf.128.xp f11, f10, f9, f8, a2, a9
    ee.ldf.128.xp f15, f14, f13, f12, a3, a9
    madd.s  f4, f8, f12
    madd.s  f5, f9, f13
    madd.s  f6, f10, f14
    madd.s  f7, f11, f15
    ee.ldf.128.ip f11, f10, f9, f8, a2, 16
    ee.ldf.128.ip f15, f14, f13, f12, a3, 16
    madd.s  f0, f8, f12
    madd.s  f1, f9, f13
    madd.s  f2, f10, f14
    madd.s  f3, f11, f15
    ee.ldf.128.xp f11, f10, f9, f8, a2, a10
    ee.ldf.128.xp f15, f14, f13, f12, a3, a9
    madd.s  f4, f8, f12
    madd.s  f5, f9, f13
    madd.s  f6, f10, f14
    madd.s  f7, f11, f15
.Lee_dwconv3x3_s2_o8_w20_c128_6:
    ee.stf.128.ip f3, f2, f1, f0, a4, 16
    ee.stf.128.ip f7, f6, f5, f4, a4, 16
    movi    a8, -959
    slli    a8, a8, 5
    add     a2, a2, a8
    movi    a8, -143
    slli    a8, a8, 5
    add     a3, a3, a8
    addi    a7, a7, -1
    bnez    a7, .Lee_dwconv3x3_s2_o8_w20_c128_5
    movi    a7, 512
    add     a2, a2, a7
    movi    a7, -512
    add     a3, a3, a7
    addi    a6, a6, -1
    bnez    a6, .Lee_dwconv3x3_s2_o8_w20_c128_4
    movi    a6, 11
    slli    a6, a6, 10
    add     a2, a2, a6
    movi    a6, 512
    add     a4, a4, a6
    addi    a5, a5, -1
    bnez    a5, .Lee_dwconv3x3_s2_o8_w20_c128_3
    retw
    .size ee_dwconv3x3_s2_o8_w20_c128, .-ee_dwconv3x3_s2_o8_w20_c128

    .section .iram1.ee_dwconv9_t25_c512, "ax", @progbits
    .global ee_dwconv9_t25_c512
    .type ee_dwconv9_t25_c512, @function
    .align 4
ee_dwconv9_t25_c512:
    entry   sp, 32
    movi    a5, 1
    slli    a5, a5, 13
    add     a5, a3, a5
    movi    a6, 64
    mov     a7, a2
    mov     a8, a4
.Lee_dwconv9_t25_c512_0:
    movi    a9, 0
    wfr     f0, a9
    wfr     f1, a9
    wfr     f2, a9
    wfr     f3, a9
    wfr     f4, a9
    wfr     f5, a9
    wfr     f6, a9
    wfr     f7, a9
    movi    a9, 5
    movi    a10, 2032
    loopnez a9, .Lee_dwconv9_t25_c512_1
    ee.ldf.128.ip f11, f10, f9, f8, a7, 16
    ee.ldf.128.ip f15, f14, f13, f12, a5, 16
    madd.s  f0, f8, f12
    madd.s  f1, f9, f13
    madd.s  f2, f10, f14
    madd.s  f3, f11, f15
    ee.ldf.128.xp f11, f10, f9, f8, a7, a10
    ee.ldf.128.xp f15, f14, f13, f12, a5, a10
    madd.s  f4, f8, f12
    madd.s  f5, f9, f13
    madd.s  f6, f10, f14
    madd.s  f7, f11, f15
.Lee_dwconv9_t25_c512_1:
    ee.stf.128.ip f3, f2, f1, f0, a8, 16
    ee.stf.128.ip f7, f6, f5, f4, a8, 16
    movi    a9, -319
    slli    a9, a9, 5
    add     a7, a7, a9
    movi    a9, -319
    slli    a9, a9, 5
    add     a5, a5, a9
    addi    a6, a6, -1
    bnez    a6, .Lee_dwconv9_t25_c512_0
    movi    a5, 3
    slli    a5, a5, 11
    add     a5, a3, a5
    movi    a6, 1
    slli    a6, a6, 11
    add     a6, a4, a6
    movi    a7, 64
    mov     a8, a2
.Lee_dwconv9_t25_c512_2:
    movi    a9, 0
    wfr     f0, a9
    wfr     f1, a9
    wfr     f2, a9
    wfr     f3, a9
    wfr     f4, a9
    wfr     f5, a9
    wfr     f6, a9
    wfr     f7, a9
    movi    a9, 6
    movi    a10, 2032
    loopnez a9, .Lee_dwconv9_t25_c512_3
    ee.ldf.128.ip f11, f10, f9, f8, a8, 16
    ee.ldf.128.ip f15, f14, f13, f12, a5, 16
    madd.s  f0, f8, f12
    madd.s  f1, f9, f13
    madd.s  f2, f10, f14
    madd.s  f3, f11, f15
    ee.ldf.128.xp f11, f10, f9, f8, a8, a10
    ee.ldf.128.xp f15, f14, f13, f12, a5, a10
    madd.s  f4, f8, f12
    madd.s  f5, f9, f13
    madd.s  f6, f10, f14
    madd.s  f7, f11, f15
.Lee_dwconv9_t25_c512_3:
    ee.stf.128.ip f3, f2, f1, f0, a6, 16
    ee.stf.128.ip f7, f6, f5, f4, a6, 16
    movi    a9, -383
    slli    a9, a9, 5
    add     a8, a8, a9
    movi    a9, -383
    slli    a9, a9, 5
    add     a5, a5, a9
    addi    a7, a7, -1
    bnez    a7, .Lee_dwconv9_t25_c512_2
    movi    a5, 1
    slli    a5, a5, 12
    add     a5, a3, a5
    movi    a6, 1
    slli    a6, a6, 12
    add     a6, a4, a6
    movi    a7, 64
    mov     a8, a2
.Lee_dwconv9_t25_c512_4:
    movi    a9, 0
    wfr     f0, a9
    wfr     f1, a9
    wfr     f2, a9
    wfr     f3, a9
    wfr     f4, a9
    wfr     f5, a9
    wfr     f6, a9
    wfr     f7, a9
    movi    a9, 7
    movi    a10, 2032
    loopnez a9, .Lee_dwconv9_t25_c512_5
    ee.ldf.128.ip f11, f10, f9, f8, a8, 16
    ee.ldf.128.ip f15, f14, f13, f12, a5, 16
    madd.s  f0, f8, f12
    madd.s  f1, f9, f13
    madd.s  f2, f10, f14
    madd.s  f3, f11, f15
    ee.ldf.128.xp f11, f10, f9, f8, a8, a10
    ee.ldf.128.xp f15, f14, f13, f12, a5, a10
    madd.s  f4, f8, f12
    madd.s  f5, f9, f13
    madd.s  f6, f10, f14
    madd.s  f7, f11, f15
.Lee_dwconv9_t25_c512_5:
    ee.stf.128.ip f3, f2, f1, f0, a6, 16
    ee.stf.128.ip f7, f6, f5, f4, a6, 16
    movi    a9, -447
    slli    a9, a9, 5
    add     a8, a8, a9
    movi    a9, -447
    slli    a9, a9, 5
    add     a5, a5, a9
    addi    a7, a7, -1
    bnez    a7, .Lee_dwconv9_t25_c512_4
    movi    a5, 1
    slli    a5, a5, 11
    add     a5, a3, a5
    movi    a6, 3
    slli    a6, a6, 11
    add     a6, a4, a6
    movi    a7, 64
    mov     a8, a2
.Lee_dwconv9_t25_c512_6:
    movi    a9, 0
    wfr     f0, a9
    wfr     f1, a9
    wfr     f2, a9
    wfr     f3, a9
    wfr     f4, a9
    wfr     f5, a9
    wfr     f6, a9
    wfr     f7, a9
    movi    a9, 8
    movi    a10, 2032
    loopnez a9, .Lee_dwconv9_t25_c512_7
    ee.ldf.128.ip f11, f10, f9, f8, a8, 16
    ee.ldf.128.ip f15, f14, f13, f12, a5, 16
    madd.s  f0, f8, f12
    madd.s  f1, f9, f13
    madd.s  f2, f10, f14
    madd.s  f3, f11, f15
    ee.ldf.128.xp f11, f10, f9, f8, a8, a10
    ee.ldf.128.xp f15, f14, f13, f12, a5, a10
    madd.s  f4, f8, f12
    madd.s  f5, f9, f13
    madd.s  f6, f10, f14
    madd.s  f7, f11, f15
.Lee_dwconv9_t25_c512_7:
    ee.stf.128.ip f3, f2, f1, f0, a6, 16
    ee.stf.128.ip f7, f6, f5, f4, a6, 16
    movi    a9, -511
    slli    a9, a9, 5
    add     a8, a8, a9
    movi    a9, -511
    slli    a9, a9, 5
    add     a5, a5, a9
    addi    a7, a7, -1
    bnez    a7, .Lee_dwconv9_t25_c512_6
    movi    a5, 1
    slli    a5, a5, 13
    add     a5, a4, a5
    movi    a6, 17
    mov     a7, a2
    mov     a8, a3
.Lee_dwconv9_t25_c512_8:
    movi    a9, 64
.Lee_dwconv9_t25_c512_9:
    movi    a10, 0
    wfr     f0, a10
    wfr     f1, a10
    wfr     f2, a10
    wfr     f3, a10
    wfr     f4, a10
    wfr     f5, a10
    wfr     f6, a10
    wfr     f7, a10
    movi    a10, 9
    movi    a11, 2032
    loopnez a10, .Lee_dwconv9_t25_c512_10
    ee.ldf.128.ip f11, f10, f9, f8, a7, 16
    ee.ldf.128.ip f15, f14, f13, f12, a8, 16
    madd.s  f0, f8, f12
    madd.s  f1, f9, f13
    madd.s  f2, f10, f14
    madd.s  f3, f11, f15
    ee.ldf.128.xp f11, f10, f9, f8, a7, a11
    ee.ldf.128.xp f15, f14, f13, f12, a8, a11
    madd.s  f4, f8, f12
    madd.s  f5, f9, f13
    madd.s  f6, f10, f14
    madd.s  f7, f11, f15
.Lee_dwconv9_t25_c512_10:
    ee.stf.128.ip f3, f2, f1, f0, a5, 16
    ee.stf.128.ip f7, f6, f5, f4, a5, 16
    movi    a10, -575
    slli    a10, a10, 5
    add     a7, a7, a10
    movi    a10, -575
    slli    a10, a10, 5
    add     a8, a8, a10
    addi    a9, a9, -1
    bnez    a9, .Lee_dwconv9_t25_c512_9
    movi    a9, -2048
    add     a8, a8, a9
    addi    a6, a6, -1
    bnez    a6, .Lee_dwconv9_t25_c512_8
    movi    a5, 17
    slli    a5, a5, 11
    add     a5, a2, a5
    movi    a6, 21
    slli    a6, a6, 11
    add     a6, a4, a6
    movi    a7, 64
    mov     a8, a3
.Lee_dwconv9_t25_c512_11:
    movi    a9, 0
    wfr     f0, a9
    wfr     f1, a9
    wfr     f2, a9
    wfr     f3, a9
    wfr     f4, a9
    wfr     f5, a9
    wfr     f6, a9
    wfr     f7, a9
    movi    a9, 8
    movi    a10, 2032
    loopnez a9, .Lee_dwconv9_t25_c512_12
    ee.ldf.128.ip f11, f10, f9, f8, a5, 16
    ee.ldf.128.ip f15, f14, f13, f12, a8, 16
    madd.s  f0, f8, f12
    madd.s  f1, f9, f13
    madd.s  f2, f10, f14
    madd.s  f3, f11, f15
    ee.ldf.128.xp f11, f10, f9, f8, a5, a10
    ee.ldf.128.xp f15, f14, f13, f12, a8, a10
    madd.s  f4, f8, f12
    madd.s  f5, f9, f13
    madd.s  f6, f10, f14
    madd.s  f7, f11, f15
.Lee_dwconv9_t25_c512_12:
    ee.stf.128.ip f3, f2, f1, f0, a6, 16
    ee.stf.128.ip f7, f6, f5, f4, a6, 16
    movi    a9, -511
    slli    a9, a9, 5
    add     a5, a5, a9
    movi    a9, -511
    slli    a9, a9, 5
    add     a8, a8, a9
    addi    a7, a7, -1
    bnez    a7, .Lee_dwconv9_t25_c512_11
    movi    a5, 9
    slli    a5, a5, 12
    add     a5, a2, a5
    movi    a6, 11
    slli    a6, a6, 12
    add     a6, a4, a6
    movi    a7, 64
    mov     a8, a3
.Lee_dwconv9_t25_c512_13:
    movi    a9, 0
    wfr     f0, a9
    wfr     f1, a9
    wfr     f2, a9
    wfr     f3, a9
    wfr     f4, a9
    wfr     f5, a9
    wfr     f6, a9
    wfr     f7, a9
    movi    a9, 7
    movi    a10, 2032
    loopnez a9, .Lee_dwconv9_t25_c512_14
    ee.ldf.128.ip f11, f10, f9, f8, a5, 16
    ee.ldf.128.ip f15, f14, f13, f12, a8, 16
    madd.s  f0, f8, f12
    madd.s  f1, f9, f13
    madd.s  f2, f10, f14
    madd.s  f3, f11, f15
    ee.ldf.128.xp f11, f10, f9, f8, a5, a10
    ee.ldf.128.xp f15, f14, f13, f12, a8, a10
    madd.s  f4, f8, f12
    madd.s  f5, f9, f13
    madd.s  f6, f10, f14
    madd.s  f7, f11, f15
.Lee_dwconv9_t25_c512_14:
    ee.stf.128.ip f3, f2, f1, f0, a6, 16
    ee.stf.128.ip f7, f6, f5, f4, a6, 16
    movi    a9, -447
    slli    a9, a9, 5
    add     a5, a5, a9
    movi    a9, -447
    slli    a9, a9, 5
    add     a8, a8, a9
    addi    a7, a7, -1
    bnez    a7, .Lee_dwconv9_t25_c512_13
    movi    a5, 19
    slli    a5, a5, 11
    add     a5, a2, a5
    movi    a6, 23
    slli    a6, a6, 11
    add     a6, a4, a6
    movi    a7, 64
    mov     a8, a3
.Lee_dwconv9_t25_c512_15:
    movi    a9, 0
    wfr     f0, a9
    wfr     f1, a9
    wfr     f2, a9
    wfr     f3, a9
    wfr     f4, a9
    wfr     f5, a9
    wfr     f6, a9
    wfr     f7, a9
    movi    a9, 6
    movi    a10, 2032
    loopnez a9, .Lee_dwconv9_t25_c512_16
    ee.ldf.128.ip f11, f10, f9, f8, a5, 16
    ee.ldf.128.ip f15, f14, f13, f12, a8, 16
    madd.s  f0, f8, f12
    madd.s  f1, f9, f13
    madd.s  f2, f10, f14
    madd.s  f3, f11, f15
    ee.ldf.128.xp f11, f10, f9, f8, a5, a10
    ee.ldf.128.xp f15, f14, f13, f12, a8, a10
    madd.s  f4, f8, f12
    madd.s  f5, f9, f13
    madd.s  f6, f10, f14
    madd.s  f7, f11, f15
.Lee_dwconv9_t25_c512_16:
    ee.stf.128.ip f3, f2, f1, f0, a6, 16
    ee.stf.128.ip f7, f6, f5, f4, a6, 16
    movi    a9, -383
    slli    a9, a9, 5
    add     a5, a5, a9
    movi    a9, -383
    slli    a9, a9, 5
    add     a8, a8, a9
    addi    a7, a7, -1
    bnez    a7, .Lee_dwconv9_t25_c512_15
    movi    a5, 5
    slli    a5, a5, 13
    add     a2, a2, a5
    movi    a5, 3
    slli    a5, a5, 14
    add     a4, a4, a5
    movi    a5, 64
.Lee_dwconv9_t25_c512_17:
    movi    a6, 0
    wfr     f0, a6
    wfr     f1, a6
    wfr     f2, a6
    wfr     f3, a6
    wfr     f4, a6
    wfr     f5, a6
    wfr     f6, a6
    wfr     f7, a6
    movi    a6, 5
    movi    a7, 2032
    loopnez a6, .Lee_dwconv9_t25_c512_18
    ee.ldf.128.ip f11, f10, f9, f8, a2, 16
    ee.ldf.128.ip f15, f14, f13, f12, a3, 16
    madd.s  f0, f8, f12
    madd.s  f1, f9, f13
    madd.s  f2, f10, f14
    madd.s  f3, f11, f15
    ee.ldf.128.xp f11, f10, f9, f8, a2, a7
    ee.ldf.128.xp f15, f14, f13, f12, a3, a7
    madd.s  f4, f8, f12
    madd.s  f5, f9, f13
    madd.s  f6, f10, f14
    madd.s  f7, f11, f15
.Lee_dwconv9_t25_c512_18:
    ee.stf.128.ip f3, f2, f1, f0, a4, 16
    ee.stf.128.ip f7, f6, f5, f4, a4, 16
    movi    a6, -319
    slli    a6, a6, 5
    add     a2, a2, a6
    movi    a6, -319
    slli    a6, a6, 5
    add     a3, a3, a6
    addi    a5, a5, -1
    bnez    a5, .Lee_dwconv9_t25_c512_17
    retw
    .size ee_dwconv9_t25_c512, .-ee_dwconv9_t25_c512

    .section .iram1.ee_q8_block_dots_r16_g4, "ax", @progbits
    .global ee_q8_block_dots_r16_g4
    .type ee_q8_block_dots_r16_g4, @function
    .align 4
ee_q8_block_dots_r16_g4:
    entry   sp, 32
    movi    a5, 16
.Lee_q8_block_dots_r16_g4_0:
    movi    a6, 4
    loopnez a6, .Lee_q8_block_dots_r16_g4_1
    ee.zero.accx
    ee.vld.128.ip q0, a2, 16
    ee.vld.128.ip q1, a3, 16
    ee.vld.128.ip q2, a2, 16
    ee.vmulas.s8.accx.ld.ip q0, a3, 16, q0, q1
    ee.vld.128.ip q1, a2, 16
    ee.vmulas.s8.accx.ld.ip q0, a3, 16, q2, q0
    ee.vld.128.ip q2, a2, 16
    ee.vmulas.s8.accx.ld.ip q0, a3, 16, q1, q0
    ee.vld.128.ip q1, a2, 16
    ee.vmulas.s8.accx.ld.ip q0, a3, 16, q2, q0
    ee.vld.128.ip q2, a2, 16
    ee.vmulas.s8.accx.ld.ip q0, a3, 16, q1, q0
    ee.vld.128.ip q1, a2, 16
    ee.vmulas.s8.accx.ld.ip q0, a3, 16, q2, q0
    ee.vld.128.ip q2, a2, 16
    ee.vmulas.s8.accx.ld.ip q0, a3, 16, q1, q0
    ee.vmulas.s8.accx q2, q0
    rur.accx_0 a6
    s32i    a6, a4, 0
    addi    a4, a4, 4
.Lee_q8_block_dots_r16_g4_1:
    movi    a6, -512
    add     a2, a2, a6
    addi    a5, a5, -1
    bnez    a5, .Lee_q8_block_dots_r16_g4_0
    retw
    .size ee_q8_block_dots_r16_g4, .-ee_q8_block_dots_r16_g4

    .section .iram1.ee_silu, "ax", @progbits
    .global ee_silu
    .type ee_silu, @function
    .align 4
ee_silu:
    entry   sp, 32
    movi    a4, 1023
    slli    a4, a4, 11
    movi    a5, 2047
    add     a4, a4, a5
    slli    a4, a4, 10
    movi    a5, 1023
    add     a4, a4, a5
    movi    a5, 533
    slli    a5, a5, 11
    movi    a6, 1024
    add     a5, a5, a6
    slli    a5, a5, 10
    movi    a6, 1020
    slli    a6, a6, 11
    slli    a6, a6, 10
    movi    a7, -515
    slli    a7, a7, 11
    movi    a8, 1578
    add     a7, a7, a8
    slli    a7, a7, 10
    movi    a8, 571
    add     a7, a7, a8
    wfr     f0, a7
    movi    a7, -520
    slli    a7, a7, 11
    slli    a7, a7, 10
    wfr     f1, a7
    movi    a7, 469
    slli    a7, a7, 11
    movi    a8, 944
    add     a7, a7, a8
    slli    a7, a7, 10
    movi    a8, 544
    add     a7, a7, a8
    wfr     f2, a7
    movi    a7, 480
    slli    a7, a7, 11
    movi    a8, 1893
    add     a7, a7, a8
    slli    a7, a7, 10
    movi    a8, 316
    add     a7, a7, a8
    movi    a8, 491
    slli    a8, a8, 11
    movi    a9, 214
    add     a8, a8, a9
    slli    a8, a8, 10
    movi    a9, 68
    add     a8, a8, a9
    movi    a9, 499
    slli    a9, a9, 11
    movi    a10, 1407
    add     a9, a9, a10
    slli    a9, a9, 10
    movi    a10, 496
    add     a9, a9, a10
    movi    a10, 505
    slli    a10, a10, 11
    movi    a11, 1116
    add     a10, a10, a11
    slli    a10, a10, 10
    movi    a11, 536
    add     a10, a10, a11
    l32i    a11, a2, 0
    and     a12, a11, a4
    sub     a13, a6, a12
    min     a14, a12, a5
    movltz  a14, a12, a13
    wfr     f3, a14
    mul.s   f3, f3, f0
    add.s   f4, f3, f1
    trunc.s a12, f4, 0
    float.s f4, a12, 0
    sub.s   f3, f3, f4
    wfr     f4, a7
    madd.s  f4, f3, f2
    wfr     f5, a8
    madd.s  f5, f3, f4
    wfr     f4, a9
    madd.s  f4, f3, f5
    wfr     f5, a10
    madd.s  f5, f3, f4
    const.s f4, 1
    madd.s  f4, f3, f5
    addi    a12, a12, 127
    slli    a12, a12, 23
    wfr     f3, a12
    mul.s   f5, f4, f3
    const.s f6, 1
    madd.s  f6, f4, f3
    const.s f3, 1
    add.s   f4, f5, f3
    movgez.s f5, f3, a11
    movgez.s f4, f6, a11
    addi    a3, a3, -1
    loopnez a3, .Lee_silu_0
    div0.s  f3, f4
    l32i    a3, a2, 4
    nexp01.s f6, f4
    and     a11, a3, a4
    const.s f7, 1
    sub     a12, a6, a11
    maddn.s f7, f6, f3
    min     a13, a11, a5
    mov.s   f8, f3
    movltz  a13, a11, a12
    mov.s   f9, f4
    wfr     f10, a13
    nexp01.s f11, f5
    mul.s   f10, f10, f0
    maddn.s f8, f7, f8
    add.s   f7, f10, f1
    const.s f12, 1
    trunc.s a11, f7, 0
    const.s f7, 0
    float.s f13, a11, 0
    neg.s   f14, f11
    sub.s   f10, f10, f13
    maddn.s f12, f6, f8
    wfr     f13, a7
    maddn.s f7, f14, f3
    madd.s  f13, f10, f2
    mkdadj.s f9, f5
    wfr     f3, a8
    maddn.s f8, f12, f8
    madd.s  f3, f10, f13
    maddn.s f14, f6, f7
    wfr     f12, a9
    const.s f13, 1
    madd.s  f12, f10, f3
    maddn.s f13, f6, f8
    wfr     f3, a10
    maddn.s f7, f14, f8
    madd.s  f3, f10, f12
    neg.s   f11, f11
    const.s f12, 1
    maddn.s f8, f13, f8
    madd.s  f12, f10, f3
    maddn.s f11, f6, f7
    addi    a11, a11, 127
    addexpm.s f7, f9
    slli    a11, a11, 23
    addexp.s f8, f9
    wfr     f3, a11
    divn.s  f7, f11, f8
    mul.s   f5, f12, f3
    lsi     f6, a2, 0
    const.s f8, 1
    mul.s   f6, f6, f7
    madd.s  f8, f12, f3
    ssi     f6, a2, 0
    const.s f3, 1
    add.s   f4, f5, f3
    movgez.s f5, f3, a3
    movgez.s f4, f8, a3
    addi    a2, a2, 4
.Lee_silu_0:
    div0.s  f0, f4
    nexp01.s f1, f4
    const.s f2, 1
    maddn.s f2, f1, f0
    mov.s   f3, f0
    mov.s   f4, f4
    nexp01.s f6, f5
    maddn.s f3, f2, f3
    const.s f2, 1
    const.s f7, 0
    neg.s   f8, f6
    maddn.s f2, f1, f3
    maddn.s f7, f8, f0
    mkdadj.s f4, f5
    maddn.s f3, f2, f3
    maddn.s f8, f1, f7
    const.s f0, 1
    maddn.s f0, f1, f3
    maddn.s f7, f8, f3
    neg.s   f2, f6
    maddn.s f3, f0, f3
    maddn.s f2, f1, f7
    addexpm.s f7, f4
    addexp.s f3, f4
    divn.s  f7, f2, f3
    lsi     f0, a2, 0
    mul.s   f0, f0, f7
    ssi     f0, a2, 0
    retw
    .size ee_silu, .-ee_silu

    .section .iram1.ee_sigmoid_gate, "ax", @progbits
    .global ee_sigmoid_gate
    .type ee_sigmoid_gate, @function
    .align 4
ee_sigmoid_gate:
    entry   sp, 32
    movi    a5, 1023
    slli    a5, a5, 11
    movi    a6, 2047
    add     a5, a5, a6
    slli    a5, a5, 10
    movi    a6, 1023
    add     a5, a5, a6
    movi    a6, 533
    slli    a6, a6, 11
    movi    a7, 1024
    add     a6, a6, a7
    slli    a6, a6, 10
    movi    a7, 1020
    slli    a7, a7, 11
    slli    a7, a7, 10
    movi    a8, -515
    slli    a8, a8, 11
    movi    a9, 1578
    add     a8, a8, a9
    slli    a8, a8, 10
    movi    a9, 571
    add     a8, a8, a9
    wfr     f0, a8
    movi    a8, -520
    slli    a8, a8, 11
    slli    a8, a8, 10
    wfr     f1, a8
    movi    a8, 469
    slli    a8, a8, 11
    movi    a9, 944
    add     a8, a8, a9
    slli    a8, a8, 10
    movi    a9, 544
    add     a8, a8, a9
    wfr     f2, a8
    movi    a8, 480
    slli    a8, a8, 11
    movi    a9, 1893
    add     a8, a8, a9
    slli    a8, a8, 10
    movi    a9, 316
    add     a8, a8, a9
    movi    a9, 491
    slli    a9, a9, 11
    movi    a10, 214
    add     a9, a9, a10
    slli    a9, a9, 10
    movi    a10, 68
    add     a9, a9, a10
    movi    a10, 499
    slli    a10, a10, 11
    movi    a11, 1407
    add     a10, a10, a11
    slli    a10, a10, 10
    movi    a11, 496
    add     a10, a10, a11
    movi    a11, 505
    slli    a11, a11, 11
    movi    a12, 1116
    add     a11, a11, a12
    slli    a11, a11, 10
    movi    a12, 536
    add     a11, a11, a12
    l32i    a12, a3, 0
    and     a13, a12, a5
    sub     a14, a7, a13
    min     a15, a13, a6
    movltz  a15, a13, a14
    wfr     f3, a15
    mul.s   f3, f3, f0
    add.s   f4, f3, f1
    trunc.s a13, f4, 0
    float.s f4, a13, 0
    sub.s   f3, f3, f4
    wfr     f4, a8
    madd.s  f4, f3, f2
    wfr     f5, a9
    madd.s  f5, f3, f4
    wfr     f4, a10
    madd.s  f4, f3, f5
    wfr     f5, a11
    madd.s  f5, f3, f4
    const.s f4, 1
    madd.s  f4, f3, f5
    addi    a13, a13, 127
    slli    a13, a13, 23
    wfr     f3, a13
    mul.s   f5, f4, f3
    const.s f6, 1
    madd.s  f6, f4, f3
    const.s f3, 1
    add.s   f4, f5, f3
    movgez.s f5, f3, a12
    movgez.s f4, f6, a12
    addi    a4, a4, -1
    loopnez a4, .Lee_sigmoid_gate_0
    div0.s  f3, f4
    l32i    a4, a3, 4
    nexp01.s f6, f4
    and     a12, a4, a5
    const.s f7, 1
    sub     a13, a7, a12
    maddn.s f7, f6, f3
    min     a14, a12, a6
    mov.s   f8, f3
    movltz  a14, a12, a13
    mov.s   f9, f4
    wfr     f10, a14
    nexp01.s f11, f5
    mul.s   f10, f10, f0
    maddn.s f8, f7, f8
    add.s   f7, f10, f1
    const.s f12, 1
    trunc.s a12, f7, 0
    const.s f7, 0
    float.s f13, a12, 0
    neg.s   f14, f11
    sub.s   f10, f10, f13
    maddn.s f12, f6, f8
    wfr     f13, a8
    maddn.s f7, f14, f3
    madd.s  f13, f10, f2
    mkdadj.s f9, f5
    wfr     f3, a9
    maddn.s f8, f12, f8
    madd.s  f3, f10, f13
    maddn.s f14, f6, f7
    wfr     f12, a10
    const.s f13, 1
    madd.s  f12, f10, f3
    maddn.s f13, f6, f8
    wfr     f3, a11
    maddn.s f7, f14, f8
    madd.s  f3, f10, f12
    neg.s   f11, f11
    const.s f12, 1
    maddn.s f8, f13, f8
    madd.s  f12, f10, f3
    maddn.s f11, f6, f7
    addi    a12, a12, 127
    addexpm.s f7, f9
    slli    a12, a12, 23
    addexp.s f8, f9
    wfr     f3, a12
    divn.s  f7, f11, f8
    mul.s   f5, f12, f3
    lsi     f6, a2, 0
    const.s f8, 1
    mul.s   f6, f6, f7
    madd.s  f8, f12, f3
    ssi     f6, a2, 0
    const.s f3, 1
    add.s   f4, f5, f3
    movgez.s f5, f3, a4
    movgez.s f4, f8, a4
    addi    a2, a2, 4
    addi    a3, a3, 4
.Lee_sigmoid_gate_0:
    div0.s  f0, f4
    nexp01.s f1, f4
    const.s f2, 1
    maddn.s f2, f1, f0
    mov.s   f3, f0
    mov.s   f4, f4
    nexp01.s f6, f5
    maddn.s f3, f2, f3
    const.s f2, 1
    const.s f7, 0
    neg.s   f8, f6
    maddn.s f2, f1, f3
    maddn.s f7, f8, f0
    mkdadj.s f4, f5
    maddn.s f3, f2, f3
    maddn.s f8, f1, f7
    const.s f0, 1
    maddn.s f0, f1, f3
    maddn.s f7, f8, f3
    neg.s   f2, f6
    maddn.s f3, f0, f3
    maddn.s f2, f1, f7
    addexpm.s f7, f4
    addexp.s f3, f4
    divn.s  f7, f2, f3
    lsi     f0, a2, 0
    mul.s   f0, f0, f7
    ssi     f0, a2, 0
    retw
    .size ee_sigmoid_gate, .-ee_sigmoid_gate

