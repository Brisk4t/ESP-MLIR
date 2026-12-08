// One of each PIE instruction op (EsPie_InstructionOp in EsPieOps.td), with
// registers already assigned, printed as assembly. Every CHECK line was
// assembled by xtensa-esp32s3-elf-as with `.begin no-transform`, including
// each immediate range's ends. The special registers (SAR, ACCX, ...) are
// SSA values in the IR but implicit in the assembly.
// RUN: ee-translate --esppie-to-asm %s | FileCheck %s

// CHECK-LABEL: loads_and_stores:
// CHECK-NEXT:  entry   sp, 32
func.func @loads_and_stores(%a2: !esppie.ar<a2>, %a3: !esppie.ar<a3>) {
  // CHECK-NEXT: ee.vld.128.ip q0, a2, -2048
  %q0, %p0 = esppie.ee.vld.128.ip %a2, -2048 : (!esppie.ar<a2>) -> (!esppie.qr<q0>, !esppie.ar<a2>)
  // CHECK-NEXT: ee.vld.128.ip q0, a2, 2032
  %q1, %p1 = esppie.ee.vld.128.ip %p0, 2032 : (!esppie.ar<a2>) -> (!esppie.qr<q0>, !esppie.ar<a2>)
  // CHECK-NEXT: ee.vld.128.xp q0, a2, a3
  %q2, %p2 = esppie.ee.vld.128.xp %p1, %a3
      : (!esppie.ar<a2>, !esppie.ar<a3>) -> (!esppie.qr<q0>, !esppie.ar<a2>)
  // CHECK-NEXT: ee.vld.h.64.ip q0, a2, -1024
  %q3, %p3 = esppie.ee.vld.h.64.ip %q2, %p2, -1024
      : (!esppie.qr<q0>, !esppie.ar<a2>) -> (!esppie.qr<q0>, !esppie.ar<a2>)
  // CHECK-NEXT: ee.vld.l.64.xp q0, a2, a3
  %q4, %p4 = esppie.ee.vld.l.64.xp %q3, %p3, %a3
      : (!esppie.qr<q0>, !esppie.ar<a2>, !esppie.ar<a3>) -> (!esppie.qr<q0>, !esppie.ar<a2>)
  // CHECK-NEXT: ee.vldbc.8 q0, a2
  %q5 = esppie.ee.vldbc.8 %p4 : (!esppie.ar<a2>) -> !esppie.qr<q0>
  // CHECK-NEXT: ee.vldbc.8.ip q0, a2, 127
  %q6, %p6 = esppie.ee.vldbc.8.ip %p4, 127 : (!esppie.ar<a2>) -> (!esppie.qr<q0>, !esppie.ar<a2>)
  // CHECK-NEXT: ee.vldbc.16.ip q0, a2, 254
  %q7, %p7 = esppie.ee.vldbc.16.ip %p6, 254 : (!esppie.ar<a2>) -> (!esppie.qr<q0>, !esppie.ar<a2>)
  // The TRM says -256..252; the assembler takes -512..508.
  // CHECK-NEXT: ee.vldbc.32.ip q0, a2, -512
  %q8, %p8 = esppie.ee.vldbc.32.ip %p7, -512 : (!esppie.ar<a2>) -> (!esppie.qr<q0>, !esppie.ar<a2>)
  // CHECK-NEXT: ee.vldbc.32.xp q0, a2, a3
  %q9, %p9 = esppie.ee.vldbc.32.xp %p8, %a3
      : (!esppie.ar<a2>, !esppie.ar<a3>) -> (!esppie.qr<q0>, !esppie.ar<a2>)
  // CHECK-NEXT: ee.ld.128.usar.ip q0, a2, 2032
  %q10, %p10, %sarByte = esppie.ee.ld.128.usar.ip %p9, 2032
      : (!esppie.ar<a2>) -> (!esppie.qr<q0>, !esppie.ar<a2>, !esppie.sar_byte)
  // CHECK-NEXT: ee.ld.128.usar.xp q0, a2, a3
  %q11, %p11, %sarByte1 = esppie.ee.ld.128.usar.xp %p10, %a3
      : (!esppie.ar<a2>, !esppie.ar<a3>) -> (!esppie.qr<q0>, !esppie.ar<a2>, !esppie.sar_byte)

  // CHECK-NEXT: ee.vst.128.ip q0, a2, -2048
  %p12 = esppie.ee.vst.128.ip %q11, %p11, -2048 : (!esppie.qr<q0>, !esppie.ar<a2>) -> !esppie.ar<a2>
  // CHECK-NEXT: ee.vst.128.xp q0, a2, a3
  %p13 = esppie.ee.vst.128.xp %q11, %p12, %a3
      : (!esppie.qr<q0>, !esppie.ar<a2>, !esppie.ar<a3>) -> !esppie.ar<a2>
  // CHECK-NEXT: ee.vst.h.64.ip q0, a2, 1016
  %p14 = esppie.ee.vst.h.64.ip %q11, %p13, 1016 : (!esppie.qr<q0>, !esppie.ar<a2>) -> !esppie.ar<a2>
  // CHECK-NEXT: ee.vst.l.64.xp q0, a2, a3
  %p15 = esppie.ee.vst.l.64.xp %q11, %p14, %a3
      : (!esppie.qr<q0>, !esppie.ar<a2>, !esppie.ar<a3>) -> !esppie.ar<a2>

  // Two floats: the assembly lists the higher-address one first.
  // CHECK-NEXT: ee.ldf.64.ip f1, f0, a2, -1024
  %f0, %f1, %p16 = esppie.ee.ldf.64.ip %p15, -1024
      : (!esppie.ar<a2>) -> (!esppie.fr<f0>, !esppie.fr<f1>, !esppie.ar<a2>)
  // CHECK-NEXT: ee.stf.64.xp f1, f0, a2, a3
  %p17 = esppie.ee.stf.64.xp %f0, %f1, %p16, %a3
      : (!esppie.fr<f0>, !esppie.fr<f1>, !esppie.ar<a2>, !esppie.ar<a3>) -> !esppie.ar<a2>

  // Accumulator saves and restores.
  // CHECK-NEXT: ee.ld.accx.ip a2, -1024
  %accx, %p18 = esppie.ee.ld.accx.ip %p17, -1024 : (!esppie.ar<a2>) -> (!esppie.accx, !esppie.ar<a2>)
  // CHECK-NEXT: ee.st.accx.ip a2, 1016
  %p19 = esppie.ee.st.accx.ip %accx, %p18, 1016 : (!esppie.accx, !esppie.ar<a2>) -> !esppie.ar<a2>
  // CHECK-NEXT: ee.ldqa.s8.128.ip a2, -2048
  %qaccL, %qaccH, %p20 = esppie.ee.ldqa.s8.128.ip %p19, -2048
      : (!esppie.ar<a2>) -> (!esppie.qacc_l, !esppie.qacc_h, !esppie.ar<a2>)
  // CHECK-NEXT: ee.ldqa.s16.128.xp a2, a3
  %qaccL1, %qaccH1, %p21 = esppie.ee.ldqa.s16.128.xp %p20, %a3
      : (!esppie.ar<a2>, !esppie.ar<a3>) -> (!esppie.qacc_l, !esppie.qacc_h, !esppie.ar<a2>)
  // CHECK-NEXT: ee.ld.qacc_h.h.32.ip a2, -512
  %qaccH2, %p22 = esppie.ee.ld.qacc_h.h.32.ip %qaccH1, %p21, -512
      : (!esppie.qacc_h, !esppie.ar<a2>) -> (!esppie.qacc_h, !esppie.ar<a2>)
  // CHECK-NEXT: ee.ld.qacc_l.l.128.ip a2, 2032
  %qaccL2, %p23 = esppie.ee.ld.qacc_l.l.128.ip %qaccL1, %p22, 2032
      : (!esppie.qacc_l, !esppie.ar<a2>) -> (!esppie.qacc_l, !esppie.ar<a2>)
  // CHECK-NEXT: ee.st.qacc_h.l.128.ip a2, 2032
  %p24 = esppie.ee.st.qacc_h.l.128.ip %qaccH2, %p23, 2032
      : (!esppie.qacc_h, !esppie.ar<a2>) -> !esppie.ar<a2>
  // CHECK-NEXT: ee.st.qacc_l.h.32.ip a2, 508
  %p25 = esppie.ee.st.qacc_l.h.32.ip %qaccL2, %p24, 508
      : (!esppie.qacc_l, !esppie.ar<a2>) -> !esppie.ar<a2>
  // CHECK-NEXT: retw
  return
}

// CHECK-LABEL: moves:
// CHECK-NEXT:  entry   sp, 32
func.func @moves(%a2: !esppie.ar<a2>) {
  // CHECK-NEXT: ee.zero.q q0
  %q0 = esppie.ee.zero.q : () -> !esppie.qr<q0>
  // CHECK-NEXT: mv.qr q1, q0
  %q1 = esppie.mv.qr %q0 : (!esppie.qr<q0>) -> !esppie.qr<q1>
  // CHECK-NEXT: ee.movi.32.a q0, a3, 3
  %a3 = esppie.ee.movi.32.a %q0, 3 : (!esppie.qr<q0>) -> !esppie.ar<a3>
  // CHECK-NEXT: ee.movi.32.q q0, a2, 0
  %q0b = esppie.ee.movi.32.q %q0, %a2, 0 : (!esppie.qr<q0>, !esppie.ar<a2>) -> !esppie.qr<q0>
  // CHECK-NEXT: ee.vzip.8 q0, q1
  %z0, %z1 = esppie.ee.vzip.8 %q0b, %q1
      : (!esppie.qr<q0>, !esppie.qr<q1>) -> (!esppie.qr<q0>, !esppie.qr<q1>)
  // CHECK-NEXT: ee.vunzip.32 q0, q1
  %u0, %u1 = esppie.ee.vunzip.32 %z0, %z1
      : (!esppie.qr<q0>, !esppie.qr<q1>) -> (!esppie.qr<q0>, !esppie.qr<q1>)

  // CHECK-NEXT: ee.zero.accx
  %accx = esppie.ee.zero.accx : () -> !esppie.accx
  // CHECK-NEXT: ee.zero.qacc
  %qaccL, %qaccH = esppie.ee.zero.qacc : () -> (!esppie.qacc_l, !esppie.qacc_h)
  // CHECK-NEXT: ee.mov.s16.qacc q0
  %qaccL1, %qaccH1 = esppie.ee.mov.s16.qacc %u0 : (!esppie.qr<q0>) -> (!esppie.qacc_l, !esppie.qacc_h)

  // Special registers.
  // CHECK-NEXT: wsr.sar a2
  %sar = esppie.wsr.sar %a2 : (!esppie.ar<a2>) -> !esppie.sar
  // CHECK-NEXT: rsr.sar a3
  %a3b = esppie.rsr.sar %sar : (!esppie.sar) -> !esppie.ar<a3>
  // CHECK-NEXT: wur.sar_byte a2
  %sarByte = esppie.wur.sar_byte %a2 : (!esppie.ar<a2>) -> !esppie.sar_byte
  // CHECK-NEXT: rur.sar_byte a3
  %a3c = esppie.rur.sar_byte %sarByte : (!esppie.sar_byte) -> !esppie.ar<a3>
  // CHECK-NEXT: wur.accx_0 a2
  %accx1 = esppie.wur.accx_0 %accx, %a2 : (!esppie.accx, !esppie.ar<a2>) -> !esppie.accx
  // CHECK-NEXT: wur.accx_1 a2
  %accx2 = esppie.wur.accx_1 %accx1, %a2 : (!esppie.accx, !esppie.ar<a2>) -> !esppie.accx
  // CHECK-NEXT: rur.accx_0 a3
  %low = esppie.rur.accx_0 %accx2 : (!esppie.accx) -> !esppie.ar<a3>
  // CHECK-NEXT: rur.accx_1 a3
  %high = esppie.rur.accx_1 %accx2 : (!esppie.accx) -> !esppie.ar<a3>
  return
}

// CHECK-LABEL: arithmetic:
// CHECK-NEXT:  entry   sp, 32
func.func @arithmetic(%a2: !esppie.ar<a2>, %a3: !esppie.ar<a3>) {
  %q0 = esppie.ee.zero.q : () -> !esppie.qr<q0>
  %q1 = esppie.ee.zero.q : () -> !esppie.qr<q1>
  %q3 = esppie.ee.zero.q : () -> !esppie.qr<q3>
  // CHECK: ee.vadds.s8 q2, q0, q1
  %sum = esppie.ee.vadds.s8 %q0, %q1 : (!esppie.qr<q0>, !esppie.qr<q1>) -> !esppie.qr<q2>
  // CHECK-NEXT: ee.vadds.s8.ld.incp q3, a2, q2, q0, q1
  %next, %p0, %sum1 = esppie.ee.vadds.s8.ld.incp %a2, %q0, %q1
      : (!esppie.ar<a2>, !esppie.qr<q0>, !esppie.qr<q1>) -> (!esppie.qr<q3>, !esppie.ar<a2>, !esppie.qr<q2>)
  // CHECK-NEXT: ee.vsubs.s16.st.incp q3, a2, q2, q0, q1
  %p1, %difference = esppie.ee.vsubs.s16.st.incp %next, %p0, %q0, %q1
      : (!esppie.qr<q3>, !esppie.ar<a2>, !esppie.qr<q0>, !esppie.qr<q1>) -> (!esppie.ar<a2>, !esppie.qr<q2>)
  // CHECK-NEXT: ee.vmax.s32 q2, q0, q1
  %maximum = esppie.ee.vmax.s32 %q0, %q1 : (!esppie.qr<q0>, !esppie.qr<q1>) -> !esppie.qr<q2>
  // CHECK-NEXT: ee.vmin.s16.st.incp q3, a2, q2, q0, q1
  %p2, %minimum = esppie.ee.vmin.s16.st.incp %q3, %p1, %q0, %q1
      : (!esppie.qr<q3>, !esppie.ar<a2>, !esppie.qr<q0>, !esppie.qr<q1>) -> (!esppie.ar<a2>, !esppie.qr<q2>)

  // ee.vmul.* shift by SAR.
  %sar = esppie.wsr.sar %a3 : (!esppie.ar<a3>) -> !esppie.sar
  // CHECK: ee.vmul.s8 q2, q0, q1
  %product = esppie.ee.vmul.s8 %sar, %q0, %q1
      : (!esppie.sar, !esppie.qr<q0>, !esppie.qr<q1>) -> !esppie.qr<q2>
  // CHECK-NEXT: ee.vmul.s16.ld.incp q3, a2, q2, q0, q1
  %next1, %p3, %product1 = esppie.ee.vmul.s16.ld.incp %sar, %p2, %q0, %q1
      : (!esppie.sar, !esppie.ar<a2>, !esppie.qr<q0>, !esppie.qr<q1>) -> (!esppie.qr<q3>, !esppie.ar<a2>, !esppie.qr<q2>)
  // CHECK-NEXT: ee.vsl.32 q2, q0
  %shiftedLeft = esppie.ee.vsl.32 %sar, %q0 : (!esppie.sar, !esppie.qr<q0>) -> !esppie.qr<q2>
  // CHECK-NEXT: ee.vsr.32 q2, q0
  %shiftedRight = esppie.ee.vsr.32 %sar, %q0 : (!esppie.sar, !esppie.qr<q0>) -> !esppie.qr<q2>

  // CHECK-NEXT: ee.vcmp.eq.s8 q2, q0, q1
  %equal = esppie.ee.vcmp.eq.s8 %q0, %q1 : (!esppie.qr<q0>, !esppie.qr<q1>) -> !esppie.qr<q2>
  // CHECK-NEXT: ee.vcmp.lt.s16 q2, q0, q1
  %less = esppie.ee.vcmp.lt.s16 %q0, %q1 : (!esppie.qr<q0>, !esppie.qr<q1>) -> !esppie.qr<q2>
  // CHECK-NEXT: ee.vcmp.gt.s32 q2, q0, q1
  %greater = esppie.ee.vcmp.gt.s32 %q0, %q1 : (!esppie.qr<q0>, !esppie.qr<q1>) -> !esppie.qr<q2>
  // CHECK-NEXT: ee.andq q2, q0, q1
  %and = esppie.ee.andq %q0, %q1 : (!esppie.qr<q0>, !esppie.qr<q1>) -> !esppie.qr<q2>
  // CHECK-NEXT: ee.orq q2, q0, q1
  %or = esppie.ee.orq %q0, %q1 : (!esppie.qr<q0>, !esppie.qr<q1>) -> !esppie.qr<q2>
  // CHECK-NEXT: ee.xorq q2, q0, q1
  %xor = esppie.ee.xorq %q0, %q1 : (!esppie.qr<q0>, !esppie.qr<q1>) -> !esppie.qr<q2>
  // CHECK-NEXT: ee.notq q2, q0
  %not = esppie.ee.notq %q0 : (!esppie.qr<q0>) -> !esppie.qr<q2>

  // CHECK-NEXT: ee.vrelu.s8 q0, a2, a3
  %relu = esppie.ee.vrelu.s8 %q0, %a2, %a3
      : (!esppie.qr<q0>, !esppie.ar<a2>, !esppie.ar<a3>) -> !esppie.qr<q0>
  // CHECK-NEXT: ee.vprelu.s16 q2, q0, q1, a2
  %prelu = esppie.ee.vprelu.s16 %relu, %q1, %a2
      : (!esppie.qr<q0>, !esppie.qr<q1>, !esppie.ar<a2>) -> !esppie.qr<q2>
  return
}

// CHECK-LABEL: multiply_accumulate:
// CHECK-NEXT:  entry   sp, 32
func.func @multiply_accumulate(%a2: !esppie.ar<a2>, %a3: !esppie.ar<a3>) {
  %q0 = esppie.ee.zero.q : () -> !esppie.qr<q0>
  %q1 = esppie.ee.zero.q : () -> !esppie.qr<q1>
  %accx = esppie.ee.zero.accx : () -> !esppie.accx
  // CHECK: ee.vmulas.s8.accx q0, q1
  %accx1 = esppie.ee.vmulas.s8.accx %accx, %q0, %q1
      : (!esppie.accx, !esppie.qr<q0>, !esppie.qr<q1>) -> !esppie.accx
  // CHECK-NEXT: ee.vmulas.s8.accx.ld.ip q3, a2, -512, q0, q1
  %q3, %p0, %accx2 = esppie.ee.vmulas.s8.accx.ld.ip %accx1, %a2, -512, %q0, %q1
      : (!esppie.accx, !esppie.ar<a2>, !esppie.qr<q0>, !esppie.qr<q1>) -> (!esppie.qr<q3>, !esppie.ar<a2>, !esppie.accx)
  // CHECK-NEXT: ee.vmulas.s16.accx.ld.xp q3, a2, a3, q0, q1
  %q3b, %p1, %accx3 = esppie.ee.vmulas.s16.accx.ld.xp %accx2, %p0, %a3, %q0, %q1
      : (!esppie.accx, !esppie.ar<a2>, !esppie.ar<a3>, !esppie.qr<q0>, !esppie.qr<q1>) -> (!esppie.qr<q3>, !esppie.ar<a2>, !esppie.accx)
  // CHECK-NEXT: ee.srs.accx a4, a3, 0
  %result, %accx4 = esppie.ee.srs.accx %accx3, %a3
      : (!esppie.accx, !esppie.ar<a3>) -> (!esppie.ar<a4>, !esppie.accx)

  %qaccL, %qaccH = esppie.ee.zero.qacc : () -> (!esppie.qacc_l, !esppie.qacc_h)
  // CHECK: ee.vmulas.s16.qacc q0, q1
  %qaccL1, %qaccH1 = esppie.ee.vmulas.s16.qacc %qaccL, %qaccH, %q0, %q1
      : (!esppie.qacc_l, !esppie.qacc_h, !esppie.qr<q0>, !esppie.qr<q1>) -> (!esppie.qacc_l, !esppie.qacc_h)
  // CHECK-NEXT: ee.vmulas.s16.qacc.ld.ip q3, a2, 496, q0, q1
  %q3c, %p2, %qaccL2, %qaccH2 = esppie.ee.vmulas.s16.qacc.ld.ip %qaccL1, %qaccH1, %p1, 496, %q0, %q1
      : (!esppie.qacc_l, !esppie.qacc_h, !esppie.ar<a2>, !esppie.qr<q0>, !esppie.qr<q1>) -> (!esppie.qr<q3>, !esppie.ar<a2>, !esppie.qacc_l, !esppie.qacc_h)
  // CHECK-NEXT: ee.vmulas.s8.qacc.ld.xp q3, a2, a3, q0, q1
  %q3d, %p3, %qaccL3, %qaccH3 = esppie.ee.vmulas.s8.qacc.ld.xp %qaccL2, %qaccH2, %p2, %a3, %q0, %q1
      : (!esppie.qacc_l, !esppie.qacc_h, !esppie.ar<a2>, !esppie.ar<a3>, !esppie.qr<q0>, !esppie.qr<q1>) -> (!esppie.qr<q3>, !esppie.ar<a2>, !esppie.qacc_l, !esppie.qacc_h)
  // CHECK-NEXT: ee.vmulas.s8.qacc.ldbc.incp q3, a2, q0, q1
  %q3e, %p4, %qaccL4, %qaccH4 = esppie.ee.vmulas.s8.qacc.ldbc.incp %qaccL3, %qaccH3, %p3, %q0, %q1
      : (!esppie.qacc_l, !esppie.qacc_h, !esppie.ar<a2>, !esppie.qr<q0>, !esppie.qr<q1>) -> (!esppie.qr<q3>, !esppie.ar<a2>, !esppie.qacc_l, !esppie.qacc_h)
  // CHECK-NEXT: ee.vsmulas.s8.qacc q0, q1, 15
  %qaccL5, %qaccH5 = esppie.ee.vsmulas.s8.qacc %qaccL4, %qaccH4, %q0, %q1, 15
      : (!esppie.qacc_l, !esppie.qacc_h, !esppie.qr<q0>, !esppie.qr<q1>) -> (!esppie.qacc_l, !esppie.qacc_h)
  // CHECK-NEXT: ee.vsmulas.s16.qacc.ld.incp q3, a2, q0, q1, 7
  %q3f, %p5, %qaccL6, %qaccH6 = esppie.ee.vsmulas.s16.qacc.ld.incp %qaccL5, %qaccH5, %p4, %q0, %q1, 7
      : (!esppie.qacc_l, !esppie.qacc_h, !esppie.ar<a2>, !esppie.qr<q0>, !esppie.qr<q1>) -> (!esppie.qr<q3>, !esppie.ar<a2>, !esppie.qacc_l, !esppie.qacc_h)
  // CHECK-NEXT: ee.srcmb.s8.qacc q2, a3, 0
  %bytes, %qaccL7, %qaccH7 = esppie.ee.srcmb.s8.qacc %qaccL6, %qaccH6, %a3
      : (!esppie.qacc_l, !esppie.qacc_h, !esppie.ar<a3>) -> (!esppie.qr<q2>, !esppie.qacc_l, !esppie.qacc_h)
  return
}

// CHECK-LABEL: unaligned:
// CHECK-NEXT:  entry   sp, 32
func.func @unaligned(%a2: !esppie.ar<a2>, %a3: !esppie.ar<a3>) {
  %q0, %p0, %sarByte = esppie.ee.ld.128.usar.ip %a2, 16
      : (!esppie.ar<a2>) -> (!esppie.qr<q0>, !esppie.ar<a2>, !esppie.sar_byte)
  %q1, %p1 = esppie.ee.vld.128.ip %p0, 16 : (!esppie.ar<a2>) -> (!esppie.qr<q1>, !esppie.ar<a2>)
  // CHECK: ee.src.q q2, q0, q1
  %block = esppie.ee.src.q %sarByte, %q0, %q1
      : (!esppie.sar_byte, !esppie.qr<q0>, !esppie.qr<q1>) -> !esppie.qr<q2>
  // CHECK-NEXT: ee.src.q.qup q2, q0, q1
  %block1, %q0b = esppie.ee.src.q.qup %sarByte, %q0, %q1
      : (!esppie.sar_byte, !esppie.qr<q0>, !esppie.qr<q1>) -> (!esppie.qr<q2>, !esppie.qr<q0>)
  // CHECK-NEXT: ee.src.q.ld.ip q3, a2, -2048, q0, q1
  %q3, %p2, %q0c = esppie.ee.src.q.ld.ip %sarByte, %p1, -2048, %q0b, %q1
      : (!esppie.sar_byte, !esppie.ar<a2>, !esppie.qr<q0>, !esppie.qr<q1>) -> (!esppie.qr<q3>, !esppie.ar<a2>, !esppie.qr<q0>)
  // CHECK-NEXT: ee.src.q.ld.xp q3, a2, a3, q0, q1
  %q3b, %p3, %q0d = esppie.ee.src.q.ld.xp %sarByte, %p2, %a3, %q0c, %q1
      : (!esppie.sar_byte, !esppie.ar<a2>, !esppie.ar<a3>, !esppie.qr<q0>, !esppie.qr<q1>) -> (!esppie.qr<q3>, !esppie.ar<a2>, !esppie.qr<q0>)
  // CHECK-NEXT: ee.slci.2q q1, q0, 15
  %s1, %s0 = esppie.ee.slci.2q %q1, %q0d, 15
      : (!esppie.qr<q1>, !esppie.qr<q0>) -> (!esppie.qr<q1>, !esppie.qr<q0>)
  // CHECK-NEXT: ee.srci.2q q1, q0, 0
  %r1, %r0 = esppie.ee.srci.2q %s1, %s0, 0
      : (!esppie.qr<q1>, !esppie.qr<q0>) -> (!esppie.qr<q1>, !esppie.qr<q0>)
  return
}
