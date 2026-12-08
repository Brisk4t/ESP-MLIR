// One of each esppie op, with registers already assigned (as
// esppie-assign-registers will leave them), printed as assembly.
// RUN: ee-translate --esppie-to-asm %s | FileCheck %s

// CHECK-LABEL: every_instruction:
// CHECK-NEXT:  entry   sp, 32
func.func @every_instruction(%input: !esppie.ar<a2>, %filter: !esppie.ar<a3>, %output: !esppie.ar<a4>) {
  // Integer and address arithmetic. Immediates print signed.
  // CHECK-NEXT: movi    a5, -2048
  %constant = esppie.movi -2048 : !esppie.ar<a5>
  // CHECK-NEXT: mov     a6, a5
  %copy = esppie.mov %constant : !esppie.ar<a5> -> !esppie.ar<a6>
  // CHECK-NEXT: add     a6, a6, a5
  %sum = esppie.add %copy, %constant : !esppie.ar<a6>, !esppie.ar<a5> -> !esppie.ar<a6>
  // CHECK-NEXT: addi    a5, a5, -128
  %step = esppie.addi %constant, -128 : !esppie.ar<a5> -> !esppie.ar<a5>
  // CHECK-NEXT: slli    a6, a6, 2
  %bytes = esppie.slli %sum, 2 : !esppie.ar<a6> -> !esppie.ar<a6>
  // CHECK-NEXT: l32i    a7, a2, 1020
  %loaded = esppie.l32i %input, 1020 : !esppie.ar<a2> -> !esppie.ar<a7>
  // CHECK-NEXT: s32i    a7, a4, 1020
  esppie.s32i %loaded, %output, 1020 : !esppie.ar<a7>, !esppie.ar<a4>

  // Four-float loads and stores list the lanes highest first.
  // CHECK-NEXT: ee.ldf.128.ip f3, f2, f1, f0, a2, -128
  %input_next, %in0, %in1, %in2, %in3 = esppie.ee.ldf.128.ip %input, -128
      : !esppie.ar<a2> -> !esppie.fr<f0>, !esppie.fr<f1>, !esppie.fr<f2>, !esppie.fr<f3>
  // CHECK-NEXT: ee.ldf.128.xp f7, f6, f5, f4, a3, a6
  %filter_next, %w0, %w1, %w2, %w3 = esppie.ee.ldf.128.xp %filter, %bytes
      : !esppie.ar<a3>, !esppie.ar<a6> -> !esppie.fr<f4>, !esppie.fr<f5>, !esppie.fr<f6>, !esppie.fr<f7>

  // CHECK-NEXT: movi    a8, 0
  // CHECK-NEXT: wfr     f8, a8
  %zero = esppie.movi 0 : !esppie.ar<a8>
  %sum0 = esppie.wfr %zero : !esppie.ar<a8> -> !esppie.fr<f8>

  // Loops: each gets its own label, so the inner bnez branches to its own
  // start and the outer one to the outer start.
  // CHECK-NEXT: movi    a9, 4
  %rows = esppie.movi 4 : !esppie.ar<a9>
  // CHECK-NEXT: movi    a10, 3
  %taps = esppie.movi 3 : !esppie.ar<a10>
  // CHECK-NEXT: [[OUTER:\.Levery_instruction_[0-9]+]]:
  %rows_left, %total = esppie.bnez_loop iter_args(%row_counter = %rows, %row_sum = %sum0)
      -> (!esppie.ar<a9>, !esppie.fr<f8>) {
    // CHECK-NEXT: movi    a11, 2
    %columns = esppie.movi 2 : !esppie.ar<a11>
    // CHECK-NEXT: [[INNER:\.Levery_instruction_[0-9]+]]:
    %columns_left, %column_sum = esppie.bnez_loop iter_args(%column_counter = %columns, %column_acc = %row_sum)
        -> (!esppie.ar<a11>, !esppie.fr<f8>) {
      // CHECK-NEXT: loopnez a10, [[END:\.Levery_instruction_[0-9]+]]
      %tap_sum = esppie.loopnez %taps : !esppie.ar<a10> iter_args(%acc = %column_acc) -> (!esppie.fr<f8>) {
        // CHECK-NEXT: madd.s  f8, f0, f4
        %next = esppie.madd.s %acc, %in0, %w0 : !esppie.fr<f8>, !esppie.fr<f0>, !esppie.fr<f4>
        esppie.yield %next : !esppie.fr<f8>
      }
      // CHECK-NEXT: [[END]]:
      // CHECK-NEXT: addi    a11, a11, -1
      %column_decremented = esppie.addi %column_counter, -1 : !esppie.ar<a11> -> !esppie.ar<a11>
      // CHECK-NEXT: bnez    a11, [[INNER]]
      esppie.yield %column_decremented, %tap_sum : !esppie.ar<a11>, !esppie.fr<f8>
    }
    // CHECK-NEXT: addi    a9, a9, -1
    %row_decremented = esppie.addi %row_counter, -1 : !esppie.ar<a9> -> !esppie.ar<a9>
    // CHECK-NEXT: bnez    a9, [[OUTER]]
    esppie.yield %row_decremented, %column_sum : !esppie.ar<a9>, !esppie.fr<f8>
  }

  // CHECK-NEXT: ee.stf.128.ip f3, f2, f1, f8, a4, 16
  %output_next = esppie.ee.stf.128.ip %total, %in1, %in2, %in3, %output, 16
      : !esppie.fr<f8>, !esppie.fr<f1>, !esppie.fr<f2>, !esppie.fr<f3>, !esppie.ar<a4>
  // CHECK-NEXT: ee.stf.128.xp f7, f6, f5, f4, a4, a5
  %output_after = esppie.ee.stf.128.xp %w0, %w1, %w2, %w3, %output_next, %step
      : !esppie.fr<f4>, !esppie.fr<f5>, !esppie.fr<f6>, !esppie.fr<f7>, !esppie.ar<a4>, !esppie.ar<a5>

  // CHECK-NEXT: retw
  // CHECK-NEXT: .size every_instruction, .-every_instruction
  return
}

// The scalar float instructions, and and, sub, min and movltz, as the
// sigmoid kernels use them.
// CHECK-LABEL: scalar_float_instructions:
// CHECK-NEXT:  entry   sp, 32
func.func @scalar_float_instructions(%data: !esppie.ar<a2>, %mask: !esppie.ar<a3>) {
  // CHECK-NEXT: l32i    a4, a2, 4
  %bits = esppie.l32i %data, 4 : !esppie.ar<a2> -> !esppie.ar<a4>
  // CHECK-NEXT: and     a5, a4, a3
  %magnitude = esppie.and %bits, %mask : (!esppie.ar<a4>, !esppie.ar<a3>) -> !esppie.ar<a5>
  // CHECK-NEXT: sub     a6, a3, a5
  %nan_test = esppie.sub %mask, %magnitude : (!esppie.ar<a3>, !esppie.ar<a5>) -> !esppie.ar<a6>
  // CHECK-NEXT: min     a7, a5, a3
  %limited = esppie.min %magnitude, %mask : (!esppie.ar<a5>, !esppie.ar<a3>) -> !esppie.ar<a7>
  // CHECK-NEXT: movltz  a7, a5, a6
  %clamped = esppie.movltz %limited, %magnitude, %nan_test
      : (!esppie.ar<a7>, !esppie.ar<a5>, !esppie.ar<a6>) -> !esppie.ar<a7>
  // CHECK-NEXT: lsi     f0, a2, 1020
  %x = esppie.lsi %data, 1020 : (!esppie.ar<a2>) -> !esppie.fr<f0>
  // CHECK-NEXT: const.s f1, 1
  %one = esppie.const.s 1 : () -> !esppie.fr<f1>
  // CHECK-NEXT: mul.s   f2, f0, f1
  %product = esppie.mul.s %x, %one : (!esppie.fr<f0>, !esppie.fr<f1>) -> !esppie.fr<f2>
  // CHECK-NEXT: add.s   f2, f2, f1
  %sum = esppie.add.s %product, %one : (!esppie.fr<f2>, !esppie.fr<f1>) -> !esppie.fr<f2>
  // CHECK-NEXT: sub.s   f3, f2, f0
  %difference = esppie.sub.s %sum, %x : (!esppie.fr<f2>, !esppie.fr<f0>) -> !esppie.fr<f3>
  // CHECK-NEXT: trunc.s a8, f3, 0
  %k = esppie.trunc.s %difference, 0 : (!esppie.fr<f3>) -> !esppie.ar<a8>
  // CHECK-NEXT: float.s f4, a8, 15
  %k_float = esppie.float.s %k, 15 : (!esppie.ar<a8>) -> !esppie.fr<f4>
  // CHECK-NEXT: movgez.s f4, f1, a4
  %picked = esppie.movgez.s %k_float, %one, %bits
      : (!esppie.fr<f4>, !esppie.fr<f1>, !esppie.ar<a4>) -> !esppie.fr<f4>
  // CHECK-NEXT: mov.s   f5, f4
  %copy = esppie.mov.s %picked : (!esppie.fr<f4>) -> !esppie.fr<f5>
  // CHECK-NEXT: neg.s   f5, f5
  %negated = esppie.neg.s %copy : (!esppie.fr<f5>) -> !esppie.fr<f5>
  // The divide's steps.
  // CHECK-NEXT: div0.s  f6, f2
  %seed = esppie.div0.s %sum : (!esppie.fr<f2>) -> !esppie.fr<f6>
  // CHECK-NEXT: nexp01.s f7, f2
  %mantissa = esppie.nexp01.s %sum : (!esppie.fr<f2>) -> !esppie.fr<f7>
  // CHECK-NEXT: maddn.s f6, f7, f6
  %refined = esppie.maddn.s %seed, %mantissa, %seed
      : (!esppie.fr<f6>, !esppie.fr<f7>, !esppie.fr<f6>) -> !esppie.fr<f6>
  // CHECK-NEXT: mkdadj.s f5, f0
  %adjust = esppie.mkdadj.s %negated, %x : (!esppie.fr<f5>, !esppie.fr<f0>) -> !esppie.fr<f5>
  // CHECK-NEXT: addexpm.s f7, f5
  %scaled_mantissa = esppie.addexpm.s %mantissa, %adjust
      : (!esppie.fr<f7>, !esppie.fr<f5>) -> !esppie.fr<f7>
  // CHECK-NEXT: addexp.s f6, f5
  %scaled = esppie.addexp.s %refined, %adjust : (!esppie.fr<f6>, !esppie.fr<f5>) -> !esppie.fr<f6>
  // CHECK-NEXT: divn.s  f7, f0, f6
  %quotient = esppie.divn.s %scaled_mantissa, %x, %scaled
      : (!esppie.fr<f7>, !esppie.fr<f0>, !esppie.fr<f6>) -> !esppie.fr<f7>
  // CHECK-NEXT: ssi     f7, a2, 0
  esppie.ssi %quotient, %data, 0 : (!esppie.fr<f7>, !esppie.ar<a2>) -> ()
  // CHECK-NEXT: retw
  return
}
