// esppie-assign-registers on hand-written IR with every register left
// unassigned. The CHECK lines give the registers; the ASM lines check that
// the printer accepts the result.
// RUN: ee-opt %s -esppie-assign-registers -split-input-file | FileCheck %s
// RUN: ee-opt %s -esppie-assign-registers -split-input-file | ee-translate --esppie-to-asm -split-input-file | FileCheck %s --check-prefix=ASM

// One tile of the 3x3 depthwise conv's shape: two pointers stepped through a
// loopnez as iter_args, two sums carried in f registers, then a store.
//   - arguments arrive in a2, a3, a4
//   - each iter_arg keeps its initial value's register, and the tied
//     updates (ldf.128.ip's address, madd.s's accumulator) land in it
//   - unused lanes get registers for the instruction to write, freed
//     right after
//   - loopnez's count is freed when the loop starts

// CHECK-LABEL: func.func @tile(
// CHECK-SAME:      %[[INPUT:.*]]: !esppie.ar<a2>, %[[FILTER:.*]]: !esppie.ar<a3>, %[[OUTPUT:.*]]: !esppie.ar<a4>)
func.func @tile(%input: !esppie.ar, %filter: !esppie.ar, %output: !esppie.ar) {
  // CHECK: esppie.movi 0 : !esppie.ar<a5>
  %zero = esppie.movi 0 : !esppie.ar
  // CHECK: esppie.wfr %{{.*}} : !esppie.ar<a5> -> !esppie.fr<f0>
  // CHECK: esppie.wfr %{{.*}} : !esppie.ar<a5> -> !esppie.fr<f1>
  %sum0 = esppie.wfr %zero : !esppie.ar -> !esppie.fr
  %sum1 = esppie.wfr %zero : !esppie.ar -> !esppie.fr
  // %zero is dead, so the count reuses a5.
  // CHECK: esppie.movi 3 : !esppie.ar<a5>
  %taps = esppie.movi 3 : !esppie.ar
  // CHECK: esppie.loopnez %{{.*}} : !esppie.ar<a5>
  // CHECK-SAME: -> (!esppie.ar<a2>, !esppie.ar<a3>, !esppie.fr<f0>, !esppie.fr<f1>)
  %sums:4 = esppie.loopnez %taps : !esppie.ar
      iter_args(%input_pointer = %input, %filter_pointer = %filter, %acc0 = %sum0, %acc1 = %sum1)
      -> (!esppie.ar, !esppie.ar, !esppie.fr, !esppie.fr) {
    // CHECK: esppie.ee.ldf.128.ip %{{.*}}, 16 : !esppie.ar<a2> -> !esppie.fr<f2>, !esppie.fr<f3>, !esppie.fr<f4>, !esppie.fr<f5>
    %input_next, %in0, %in1, %in2, %in3 = esppie.ee.ldf.128.ip %input_pointer, 16
        : !esppie.ar -> !esppie.fr, !esppie.fr, !esppie.fr, !esppie.fr
    // in2 and in3 are unused, so f4 and f5 are free again.
    // CHECK: esppie.ee.ldf.128.ip %{{.*}}, 16 : !esppie.ar<a3> -> !esppie.fr<f4>, !esppie.fr<f5>, !esppie.fr<f6>, !esppie.fr<f7>
    %filter_next, %w0, %w1, %w2, %w3 = esppie.ee.ldf.128.ip %filter_pointer, 16
        : !esppie.ar -> !esppie.fr, !esppie.fr, !esppie.fr, !esppie.fr
    // CHECK: esppie.madd.s %{{.*}} : !esppie.fr<f0>, !esppie.fr<f2>, !esppie.fr<f4>
    // CHECK: esppie.madd.s %{{.*}} : !esppie.fr<f1>, !esppie.fr<f3>, !esppie.fr<f5>
    %next0 = esppie.madd.s %acc0, %in0, %w0 : !esppie.fr, !esppie.fr, !esppie.fr
    %next1 = esppie.madd.s %acc1, %in1, %w1 : !esppie.fr, !esppie.fr, !esppie.fr
    // CHECK: esppie.yield %{{.*}} : !esppie.ar<a2>, !esppie.ar<a3>, !esppie.fr<f0>, !esppie.fr<f1>
    esppie.yield %input_next, %filter_next, %next0, %next1
        : !esppie.ar, !esppie.ar, !esppie.fr, !esppie.fr
  }
  // CHECK: esppie.ee.stf.128.ip %{{.*}} : !esppie.fr<f0>, !esppie.fr<f1>, !esppie.fr<f0>, !esppie.fr<f1>, !esppie.ar<a4>
  %output_next = esppie.ee.stf.128.ip %sums#2, %sums#3, %sums#2, %sums#3, %output, 16
      : !esppie.fr, !esppie.fr, !esppie.fr, !esppie.fr, !esppie.ar
  return
}

// ASM-LABEL: tile:
// ASM:      movi    a5, 0
// ASM-NEXT: wfr     f0, a5
// ASM-NEXT: wfr     f1, a5
// ASM-NEXT: movi    a5, 3
// ASM-NEXT: loopnez a5, [[END:\.Ltile_[0-9]+]]
// ASM-NEXT: ee.ldf.128.ip f5, f4, f3, f2, a2, 16
// ASM-NEXT: ee.ldf.128.ip f7, f6, f5, f4, a3, 16
// ASM-NEXT: madd.s  f0, f2, f4
// ASM-NEXT: madd.s  f1, f3, f5
// ASM-NEXT: [[END]]:
// ASM-NEXT: ee.stf.128.ip f1, f0, f1, f0, a4, 16

// -----

// An address still used after a post-increment load overwrites it gets a
// copy, which the load updates instead.

// CHECK-LABEL: func.func @address_used_again(
func.func @address_used_again(%base: !esppie.ar) {
  // CHECK: %[[COPY:.*]] = esppie.mov %{{.*}} : !esppie.ar<a2> -> !esppie.ar<a3>
  // CHECK: esppie.ee.ldf.128.ip %[[COPY]], 16 : !esppie.ar<a3>
  %next, %a, %b, %c, %d = esppie.ee.ldf.128.ip %base, 16
      : !esppie.ar -> !esppie.fr, !esppie.fr, !esppie.fr, !esppie.fr
  // The last use of %base: the load updates a2 itself.
  // CHECK: esppie.ee.ldf.128.ip %{{.*}}, 32 : !esppie.ar<a2>
  %again, %e, %f, %g, %h = esppie.ee.ldf.128.ip %base, 32
      : !esppie.ar -> !esppie.fr, !esppie.fr, !esppie.fr, !esppie.fr
  return
}

// ASM-LABEL: address_used_again:
// ASM:      mov     a3, a2
// ASM-NEXT: ee.ldf.128.ip f3, f2, f1, f0, a3, 16
// ASM-NEXT: ee.ldf.128.ip f3, f2, f1, f0, a2, 32

// -----

// A value from before a loop that the body uses stays in its register for
// the whole loop, even after its last use in the body's text: the next
// iteration reads it again. loopnez's count doesn't: the hardware has
// copied it.

// CHECK-LABEL: func.func @used_across_iterations(
// CHECK-SAME:      !esppie.ar<a2>, %{{.*}}: !esppie.ar<a3>)
func.func @used_across_iterations(%count: !esppie.ar, %step: !esppie.ar) {
  // CHECK: esppie.movi 0 : !esppie.ar<a4>
  %start = esppie.movi 0 : !esppie.ar
  %final = esppie.loopnez %count : !esppie.ar iter_args(%x = %start) -> (!esppie.ar) {
    // The count's a2 is free inside the body.
    // CHECK: esppie.add %{{.*}} : !esppie.ar<a4>, !esppie.ar<a3> -> !esppie.ar<a2>
    %y = esppie.add %x, %step : !esppie.ar, !esppie.ar -> !esppie.ar
    // %step's a3 is not, though this is after its last use in the body.
    // CHECK: esppie.movi 1 : !esppie.ar<a5>
    %one = esppie.movi 1 : !esppie.ar
    // The yielded value takes the iter_arg's a4.
    // CHECK: esppie.add %{{.*}} : !esppie.ar<a2>, !esppie.ar<a5> -> !esppie.ar<a4>
    %z = esppie.add %y, %one : !esppie.ar, !esppie.ar -> !esppie.ar
    esppie.yield %z : !esppie.ar
  }
  return
}

// ASM-LABEL: used_across_iterations:
// ASM:      movi    a4, 0
// ASM-NEXT: loopnez a2, [[END:\.Lused_across_iterations_[0-9]+]]
// ASM-NEXT: add     a2, a4, a3
// ASM-NEXT: movi    a5, 1
// ASM-NEXT: add     a4, a2, a5
// ASM-NEXT: [[END]]:

// -----

// bnez_loop's counter: the decrement lands back in the counter's register,
// so `bnez` tests it.

// CHECK-LABEL: func.func @count_down(
func.func @count_down(%rows: !esppie.ar) {
  // CHECK: esppie.addi %{{.*}}, -1 : !esppie.ar<a2> -> !esppie.ar<a2>
  %left = esppie.bnez_loop iter_args(%counter = %rows) -> (!esppie.ar) {
    %next = esppie.addi %counter, -1 : !esppie.ar -> !esppie.ar
    esppie.yield %next : !esppie.ar
  }
  return
}

// ASM-LABEL: count_down:
// ASM:      [[START:\.Lcount_down_[0-9]+]]:
// ASM-NEXT: addi    a2, a2, -1
// ASM-NEXT: bnez    a2, [[START]]

// -----

// When the yielded value is defined while the iter_arg's register is still
// busy (the counter is used after its decrement), it lands elsewhere and is
// copied into the iter_arg's register at the yield.

// CHECK-LABEL: func.func @yield_needs_copy(
func.func @yield_needs_copy(%rows: !esppie.ar) {
  %left = esppie.bnez_loop iter_args(%counter = %rows) -> (!esppie.ar) {
    // CHECK: esppie.addi %{{.*}}, -1 : !esppie.ar<a2> -> !esppie.ar<a3>
    %next = esppie.addi %counter, -1 : !esppie.ar -> !esppie.ar
    // a2 is kept for the iter_arg, so the shift doesn't take it.
    // CHECK: esppie.slli %{{.*}}, 2 : !esppie.ar<a2> -> !esppie.ar<a4>
    %scaled = esppie.slli %counter, 2 : !esppie.ar -> !esppie.ar
    // CHECK: %[[MOVED:.*]] = esppie.mov %{{.*}} : !esppie.ar<a3> -> !esppie.ar<a2>
    // CHECK: esppie.yield %[[MOVED]] : !esppie.ar<a2>
    esppie.yield %next : !esppie.ar
  }
  return
}

// ASM-LABEL: yield_needs_copy:
// ASM:      [[START:\.Lyield_needs_copy_[0-9]+]]:
// ASM-NEXT: addi    a3, a2, -1
// ASM-NEXT: slli    a4, a2, 2
// ASM-NEXT: mov     a2, a3
// ASM-NEXT: bnez    a2, [[START]]

// -----

// An int8 dot product into ACCX: the accumulator is an iter_arg, the
// multiply-accumulate-and-load overlaps each step with the next load, and
// the tied results (the addresses, ACCX) stay in their registers. ACCX is a
// file of one register, so its type has no number to assign.

// CHECK-LABEL: func.func @dot_product(
// CHECK-SAME:      %{{.*}}: !esppie.ar<a2>, %{{.*}}: !esppie.ar<a3>, %{{.*}}: !esppie.ar<a4>)
func.func @dot_product(%input: !esppie.ar, %filter: !esppie.ar, %output: !esppie.ar) {
  // CHECK: esppie.ee.zero.accx : () -> !esppie.accx
  %zero = esppie.ee.zero.accx : () -> !esppie.accx
  // CHECK: esppie.ee.vld.128.ip %{{.*}}, 16 : (!esppie.ar<a2>) -> (!esppie.qr<q0>, !esppie.ar<a2>)
  %x, %input1 = esppie.ee.vld.128.ip %input, 16 : (!esppie.ar) -> (!esppie.qr, !esppie.ar)
  %steps = esppie.movi 4 : !esppie.ar
  // CHECK: esppie.loopnez
  // CHECK-SAME: -> (!esppie.accx, !esppie.ar<a2>, !esppie.ar<a3>, !esppie.qr<q0>)
  %sum, %inputEnd, %filterEnd, %xLast = esppie.loopnez %steps : !esppie.ar
      iter_args(%accumulator = %zero, %inputPointer = %input1, %filterPointer = %filter,
                %current = %x)
      -> (!esppie.accx, !esppie.ar, !esppie.ar, !esppie.qr) {
    // CHECK: esppie.ee.vld.128.ip %{{.*}}, 16 : (!esppie.ar<a3>) -> (!esppie.qr<q1>, !esppie.ar<a3>)
    %w, %filterNext = esppie.ee.vld.128.ip %filterPointer, 16
        : (!esppie.ar) -> (!esppie.qr, !esppie.ar)
    // The next block can load into q0: the instruction reads %current
    // before the load writes it (esp-dl's kernels do the same).
    // CHECK: esppie.ee.vmulas.s8.accx.ld.ip %{{[^,]*}}, %{{[^,]*}}, 16,
    // CHECK-SAME: (!esppie.accx, !esppie.ar<a2>, !esppie.qr<q0>, !esppie.qr<q1>) -> (!esppie.qr<q0>, !esppie.ar<a2>, !esppie.accx)
    %xNext, %inputNext, %accumulatorNext = esppie.ee.vmulas.s8.accx.ld.ip %accumulator,
        %inputPointer, 16, %current, %w
        : (!esppie.accx, !esppie.ar, !esppie.qr, !esppie.qr) -> (!esppie.qr, !esppie.ar, !esppie.accx)
    esppie.yield %accumulatorNext, %inputNext, %filterNext, %xNext
        : !esppie.accx, !esppie.ar, !esppie.ar, !esppie.qr
  }
  %shift = esppie.movi 0 : !esppie.ar
  // CHECK: esppie.ee.srs.accx
  // CHECK-SAME: -> (!esppie.ar<a{{[0-9]+}}>, !esppie.accx)
  %result, %sumShifted = esppie.ee.srs.accx %sum, %shift
      : (!esppie.accx, !esppie.ar) -> (!esppie.ar, !esppie.accx)
  return
}

// ASM-LABEL: dot_product:
// ASM:      ee.zero.accx
// ASM-NEXT: ee.vld.128.ip q0, a2, 16
// ASM:      loopnez
// ASM-NEXT: ee.vld.128.ip q1, a3, 16
// ASM-NEXT: ee.vmulas.s8.accx.ld.ip q0, a2, 16, q0, q1
// ASM-NEXT: .Ldot_product_{{[0-9]+}}:
// ASM:      ee.srs.accx a{{[0-9]+}}, a{{[0-9]+}}, 0

// -----

// A q register that an in-place instruction overwrites while it's still
// needed is copied first, with mv.qr.

// CHECK-LABEL: func.func @vector_copy(
func.func @vector_copy(%input: !esppie.ar, %scale: !esppie.ar, %shift: !esppie.ar) {
  %x, %next = esppie.ee.vld.128.ip %input, 16 : (!esppie.ar) -> (!esppie.qr, !esppie.ar)
  // CHECK: %[[COPY:.*]] = esppie.mv.qr %{{.*}} : (!esppie.qr<q0>) -> !esppie.qr<q1>
  // CHECK: esppie.ee.vrelu.s8 %[[COPY]], {{.*}} -> !esppie.qr<q1>
  %relu = esppie.ee.vrelu.s8 %x, %scale, %shift
      : (!esppie.qr, !esppie.ar, !esppie.ar) -> !esppie.qr
  %sum = esppie.ee.vadds.s8 %x, %relu : (!esppie.qr, !esppie.qr) -> !esppie.qr
  %stored = esppie.ee.vst.128.ip %sum, %next, 16 : (!esppie.qr, !esppie.ar) -> !esppie.ar
  return
}

// -----

// An f register that madd.s overwrites while it's still needed is copied
// first, with mov.s. (This was an error before esppie had mov.s.)

// CHECK-LABEL: func.func @accumulator_used_again(
func.func @accumulator_used_again(%zero: !esppie.ar) {
  // CHECK: esppie.wfr %{{.*}} : !esppie.ar<a2> -> !esppie.fr<f0>
  %a = esppie.wfr %zero : !esppie.ar -> !esppie.fr
  // CHECK: %[[COPY:.*]] = esppie.mov.s %{{.*}} : (!esppie.fr<f0>) -> !esppie.fr<f1>
  // CHECK: esppie.madd.s %[[COPY]], {{.*}} : !esppie.fr<f1>, !esppie.fr<f0>, !esppie.fr<f0>
  %b = esppie.madd.s %a, %a, %a : !esppie.fr, !esppie.fr, !esppie.fr
  %c = esppie.madd.s %b, %a, %a : !esppie.fr, !esppie.fr, !esppie.fr
  return
}

// ASM-LABEL: accumulator_used_again:
// ASM:      wfr     f0, a2
// ASM-NEXT: mov.s   f1, f0
// ASM-NEXT: madd.s  f1, f0, f0
// ASM-NEXT: madd.s  f1, f0, f0

// -----

// A yielded value written in place (movgez.s, tied to %product) takes its
// iter_arg's register from the op that started the chain: the mul.s is
// offered f0 once %carried is dead, so the yield needs no copy.

// CHECK-LABEL: func.func @yield_through_tied_chain(
func.func @yield_through_tied_chain(%count: !esppie.ar, %sign: !esppie.ar) {
  // CHECK: esppie.const.s 1 : () -> !esppie.fr<f0>
  %one = esppie.const.s 1 : () -> !esppie.fr
  %last = esppie.loopnez %count : !esppie.ar iter_args(%carried = %one) -> (!esppie.fr) {
    // CHECK: esppie.const.s 0 : () -> !esppie.fr<f1>
    %zero = esppie.const.s 0 : () -> !esppie.fr
    // CHECK: esppie.mul.s %{{.*}} : (!esppie.fr<f0>, !esppie.fr<f1>) -> !esppie.fr<f0>
    %product = esppie.mul.s %carried, %zero : (!esppie.fr, !esppie.fr) -> !esppie.fr
    // CHECK: esppie.movgez.s %{{.*}} : (!esppie.fr<f0>, !esppie.fr<f1>, !esppie.ar<a3>) -> !esppie.fr<f0>
    %picked = esppie.movgez.s %product, %zero, %sign
        : (!esppie.fr, !esppie.fr, !esppie.ar) -> !esppie.fr
    // CHECK-NOT: esppie.mov.s
    // CHECK: esppie.yield %{{.*}} : !esppie.fr<f0>
    esppie.yield %picked : !esppie.fr
  }
  return
}

// ASM-LABEL: yield_through_tied_chain:
// ASM:      loopnez a2, [[END:\.L[a-z_0-9]+]]
// ASM-NEXT: const.s f1, 0
// ASM-NEXT: mul.s   f0, f0, f1
// ASM-NEXT: movgez.s f0, f1, a3
// ASM-NEXT: [[END]]:
