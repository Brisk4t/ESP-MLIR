// What esppie-assign-registers can't do yet is an error on the op.
// RUN: ee-opt %s -esppie-assign-registers -split-input-file -verify-diagnostics

// No spilling: 17 floats live at once don't fit in f0..f15.
func.func @too_many_floats(%zero: !esppie.ar) {
  %f0 = esppie.wfr %zero : !esppie.ar -> !esppie.fr
  %f1 = esppie.wfr %zero : !esppie.ar -> !esppie.fr
  %f2 = esppie.wfr %zero : !esppie.ar -> !esppie.fr
  %f3 = esppie.wfr %zero : !esppie.ar -> !esppie.fr
  %f4 = esppie.wfr %zero : !esppie.ar -> !esppie.fr
  %f5 = esppie.wfr %zero : !esppie.ar -> !esppie.fr
  %f6 = esppie.wfr %zero : !esppie.ar -> !esppie.fr
  %f7 = esppie.wfr %zero : !esppie.ar -> !esppie.fr
  %f8 = esppie.wfr %zero : !esppie.ar -> !esppie.fr
  %f9 = esppie.wfr %zero : !esppie.ar -> !esppie.fr
  %f10 = esppie.wfr %zero : !esppie.ar -> !esppie.fr
  %f11 = esppie.wfr %zero : !esppie.ar -> !esppie.fr
  %f12 = esppie.wfr %zero : !esppie.ar -> !esppie.fr
  %f13 = esppie.wfr %zero : !esppie.ar -> !esppie.fr
  %f14 = esppie.wfr %zero : !esppie.ar -> !esppie.fr
  %f15 = esppie.wfr %zero : !esppie.ar -> !esppie.fr
  // expected-error @+1 {{ran out of f registers: all 16 hold live values here (spilling isn't supported)}}
  %f16 = esppie.wfr %zero : !esppie.ar -> !esppie.fr
  %address0 = esppie.movi 0 : !esppie.ar
  %next0 = esppie.ee.stf.128.ip %f0, %f1, %f2, %f3, %address0, 16
      : !esppie.fr, !esppie.fr, !esppie.fr, !esppie.fr, !esppie.ar
  %address1 = esppie.movi 0 : !esppie.ar
  %next1 = esppie.ee.stf.128.ip %f4, %f5, %f6, %f7, %address1, 16
      : !esppie.fr, !esppie.fr, !esppie.fr, !esppie.fr, !esppie.ar
  %address2 = esppie.movi 0 : !esppie.ar
  %next2 = esppie.ee.stf.128.ip %f8, %f9, %f10, %f11, %address2, 16
      : !esppie.fr, !esppie.fr, !esppie.fr, !esppie.fr, !esppie.ar
  %address3 = esppie.movi 0 : !esppie.ar
  %next3 = esppie.ee.stf.128.ip %f12, %f13, %f14, %f15, %address3, 16
      : !esppie.fr, !esppie.fr, !esppie.fr, !esppie.fr, !esppie.ar
  %address4 = esppie.movi 0 : !esppie.ar
  %next4 = esppie.ee.stf.128.ip %f16, %f16, %f16, %f16, %address4, 16
      : !esppie.fr, !esppie.fr, !esppie.fr, !esppie.fr, !esppie.ar
  return
}

// -----

// Arguments past a7 arrive on the stack.
// expected-error @+1 {{more than 6 arguments; the rest would arrive on the stack, which isn't supported yet}}
func.func @too_many_arguments(%a: !esppie.ar, %b: !esppie.ar, %c: !esppie.ar, %d: !esppie.ar,
                              %e: !esppie.ar, %f: !esppie.ar, %g: !esppie.ar) {
  return
}

// -----

// There is one ACCX: a second accumulation can't start while the first is
// still live.
func.func @two_accumulators(%zero: !esppie.ar) {
  %first = esppie.ee.zero.accx : () -> !esppie.accx
  // expected-error @+1 {{result is written to ACCX, which holds another live value here (there is one ACCX register, so its values can't overlap)}}
  %second = esppie.ee.zero.accx : () -> !esppie.accx
  %low = esppie.rur.accx_0 %first : (!esppie.accx) -> !esppie.ar
  %high = esppie.rur.accx_0 %second : (!esppie.accx) -> !esppie.ar
  return
}

// -----

// An accumulator can't be kept and accumulated into at once: that would
// need a copy of ACCX.
func.func @accumulator_kept(%zero: !esppie.ar) {
  %vector = esppie.ee.zero.q : () -> !esppie.qr
  %sum = esppie.ee.zero.accx : () -> !esppie.accx
  // expected-error @+1 {{can't copy a value of type '!esppie.accx' (it is still needed after this op overwrites it): there is only one such register, so only one of its values can be live at a time}}
  %more = esppie.ee.vmulas.s8.accx %sum, %vector, %vector
      : (!esppie.accx, !esppie.qr, !esppie.qr) -> !esppie.accx
  %low = esppie.rur.accx_0 %sum : (!esppie.accx) -> !esppie.ar
  return
}
