// The printer can only name registers that esppie-assign-registers has
// assigned; an unassigned one is an error on the op, not a blank in the .S.
// RUN: not ee-translate --esppie-to-asm %s 2>&1 | FileCheck %s

func.func @unassigned(%source: !esppie.ar<a2>) {
  // CHECK: error: no register assigned to a value of type '!esppie.ar'; run esppie-assign-registers first
  %copy = esppie.mov %source : !esppie.ar<a2> -> !esppie.ar
  return
}
