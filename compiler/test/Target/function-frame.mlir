// RUN: ee-translate --esppie-to-asm %s | FileCheck %s

// CHECK:      .section .iram1.empty_kernel, "ax", @progbits
// CHECK-NEXT: .global empty_kernel
// CHECK-NEXT: .type empty_kernel, @function
// CHECK-NEXT: .align 4
// CHECK-NEXT: empty_kernel:
// CHECK-NEXT: entry   sp, 32
// CHECK-NEXT: retw
// CHECK-NEXT: .size empty_kernel, .-empty_kernel
func.func @empty_kernel() {
  return
}
