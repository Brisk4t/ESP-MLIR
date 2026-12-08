// esppie-lower-vector on int8 dots whose rows are far apart: one 32-lane
// dot (2 chunks of 16) per row, with the activation rows 4096 bytes apart
// and the weight rows 1024. The step from a row's last chunk to the next
// row's first doesn't fit the post-increment immediate of the access that
// makes it, so each of those accesses takes its .xp form, with the step in
// a register set before the loop:
//   ee.vld.128.ip               -2048 .. 2032   4096 - 16 = 4080 doesn't fit
//   ee.vmulas.s8.accx.ld.ip      -512 ..  496   1024 - 16 = 1008 doesn't fit
// RUN: ee-opt %s -esppie-lower-vector -esppie-assign-registers | ee-translate --esppie-to-asm | FileCheck %s

// CHECK-LABEL: strided_dots:
// CHECK-NEXT:  entry   sp, 32
// The steps, materialized once before the loop: 4080 = 255 << 4.
// CHECK-DAG:   movi    [[COUNT:a[0-9]+]], 4
// CHECK-DAG:   movi    [[WEIGHTS_STEP:a[0-9]+]], 1008
// CHECK-DAG:   movi    [[ACTIVATION_STEP:a[0-9]+]], 255
// CHECK-DAG:   slli    [[ACTIVATION_STEP]], [[ACTIVATION_STEP]], 4
// CHECK:       loopnez [[COUNT]], [[END:\.L[a-z0-9_]+]]
// CHECK-NEXT:  ee.zero.accx
// CHECK-NEXT:  ee.vld.128.ip [[X0:q[0-9]]], a2, 16
// CHECK-NEXT:  ee.vld.128.ip [[W0:q[0-9]]], a3, 16
// CHECK-NEXT:  ee.vld.128.xp [[X1:q[0-9]]], a2, [[ACTIVATION_STEP]]
// CHECK-NEXT:  ee.vmulas.s8.accx.ld.xp [[W1:q[0-9]]], a3, [[WEIGHTS_STEP]], [[X0]], [[W0]]
// CHECK-NEXT:  ee.vmulas.s8.accx [[X1]], [[W1]]
// CHECK-NEXT:  rur.accx_0 [[SUM:a[0-9]+]]
// CHECK-NEXT:  s32i    [[SUM]], a4, 0
// CHECK-NEXT:  addi    a4, a4, 4
// CHECK-NEXT:  [[END]]:
// CHECK-NEXT:  retw

func.func @strided_dots(%activation: memref<4x4096xi8>, %weights: memref<4x1024xi8>,
                        %dots: memref<4xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %padding = ub.poison : i8
  %zero = arith.constant dense<0> : vector<1xi32>
  scf.for %row = %c0 to %c4 step %c1 {
    %x = vector.transfer_read %activation[%row, %c0], %padding {in_bounds = [true]}
        : memref<4x4096xi8>, vector<32xi8>
    %w = vector.transfer_read %weights[%row, %c0], %padding {in_bounds = [true]}
        : memref<4x1024xi8>, vector<32xi8>
    %x32 = arith.extsi %x : vector<32xi8> to vector<32xi32>
    %w32 = arith.extsi %w : vector<32xi8> to vector<32xi32>
    %products = arith.muli %x32, %w32 : vector<32xi32>
    %row_of_products = vector.shape_cast %products : vector<32xi32> to vector<1x32xi32>
    %sum = vector.multi_reduction <add>, %row_of_products, %zero [1]
        : vector<1x32xi32> to vector<1xi32>
    vector.transfer_write %sum, %dots[%row] {in_bounds = [true]} : vector<1xi32>, memref<4xi32>
  }
  return
}
