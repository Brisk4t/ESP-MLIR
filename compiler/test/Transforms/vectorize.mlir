// esppie-vectorize on its own: a small depthwise conv becomes loops over
// one-pixel, 8-channel tiles with a tap-row loop inside, the zero fill
// pulled into each tile, and vector.fma for the arithmetic.
// RUN: ee-opt %s -esppie-vectorize | FileCheck %s

// CHECK-LABEL: func.func @depthwise_3x3_s2(
// CHECK-NOT:     linalg.depthwise_conv_2d_nhwc_hwc
// CHECK:         scf.for {{.*}} -> (tensor<1x2x3x16xf32>)
// CHECK:           scf.for {{.*}} -> (tensor<1x2x3x16xf32>)
// CHECK:             scf.for {{.*}} step %c8 {{.*}} -> (tensor<1x2x3x16xf32>)
// CHECK:               vector.transfer_write {{.*}} : vector<8xf32>
// CHECK:               scf.for {{.*}} to %c3 step %c1
// CHECK-COUNT-3:         vector.fma {{.*}} : vector<8xf32>
// CHECK-NOT:     linalg.
func.func @depthwise_3x3_s2(%input: tensor<1x5x7x16xf32>, %filter: tensor<3x3x16xf32>,
                            %output: tensor<1x2x3x16xf32>) -> tensor<1x2x3x16xf32> {
  %zero = arith.constant 0.0 : f32
  %zeroed = linalg.fill ins(%zero : f32) outs(%output : tensor<1x2x3x16xf32>) -> tensor<1x2x3x16xf32>
  %result = linalg.depthwise_conv_2d_nhwc_hwc
      {dilations = dense<1> : tensor<2xi64>, strides = dense<2> : tensor<2xi64>}
      ins(%input, %filter : tensor<1x5x7x16xf32>, tensor<3x3x16xf32>)
      outs(%zeroed : tensor<1x2x3x16xf32>) -> tensor<1x2x3x16xf32>
  return %result : tensor<1x2x3x16xf32>
}
