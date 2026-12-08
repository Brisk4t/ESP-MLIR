//===- Kernels.h - kernel builders ------------------------------*- C++ -*-===//
//
// Builders that create each kernel as linalg IR, the first stage of the
// pipeline. Each one adds one func.func at the builder's insertion point.
//
// Kernels are written with upstream linalg's named ops (convolutions,
// matmuls, ...) at fixed sizes; the builder's job is only to pick the sizes
// and data layout and to wire up the ops.
//
// The exceptions are buildSilu and buildSigmoidGate, which write esppie
// instructions in a schedule of their own and skip the pipeline up to
// register assignment.
//
//===----------------------------------------------------------------------===//

#ifndef ESPPIE_KERNELS_H
#define ESPPIE_KERNELS_H

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectRegistry.h"

namespace mlir::esppie::kernels {

/// Registers the dialects the kernel builders create ops from.
void registerKernelDialects(DialectRegistry &registry);

/// Names `function`'s arguments, in order, for their declaration in the C
/// header (ee-kernelgen --emit=header).
void nameArguments(func::FuncOp function, ArrayRef<StringRef> names);

/// Sizes of a depthwise 3x3 stride-2 conv over one chunk of output rows.
struct DepthwiseConv3x3Shape {
  int64_t outputRows; // output rows in the chunk
  int64_t inputWidth; // input columns; even
  int64_t channels;   // a multiple of 8
};

/// A depthwise 3x3 stride-2 conv, the same computation as
///   ref_conv3x3_s2(k, x, i0, T, inputWidth, channels, channels, o0,
///                  outputRows, out, /*act=*/0)
/// for a chunk whose tap rows are all inside the image (i0 == 2 * o0 - 1, and
/// every tap row exists). The first and last chunks of an image can have taps
/// above or below it and stay in C.
///
/// Signature, all buffers dense and row-major as in the C reference:
///   void ee_dwconv3x3_s2_o<rows>_w<width>_c<channels>(
///       const float input[1][2*rows+1][width][channels],
///       const float filter[3][3][channels],
///       float output[1][rows][width/2][channels]);
void buildDepthwiseConv3x3(OpBuilder &builder, Location loc, const DepthwiseConv3x3Shape &shape);

/// Sizes of a 9-tap depthwise conv (ref_dwconv9) over a sequence.
struct DepthwiseConv9Shape {
  int64_t frames;   // at least 9
  int64_t channels; // a multiple of 8
};

/// A 9-tap depthwise conv along time, the same computation as
///   ref_dwconv9(g, dw, frames, channels, out)
/// over the whole sequence, leaving out taps that fall outside it.
///
/// Signature, all buffers dense and row-major as in the C reference:
///   void ee_dwconv9_t<frames>_c<channels>(
///       const float input[1][frames][channels],
///       const float filter[9][channels],
///       float output[1][frames][channels]);
void buildDepthwiseConv9(OpBuilder &builder, Location loc, const DepthwiseConv9Shape &shape);

/// Sizes of one call of the int8 matmul's inner loop (pie_q8_block_dots):
/// one frame against a block of decoded weight rows.
struct Q8BlockDotsShape {
  int64_t rows;   // weight rows in the block (pie_quant.c's block_rows)
  int64_t groups; // 128-wide groups per row
};

/// The int8 dots of one frame against a block of rows, the same
/// computation as
///   pie_q8_block_dots(activation, weights, rows, groups, dots)
/// for a full block:
///   dots[row][group] = sum over j < 128 of
///       activation[group][j] * weights[row][group][j]
///
/// Signature, all buffers dense and row-major as in the C reference:
///   void ee_q8_block_dots_r<rows>_g<groups>(
///       const int8_t activation[groups][128],
///       const int8_t weights[rows][groups][128],
///       int32_t dots[rows][groups]);
void buildQ8BlockDots(OpBuilder &builder, Location loc, const Q8BlockDotsShape &shape);

/// SiLU in place, bit-identical to the C reference (ref_siluf):
///   data[i] = data[i] * sigmoid(data[i])   for i < count
/// Built directly in esppie, not linalg: the FPU's exp and divide steps,
/// with one element's divide interleaved with the next one's exp (see
/// Silu.cpp). Its IR goes straight to esppie-assign-registers.
///
/// Signature (count at least 1; any alignment):
///   void ee_silu(float *data, uint32_t count);
void buildSilu(OpBuilder &builder, Location loc);

/// Sigmoid gate, bit-identical to
///   output[i] = output[i] * ref_sigmoidf(gate[i])   for i < count
/// (ref_gate_sigmoid). A GLU is this on each row's first half. Built like buildSilu, with two pointers.
///
/// Signature (count at least 1; any alignment; gate may be output):
///   void ee_sigmoid_gate(float *output, const float *gate, uint32_t count);
void buildSigmoidGate(OpBuilder &builder, Location loc);

} // namespace mlir::esppie::kernels

#endif // ESPPIE_KERNELS_H
