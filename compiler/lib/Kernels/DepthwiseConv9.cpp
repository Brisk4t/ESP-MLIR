//===- DepthwiseConv9.cpp - 9-tap depthwise conv over a sequence ----------===//
//
// ref_dwconv9 (benchmarker/main/kernels/ref_conv.c), a depthwise conv along
// time, built from upstream's linalg.depthwise_conv_1d_nwc_wc:
//   out[t][c] = sum_j dw[j][c] * g[t + j - 4][c],   j = 0 .. 8
// over a sequence of T frames, each `channels` floats.
//
// Layouts match the C reference, so no data is copied:
//   input   g[frame][channel]       NWC with N = 1
//   filter  dw[tap][channel]
//   output  out[frame][channel]
//
// The reference leaves out taps that fall outside the sequence rather than
// multiplying them by zero. Frames 4 .. T-5 have all 9 taps inside; each
// of the first and last four frames is missing some at one end. So the
// kernel is nine convolutions over slices of the buffers:
//   frames 0 .. 3        one each, taps 4-t .. 8 over input frames 0 .. t+4
//   frames 4 .. T-5      all 9 taps
//   frames T-4 .. T-1    one each, taps 0 .. T-t+3 over input frames t-4 .. T-1
// Each frame's sum runs over its taps in ascending order from zero, as in
// the reference. As with the 3x3 conv, padding the input with zeros would give
// the same sums but need a padded copy of the whole input.
//
//===----------------------------------------------------------------------===//

#include "EsPie/Kernels.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"

#include "llvm/Support/FormatVariadic.h"

#include <cassert>

using namespace mlir;

static constexpr int64_t taps = 9;
/// Tap j of output frame t reads input frame t + j - centreTap.
static constexpr int64_t centreTap = 4;
/// The vectorizer's tiles are 8 channels wide (Vectorize.cpp).
static constexpr int64_t channelsPerTile = 8;

namespace {
/// What every convolution in the kernel shares: the function's input and
/// filter, the zero to fill each output slice with, and the channel count.
struct FrameConvolution {
  Value input;
  Value filter;
  Value zero;
  int64_t channels;
};
} // namespace

/// `values` as the static offsets, sizes or strides of a slice.
static SmallVector<OpFoldResult> constantIndices(OpBuilder &builder, ArrayRef<int64_t> values) {
  return getAsIndexOpFoldResult(builder.getContext(), values);
}

/// Computes output frames [firstOutputFrame, firstOutputFrame +
/// numOutputFrames) with taps firstTap .. firstTap + numTaps - 1 only, and
/// returns `result` with them written.
static Value convolveFrames(
    OpBuilder &builder, Location loc, const FrameConvolution &convolution, Value result,
    int64_t firstOutputFrame, int64_t numOutputFrames, int64_t firstTap, int64_t numTaps
) {
  // The first output frame's first tap reads this input frame, and the last
  // output frame's last tap reads inputFrames - 1 past it.
  int64_t firstInputFrame = firstOutputFrame + firstTap - centreTap;
  int64_t inputFrames = numOutputFrames - 1 + numTaps;

  // Slices: views into the buffers at an offset, not copies.
  Value inputSlice = tensor::ExtractSliceOp::create(
      builder, loc, convolution.input, constantIndices(builder, {0, firstInputFrame, 0}),
      constantIndices(builder, {1, inputFrames, convolution.channels}),
      constantIndices(builder, {1, 1, 1})
  );
  Value filterSlice = tensor::ExtractSliceOp::create(
      builder, loc, convolution.filter, constantIndices(builder, {firstTap, 0}),
      constantIndices(builder, {numTaps, convolution.channels}), constantIndices(builder, {1, 1})
  );
  SmallVector<OpFoldResult> outputOffsets = constantIndices(builder, {0, firstOutputFrame, 0});
  SmallVector<OpFoldResult> outputSizes =
      constantIndices(builder, {1, numOutputFrames, convolution.channels});
  SmallVector<OpFoldResult> unitStrides = constantIndices(builder, {1, 1, 1});
  Value outputSlice =
      tensor::ExtractSliceOp::create(builder, loc, result, outputOffsets, outputSizes, unitStrides);

  // linalg convolutions accumulate into their output, so each one starts
  // from a zero-filled slice, like the reference's `s = 0.0f`.
  Value zeroed = linalg::FillOp::create(builder, loc, convolution.zero, outputSlice).getResult(0);

  // out[0][t][c] += in[0][t + j][c] * filter[j][c], over the slices.
  auto depthwiseConvolution = linalg::DepthwiseConv1DNwcWcOp::create(
      builder, loc, TypeRange{outputSlice.getType()}, ValueRange{inputSlice, filterSlice},
      ValueRange{zeroed}, /*strides=*/builder.getI64TensorAttr({1}),
      /*dilations=*/builder.getI64TensorAttr({1})
  );
  Value convolved = depthwiseConvolution.getResult(0);

  return tensor::InsertSliceOp::create(
      builder, loc, convolved, result, outputOffsets, outputSizes, unitStrides
  );
}

void esppie::kernels::buildDepthwiseConv9(
    OpBuilder &builder, Location loc, const DepthwiseConv9Shape &shape
) {
  // With fewer frames, a frame could miss taps at both ends, and there
  // would be no interior.
  assert(shape.frames >= taps && "a sequence shorter than 9 frames isn't handled");
  assert(shape.channels % channelsPerTile == 0 && "channels must be a multiple of 8");

  const int64_t frames = shape.frames;
  const int64_t channels = shape.channels;

  Type f32 = builder.getF32Type();
  auto signalType = RankedTensorType::get({1, frames, channels}, f32);
  auto filterType = RankedTensorType::get({taps, channels}, f32);

  // Destination-passing style, as for the 3x3 conv: the output buffer comes in
  // as an argument and bufferization writes into it in place.
  std::string name = llvm::formatv("ee_dwconv9_t{0}_c{1}", frames, channels);
  auto function = func::FuncOp::create(
      builder, loc, name,
      builder.getFunctionType({signalType, filterType, signalType}, {signalType})
  );
  nameArguments(function, {"input", "filter", "output"});
  Block *entry = function.addEntryBlock();

  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(entry);
  Value output = entry->getArgument(2);

  FrameConvolution convolution;
  convolution.input = entry->getArgument(0);
  convolution.filter = entry->getArgument(1);
  convolution.zero = arith::ConstantOp::create(builder, loc, builder.getF32FloatAttr(0.0f));
  convolution.channels = channels;

  Value result = output;
  // The first four frames: tap j reads before frame 0 for j < 4 - t.
  for (int64_t frame = 0; frame < centreTap; ++frame) {
    int64_t firstTap = centreTap - frame;
    result = convolveFrames(
        builder, loc, convolution, result, /*firstOutputFrame=*/frame, /*numOutputFrames=*/1,
        firstTap, /*numTaps=*/taps - firstTap
    );
  }
  // Every frame in between has all 9 taps inside the sequence.
  result = convolveFrames(
      builder, loc, convolution, result, /*firstOutputFrame=*/centreTap,
      /*numOutputFrames=*/frames - 2 * centreTap, /*firstTap=*/0, /*numTaps=*/taps
  );
  // The last four frames: tap j reads past the last frame for j > T - 1 - t + 4.
  for (int64_t frame = frames - centreTap; frame < frames; ++frame) {
    result = convolveFrames(
        builder, loc, convolution, result, /*firstOutputFrame=*/frame, /*numOutputFrames=*/1,
        /*firstTap=*/0, /*numTaps=*/frames - frame + centreTap
    );
  }
  func::ReturnOp::create(builder, loc, result);
}
