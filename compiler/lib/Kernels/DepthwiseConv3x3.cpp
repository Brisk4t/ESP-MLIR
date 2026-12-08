//===- DepthwiseConv3x3.cpp - depthwise 3x3 stride-2 conv -----------------===//
//
// A depthwise 3x3 convolution with stride 2 on both axes (ref_conv3x3_s2
// with in_c == C, see benchmarker/main/kernels/ref_conv.h), built from
// upstream's linalg.depthwise_conv_2d_nhwc_hwc.
//
// Layouts match the C reference, so no data is copied:
//   input   x[row][column][channel]   NHWC with N = 1
//   filter  k[tap row][tap column][channel], the reference's k[9][C]
//   output  out[row][column][channel]
//
// The reference uses 'same' padding but never multiplies by the padding: it
// leaves out taps that fall outside the input. With stride 2 and an even
// input width, only output column 0 has such a tap (its left one), so the
// kernel is two convolutions over slices of the buffers:
//   column 0       filter columns 1..2 over input columns 0..1
//   columns 1..    the full 3x3 filter over input columns 1..
// Zero-padding the input instead would give the same sums, but needs a
// padded copy of the whole input, which doesn't fit the S3's memory.
//
// The kernel is built on tensors, not buffers: the upstream passes that
// tile and vectorize it work on tensors, and bufferization turns the
// result into in-place buffer code at the end of the pipeline.
//
//===----------------------------------------------------------------------===//

#include "EsPie/Kernels.h"

#include "EsPie/EsPieHeaderEmitter.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"

#include "llvm/Support/FormatVariadic.h"

#include <cassert>

using namespace mlir;

/// The filter is taps x taps.
static constexpr int64_t taps = 3;
static constexpr int64_t stride = 2;

namespace {
/// What every convolution in the kernel shares: the function's input and
/// filter, the zero to fill each output slice with, and the chunk's shape.
struct ColumnConvolution {
  Value input;
  Value filter;
  Value zero;
  int64_t inputRows;
  int64_t outputRows;
  int64_t channels;
};
} // namespace

/// `values` as the static offsets, sizes or strides of a slice.
static SmallVector<OpFoldResult> constantIndices(OpBuilder &builder, ArrayRef<int64_t> values) {
  return getAsIndexOpFoldResult(builder.getContext(), values);
}

/// Computes output columns [firstOutputColumn, firstOutputColumn +
/// numOutputColumns) with filter columns firstFilterColumn..2 only, reading
/// input from firstInputColumn, and returns `result` with them written.
static Value convolveColumns(
    OpBuilder &builder, Location loc, const ColumnConvolution &convolution, Value result,
    int64_t firstOutputColumn, int64_t numOutputColumns, int64_t firstInputColumn,
    int64_t firstFilterColumn
) {
  int64_t filterColumns = taps - firstFilterColumn;
  int64_t inputColumns = stride * (numOutputColumns - 1) + filterColumns;

  // Slices: views into the buffers at an offset, not copies.
  Value inputSlice = tensor::ExtractSliceOp::create(
      builder, loc, convolution.input, constantIndices(builder, {0, 0, firstInputColumn, 0}),
      constantIndices(builder, {1, convolution.inputRows, inputColumns, convolution.channels}),
      constantIndices(builder, {1, 1, 1, 1})
  );

  Value filterSlice = tensor::ExtractSliceOp::create(
      builder, loc, convolution.filter, constantIndices(builder, {0, firstFilterColumn, 0}),
      constantIndices(builder, {taps, filterColumns, convolution.channels}),
      constantIndices(builder, {1, 1, 1})
  );

  SmallVector<OpFoldResult> outputOffsets = constantIndices(builder, {0, 0, firstOutputColumn, 0});
  SmallVector<OpFoldResult> outputSizes =
      constantIndices(builder, {1, convolution.outputRows, numOutputColumns, convolution.channels});
  SmallVector<OpFoldResult> unitStrides = constantIndices(builder, {1, 1, 1, 1});
  Value outputSlice =
      tensor::ExtractSliceOp::create(builder, loc, result, outputOffsets, outputSizes, unitStrides);

  // linalg convolutions accumulate into their output, so each one starts
  // from a zero-filled slice, like the reference's memset of acc.
  Value zeroed = linalg::FillOp::create(builder, loc, convolution.zero, outputSlice).getResult(0);

  // out[0][r][c][ch] += in[0][2r + i][2c + j][ch] * filter[i][j][ch]
  auto depthwiseConvolution = linalg::DepthwiseConv2DNhwcHwcOp::create(
      builder, loc, TypeRange{outputSlice.getType()}, ValueRange{inputSlice, filterSlice},
      ValueRange{zeroed}, /*strides=*/builder.getI64TensorAttr({stride, stride}),
      /*dilations=*/builder.getI64TensorAttr({1, 1})
  );
  Value convolved = depthwiseConvolution.getResult(0);

  return tensor::InsertSliceOp::create(
      builder, loc, convolved, result, outputOffsets, outputSizes, unitStrides
  );
}

void esppie::kernels::registerKernelDialects(DialectRegistry &registry) {
  // Every dialect whose ops or types the builders create:
  //   func   - the function wrapping each kernel
  //   tensor - the slices of the inputs and output
  //   linalg - the convolutions and the zero fill
  //   arith  - the zero constant
  registry.insert<
      arith::ArithDialect, func::FuncDialect, linalg::LinalgDialect, tensor::TensorDialect>();
}

void esppie::kernels::nameArguments(func::FuncOp function, ArrayRef<StringRef> names) {
  assert(names.size() == function.getNumArguments() && "one name per argument");
  Builder builder(function.getContext());
  for (auto [index, name] : llvm::enumerate(names)) {
    function.setArgAttr(index, argumentNameAttribute, builder.getStringAttr(name));
  }
}

void esppie::kernels::buildDepthwiseConv3x3(
    OpBuilder &builder, Location loc, const DepthwiseConv3x3Shape &shape
) {
  // An odd width would put the last output column's right tap outside the
  // input too, which needs a third convolution for that column.
  assert(shape.inputWidth % 2 == 0 && "right-edge taps not handled");

  const int64_t channels = shape.channels;
  const int64_t outputRows = shape.outputRows;
  const int64_t outputWidth = shape.inputWidth / stride;
  // Output row r's taps read input rows 2r .. 2r+2 of the chunk.
  const int64_t inputRows = stride * (outputRows - 1) + taps;

  Type f32 = builder.getF32Type();
  auto inputType = RankedTensorType::get({1, inputRows, shape.inputWidth, channels}, f32);
  auto filterType = RankedTensorType::get({taps, taps, channels}, f32);
  auto outputType = RankedTensorType::get({1, outputRows, outputWidth, channels}, f32);

  // Destination-passing style: the output buffer comes in as an argument,
  // and the function returns the updated tensor. Bufferization turns that
  // into writes into the argument's buffer, and the return value is then
  // dropped.
  std::string name =
      llvm::formatv("ee_dwconv3x3_s2_o{0}_w{1}_c{2}", outputRows, shape.inputWidth, channels);
  auto function = func::FuncOp::create(
      builder, loc, name, builder.getFunctionType({inputType, filterType, outputType}, {outputType})
  );
  nameArguments(function, {"input", "filter", "output"});
  Block *entry = function.addEntryBlock();

  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(entry);
  Value output = entry->getArgument(2);

  ColumnConvolution convolution;
  convolution.input = entry->getArgument(0);
  convolution.filter = entry->getArgument(1);
  convolution.zero = arith::ConstantOp::create(builder, loc, builder.getF32FloatAttr(0.0f));
  convolution.inputRows = inputRows;
  convolution.outputRows = outputRows;
  convolution.channels = channels;

  // Column 0: its left tap column falls outside the input.
  Value result = convolveColumns(
      builder, loc, convolution, output, /*firstOutputColumn=*/0,
      /*numOutputColumns=*/1, /*firstInputColumn=*/0,
      /*firstFilterColumn=*/1
  );
  // Every other column has all its taps inside the input.
  result = convolveColumns(
      builder, loc, convolution, result, /*firstOutputColumn=*/1,
      /*numOutputColumns=*/outputWidth - 1,
      /*firstInputColumn=*/1, /*firstFilterColumn=*/0
  );
  func::ReturnOp::create(builder, loc, result);
}
