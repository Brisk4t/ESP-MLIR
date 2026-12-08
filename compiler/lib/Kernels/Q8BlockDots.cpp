//===- Q8BlockDots.cpp - int8 dots of one frame against a block of rows ---===//
//
// pie_q8_block_dots (benchmarker/main/pie/pie_q8_gemm.S), the inner loop of
// an int8 matmul (ref_q8_gemm), built from upstream's linalg.contract:
//   dots[row][group] = sum_j activation[group][j] * weights[row][group][j]
// over j = 0 .. 127, the int8 products summed exactly in 32 bits. One
// frame's activation against a block of decoded weight rows.
//
// Layouts match the hand-written kernel's caller (pie_quant.c), so no data
// is copied:
//   activation  xq[group * 128 + j]                    one frame, groups * 128 int8
//   weights     block_weights[(row * groups + group) * 128 + j]
//                                                      decoded rows, back to back
//   dots        dots[row * groups + group]             int32
//
// The sizes are fixed, as for every kernel here: the caller's full blocks.
// A block that comes up short (the last one of a call) has fewer rows and
// stays with the hand-written kernel, which takes the row count at run time.
//
// The sums are exact: a 128-term int8 dot is at most 128 * 127 * 127 in
// magnitude, under 2^31, so neither the 32-bit result nor the S3's 40-bit
// ACCX can overflow.
//
//===----------------------------------------------------------------------===//

#include "EsPie/Kernels.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/AffineMap.h"

#include "llvm/Support/FormatVariadic.h"

#include <cassert>

using namespace mlir;

/// Weights per group: one 128-wide block with its own scale (Q8_GROUP in
/// benchmarker/main/kernels/ref_quant.h).
static constexpr int64_t groupSize = 128;

void esppie::kernels::buildQ8BlockDots(
    OpBuilder &builder, Location loc, const Q8BlockDotsShape &shape
) {
  assert(shape.rows >= 1 && shape.groups >= 1 && "an empty block");

  const int64_t rows = shape.rows;
  const int64_t groups = shape.groups;

  Type i8 = builder.getI8Type();
  Type i32 = builder.getI32Type();
  auto activationType = RankedTensorType::get({groups, groupSize}, i8);
  auto weightsType = RankedTensorType::get({rows, groups, groupSize}, i8);
  auto dotsType = RankedTensorType::get({rows, groups}, i32);

  // Destination-passing style, as for the convolutions: the dots buffer
  // comes in as an argument and bufferization writes into it in place.
  std::string name = llvm::formatv("ee_q8_block_dots_r{0}_g{1}", rows, groups);
  auto function = func::FuncOp::create(
      builder, loc, name,
      builder.getFunctionType({activationType, weightsType, dotsType}, {dotsType})
  );
  nameArguments(function, {"activation", "weights", "dots"});
  Block *entry = function.addEntryBlock();

  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(entry);
  Value activation = entry->getArgument(0);
  Value weights = entry->getArgument(1);
  Value dots = entry->getArgument(2);

  // linalg.contract adds into its output, so the dots start from zero.
  Value zero = arith::ConstantOp::create(builder, loc, builder.getI32IntegerAttr(0));
  Value zeroed = linalg::FillOp::create(builder, loc, zero, dots).getResult(0);

  // The iteration space is (row, group, j). j indexes both inputs but not
  // the output, so the contraction sums over it; row and group are
  // parallel. The activation doesn't depend on the row: every row of the
  // block reads the same frame. The int8 inputs are sign-extended to the
  // output's i32 before the multiply (linalg.contract's default cast).
  MLIRContext *context = builder.getContext();
  AffineExpr row = getAffineDimExpr(0, context);
  AffineExpr group = getAffineDimExpr(1, context);
  AffineExpr j = getAffineDimExpr(2, context);
  constexpr unsigned dimensions = 3;
  ArrayAttr indexingMaps = builder.getAffineMapArrayAttr({
      AffineMap::get(dimensions, 0, {group, j}, context),      // activation[group][j]
      AffineMap::get(dimensions, 0, {row, group, j}, context), // weights[row][group][j]
      AffineMap::get(dimensions, 0, {row, group}, context),    // dots[row][group]
  });
  auto contraction = linalg::ContractOp::create(
      builder, loc, TypeRange{dotsType}, ValueRange{activation, weights}, ValueRange{zeroed},
      indexingMaps
  );

  func::ReturnOp::create(builder, loc, contraction.getResult(0));
}
