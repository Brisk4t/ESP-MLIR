//===- LowerVector.cpp - vector/scalar ops -> esppie ----------------------===//
//
// The PIE half of the lowering. Its input is what the first half of the
// pipeline leaves: scf.for loops with constant bounds, affine index
// arithmetic, and vector.transfer_read / vector.fma / vector.transfer_write
// of f32 rows on buffers. Each kernel function is rebuilt in esppie, in the
// same order, with every register left unassigned for
// esppie-assign-registers. For the 3x3 depthwise conv:
//   memref arguments                   -> pointers (!esppie.ar)
//   transfer_read  vector<3x8xf32>     -> nothing yet: each 4-float quarter
//                                         of a row is loaded (ee.ldf.128)
//                                         right before the madd.s that use
//                                         it, so only 8 floats are in
//                                         flight next to the 8 sums
//   vector.fma     vector<8xf32>       -> eight madd.s (PIE has no float
//                                         lanes; the math is scalar)
//   transfer_write vector<8xf32>       -> two ee.stf.128
//   zero vector                        -> movi 0, then wfr per lane
//   innermost scf.for                  -> loopnez
//   outer scf.for                      -> bnez_loop with a counter
//
// For the int8 block dots, each tile is one dot of two int8 rows:
//   transfer_read  vector<Nxi8>  x 2   -> ee.vld.128.ip, 16 bytes at a time
//   arith.extsi, arith.muli,           -> one ee.vmulas.s8.accx per 16 lanes,
//   vector.multi_reduction <add>          summed in ACCX from ee.zero.accx;
//                                         each one but the last also loads
//                                         the next 16 bytes of its second
//                                         operand (.ld.ip), as in the
//                                         hand-written pie_q8_block_dots
//   transfer_write vector<1xi32>       -> rur.accx_0, then s32i
//
// The int8 vectors never sit in registers whole: the dot is software
// pipelined 16 bytes at a time, each chunk loaded at least one instruction
// before the multiply-add that uses it.
//
// Addresses are never computed from indices. Every index is an affine
// function of the loop counters, so the accesses fall into streams: one per
// buffer and pattern of coefficients (the input rows of a tap, say). Each
// stream has one pointer, carried through every loop it is used in as an
// iter_arg, and moved by the post-increment of its loads and stores. The
// post-increment of the last access in a loop body also steps the pointer
// on to the next iteration; when it doesn't fit the immediate, the
// ee.ldf.128.xp / ee.stf.128.xp form takes the step in a register. After a
// loop, the pointer is wherever the loop left it, and the next access or
// iteration moves it from there. So each stream costs one address register,
// and no counter is ever multiplied by a stride.
//
// The buffers must be 16-byte aligned: ee.ldf.128, ee.stf.128 and
// ee.vld.128 ignore the low 4 bits of the address.
//
//===----------------------------------------------------------------------===//

#include "EsPie/EsPiePasses.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/Matchers.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/bit.h"

#include <optional>

// Generates impl::EsPieLowerVectorBase and createEsPieLowerVector() from
// the declaration in EsPiePasses.td.
namespace mlir::esppie {
#define GEN_PASS_DEF_ESPIELOWERVECTOR
#include "EsPie/EsPiePasses.h.inc"
} // namespace mlir::esppie

using namespace mlir;
using namespace mlir::esppie;

/// One ee.ldf.128 / ee.stf.128 moves four floats, 16 bytes.
static constexpr int64_t floatsPerAccess = 4;
/// One ee.vld.128 or ee.vmulas.s8.accx.ld.ip moves 16 bytes too, and one
/// ee.vmulas.s8.accx multiplies that many int8 lanes.
static constexpr int64_t bytesPerAccess = 16;
/// One s32i stores one 32-bit word.
static constexpr int64_t bytesPerWord = 4;

/// The immediate ranges, from EsPieOps.td.
static constexpr int64_t minimumFloatPostIncrement = -128;
static constexpr int64_t maximumFloatPostIncrement = 112;
static constexpr int64_t minimumVectorPostIncrement = -2048;
static constexpr int64_t maximumVectorPostIncrement = 2032;
static constexpr int64_t minimumMacLoadPostIncrement = -512;
static constexpr int64_t maximumMacLoadPostIncrement = 496;
static constexpr int64_t minimumAddImmediate = -128;
static constexpr int64_t maximumAddImmediate = 127;
static constexpr int64_t minimumMoveImmediate = -2048;
static constexpr int64_t maximumMoveImmediate = 2047;
static constexpr unsigned maximumShift = 31;

/// Whether `increment` fits the post-increment immediate of `access`, one
/// of the .ip loads or stores the lowering emits. Every form steps in
/// 16-byte units, over its own range.
static bool fitsPostIncrement(Operation *access, int64_t increment) {
  int64_t minimum = minimumFloatPostIncrement;
  int64_t maximum = maximumFloatPostIncrement;
  if (isa<EeVld128IpOp>(access)) {
    minimum = minimumVectorPostIncrement;
    maximum = maximumVectorPostIncrement;
  }
  else if (isa<EeVmulasS8AccxLdIpOp>(access)) {
    minimum = minimumMacLoadPostIncrement;
    maximum = maximumMacLoadPostIncrement;
  }
  return increment >= minimum && increment <= maximum && increment % bytesPerAccess == 0;
}

static bool fitsAddImmediate(int64_t value) {
  return value >= minimumAddImmediate && value <= maximumAddImmediate;
}

static bool fitsMoveImmediate(int64_t value) {
  return value >= minimumMoveImmediate && value <= maximumMoveImmediate;
}

//===----------------------------------------------------------------------===//
// Indices as affine functions of the loop counters
//===----------------------------------------------------------------------===//

namespace {
/// An index as `constant + sum of coefficient * counter`, one term per loop
/// (keyed by the scf.for whose induction variable is the counter).
struct LinearIndex {
  int64_t constant = 0;
  llvm::SmallMapVector<Operation *, int64_t, 4> coefficients;
};
} // namespace

static LinearIndex constantIndex(int64_t value) {
  LinearIndex index;
  index.constant = value;
  return index;
}

static bool isConstant(const LinearIndex &index) {
  for (auto [loop, coefficient] : index.coefficients) {
    if (coefficient != 0) {
      return false;
    }
  }
  return true;
}

static LinearIndex addIndices(const LinearIndex &lhs, const LinearIndex &rhs) {
  LinearIndex sum = lhs;
  sum.constant += rhs.constant;
  for (auto [loop, coefficient] : rhs.coefficients) {
    sum.coefficients[loop] += coefficient;
  }
  return sum;
}

static LinearIndex scaleIndex(const LinearIndex &index, int64_t factor) {
  LinearIndex scaled;
  scaled.constant = index.constant * factor;
  for (auto [loop, coefficient] : index.coefficients) {
    scaled.coefficients[loop] = coefficient * factor;
  }
  return scaled;
}

/// `expression` with its dimensions and symbols replaced, if it is affine in
/// the counters (sums and products by constants; no division or modulo).
static std::optional<LinearIndex> evaluateAffine(
    AffineExpr expression, ArrayRef<LinearIndex> dimensions, ArrayRef<LinearIndex> symbols
) {
  if (auto constant = dyn_cast<AffineConstantExpr>(expression)) {
    return constantIndex(constant.getValue());
  }
  if (auto dimension = dyn_cast<AffineDimExpr>(expression)) {
    return dimensions[dimension.getPosition()];
  }
  if (auto symbol = dyn_cast<AffineSymbolExpr>(expression)) {
    return symbols[symbol.getPosition()];
  }
  auto binary = dyn_cast<AffineBinaryOpExpr>(expression);
  if (!binary) {
    return std::nullopt;
  }
  std::optional<LinearIndex> lhs = evaluateAffine(binary.getLHS(), dimensions, symbols);
  std::optional<LinearIndex> rhs = evaluateAffine(binary.getRHS(), dimensions, symbols);
  if (!lhs || !rhs) {
    return std::nullopt;
  }
  if (binary.getKind() == AffineExprKind::Add) {
    return addIndices(*lhs, *rhs);
  }
  if (binary.getKind() == AffineExprKind::Mul && isConstant(*rhs)) {
    return scaleIndex(*lhs, rhs->constant);
  }
  if (binary.getKind() == AffineExprKind::Mul && isConstant(*lhs)) {
    return scaleIndex(*rhs, lhs->constant);
  }
  return std::nullopt;
}

/// `index` as an affine function of the loop counters, if it is one: a
/// constant, a loop's induction variable, or affine.apply / arith.addi /
/// arith.muli of those.
static std::optional<LinearIndex> linearIndex(Value index) {
  if (auto argument = dyn_cast<BlockArgument>(index)) {
    auto loop = dyn_cast<scf::ForOp>(argument.getOwner()->getParentOp());
    if (!loop || argument != loop.getInductionVar()) {
      return std::nullopt;
    }
    LinearIndex counter;
    counter.coefficients[loop] = 1;
    return counter;
  }
  if (std::optional<int64_t> constant = getConstantIntValue(index)) {
    return constantIndex(*constant);
  }
  if (auto apply = index.getDefiningOp<affine::AffineApplyOp>()) {
    SmallVector<LinearIndex> operands;
    for (Value operand : apply.getMapOperands()) {
      std::optional<LinearIndex> operandIndex = linearIndex(operand);
      if (!operandIndex) {
        return std::nullopt;
      }
      operands.push_back(*operandIndex);
    }
    AffineMap map = apply.getAffineMap();
    ArrayRef<LinearIndex> allOperands(operands);
    return evaluateAffine(
        map.getResult(0), allOperands.take_front(map.getNumDims()),
        allOperands.drop_front(map.getNumDims())
    );
  }
  if (auto add = index.getDefiningOp<arith::AddIOp>()) {
    std::optional<LinearIndex> lhs = linearIndex(add.getLhs());
    std::optional<LinearIndex> rhs = linearIndex(add.getRhs());
    if (!lhs || !rhs) {
      return std::nullopt;
    }
    return addIndices(*lhs, *rhs);
  }
  if (auto multiply = index.getDefiningOp<arith::MulIOp>()) {
    std::optional<LinearIndex> lhs = linearIndex(multiply.getLhs());
    std::optional<LinearIndex> rhs = linearIndex(multiply.getRhs());
    if (!lhs || !rhs) {
      return std::nullopt;
    }
    if (isConstant(*rhs)) {
      return scaleIndex(*lhs, rhs->constant);
    }
    if (isConstant(*lhs)) {
      return scaleIndex(*rhs, lhs->constant);
    }
  }
  return std::nullopt;
}

/// Whether `block`, or a block nested in it, contains a loop.
static bool containsLoop(Block &block) {
  for (Operation &op : block) {
    if (isa<scf::ForOp>(op)) {
      return true;
    }
    for (Region &region : op.getRegions()) {
      for (Block &nested : region) {
        if (containsLoop(nested)) {
          return true;
        }
      }
    }
  }
  return false;
}

//===----------------------------------------------------------------------===//
// Streams and their pointers
//===----------------------------------------------------------------------===//

namespace {
/// Accesses whose addresses differ only by a constant: the same buffer
/// (function argument) and the same bytes per unit of each loop counter.
/// They share one pointer.
struct StreamKey {
  unsigned argumentNumber = 0;
  /// The nonzero coefficients, sorted by loop so keys compare equal.
  SmallVector<std::pair<Operation *, int64_t>> coefficients;

  bool operator==(const StreamKey &other) const {
    return argumentNumber == other.argumentNumber && coefficients == other.coefficients;
  }
};

/// One row of a transfer: consecutive elements (f32, i8 or i32) starting
/// `offset` bytes past the stream's address with every counter at 0.
struct RowAccess {
  unsigned stream = 0;
  int64_t offset = 0;
  int64_t elements = 0;
};

/// Where a stream's pointer is, as the code is emitted.
struct StreamCursor {
  /// The value holding the address.
  Value pointer;
  /// Its offset in bytes past the stream's address with the counters of
  /// the loops being emitted at their current values (and every other
  /// counter at 0).
  int64_t displacement = 0;
  /// The last load or store through the pointer, if its post-increment is
  /// still open. It is emitted with increment 0 and set once the next
  /// position is known (setPendingIncrement); `displacement` is the
  /// address it accessed.
  Operation *pendingAccess = nullptr;
};
} // namespace

static bool
loopOrder(const std::pair<Operation *, int64_t> &lhs, const std::pair<Operation *, int64_t> &rhs) {
  return std::less<Operation *>()(lhs.first, rhs.first);
}

/// The memref an access is rooted in: the function argument under any
/// subviews.
static Value rootMemref(Value memref) {
  while (auto subview = memref.getDefiningOp<memref::SubViewOp>()) {
    memref = subview.getSource();
  }
  return memref;
}

/// If `value` is a zero float vector constant.
static bool isZeroVector(Value value) {
  return matchPattern(value, m_AnyZeroFloat());
}

/// If `value` is a zero integer vector constant.
static bool isZeroIntegerVector(Value value) {
  return matchPattern(value, m_Zero());
}

/// `value` with any vector.shape_cast around it looked through: a reshape
/// moves no data, so a value and its reshapes live in the same registers.
static Value lookThroughShapeCasts(Value value) {
  while (auto shapeCast = value.getDefiningOp<vector::ShapeCastOp>()) {
    value = shapeCast.getSource();
  }
  return value;
}

/// The bytes a transfer moves per element, for the element types the
/// lowering handles: f32 rows, int8 rows (dot operands) and i32 words (dot
/// results). Zero for any other type.
static int64_t bytesPerElement(Type elementType) {
  if (elementType.isF32() || elementType.isInteger(32)) {
    return 4;
  }
  if (elementType.isInteger(8)) {
    return 1;
  }
  return 0;
}

namespace {
/// The int8 dot one vector.multi_reduction computes:
///   sum over i of sext(lhs[i]) * sext(rhs[i])
/// with both rows read from memory.
struct Int8Dot {
  RowAccess lhs;
  RowAccess rhs;
};
} // namespace

//===----------------------------------------------------------------------===//
// Lowering one kernel function
//===----------------------------------------------------------------------===//

namespace {
/// Rebuilds one kernel function in esppie.
class KernelLowering {
public:
  explicit KernelLowering(func::FuncOp function)
      : function(function), builder(function.getContext()), location(function.getLoc()) {
  }

  LogicalResult run() {
    if (function.isExternal()) {
      return success();
    }
    if (function.getNumResults() != 0) {
      return function.emitError(
          "esppie-lower-vector: a kernel returns nothing (it writes its output buffer)"
      );
    }
    for (Type argumentType : function.getArgumentTypes()) {
      if (!isa<MemRefType>(argumentType)) {
        return function.emitError("esppie-lower-vector: every argument must be a buffer, not ")
               << argumentType;
      }
    }

    // The new body goes in a second block, with one pointer per buffer
    // argument, and replaces the old one at the end.
    Block &oldBody = function.getBody().front();
    Block *newBody = new Block();
    function.getBody().push_back(newBody);
    for (BlockArgument argument : oldBody.getArguments()) {
      pointerArguments.push_back(newBody->addArgument(addressType(), argument.getLoc()));
    }
    builder.setInsertionPointToEnd(newBody);
    if (failed(emitBlock(oldBody))) {
      return failure();
    }
    func::ReturnOp::create(builder, location);

    oldBody.dropAllReferences();
    oldBody.erase();
    function.setFunctionType(
        FunctionType::get(function.getContext(), newBody->getArgumentTypes(), /*results=*/{})
    );
    return success();
  }

private:
  Type addressType() {
    return AddressRegisterType::getUnassigned(function.getContext());
  }

  Type floatType() {
    return FloatRegisterType::getUnassigned(function.getContext());
  }

  Type vectorType() {
    return VectorRegisterType::getUnassigned(function.getContext());
  }

  Type accumulatorType() {
    return AccumulatorRegisterType::get(function.getContext());
  }

  //===--------------------------------------------------------------------===//
  // Ops
  //===--------------------------------------------------------------------===//

  /// Emits the esppie code for every op of `block`, in order.
  LogicalResult emitBlock(Block &block) {
    for (Operation &op : block) {
      if (failed(emitOp(&op))) {
        return failure();
      }
    }
    return success();
  }

  LogicalResult emitOp(Operation *op) {
    // Folded into the ops that use them: indices into the pointers'
    // movements, views into the addresses, reads into the loads right
    // before their uses.
    if (isa<arith::ConstantOp, affine::AffineApplyOp, memref::SubViewOp, vector::TransferReadOp,
            vector::ExtractOp>(op)) {
      return success();
    }
    if (isa<arith::AddIOp, arith::MulIOp>(op) && op->getResult(0).getType().isIndex()) {
      return success();
    }
    // The padding of the reads, which are all in bounds, so it is never
    // read.
    if (isa<ub::PoisonOp>(op)) {
      return success();
    }
    // Folded into the dot that reduces them (emitInt8Dot): the extensions
    // and the lane products become ee.vmulas.s8.accx, and reshapes move no
    // data. A use of one anywhere else has no lowering and fails there.
    if (isa<arith::ExtSIOp, vector::ShapeCastOp>(op) ||
        (isa<arith::MulIOp>(op) && isa<VectorType>(op->getResult(0).getType()))) {
      return success();
    }
    if (auto fma = dyn_cast<vector::FMAOp>(op)) {
      return emitFma(fma);
    }
    if (auto reduction = dyn_cast<vector::MultiDimReductionOp>(op)) {
      return emitInt8Dot(reduction);
    }
    if (auto write = dyn_cast<vector::TransferWriteOp>(op)) {
      return emitTransferWrite(write);
    }
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      return emitLoop(loop);
    }
    // Emitted by emitLoop() and run().
    if (isa<scf::YieldOp, func::ReturnOp>(op)) {
      return success();
    }
    return op->emitError("esppie-lower-vector doesn't handle this op");
  }

  /// `result = lhs * rhs + acc`, lane by lane: one quarter at a time, so the
  /// inputs from memory are loaded right before their madd.s.
  LogicalResult emitFma(vector::FMAOp fma) {
    FailureOr<SmallVector<Value>> accumulator = vectorRegisters(fma.getAcc(), fma);
    if (failed(accumulator)) {
      return failure();
    }
    SmallVector<Value> sums;
    for (unsigned quarter = 0; quarter < accumulator->size() / floatsPerAccess; ++quarter) {
      FailureOr<SmallVector<Value>> lhs = quarterRegisters(fma.getLhs(), quarter, fma);
      if (failed(lhs)) {
        return failure();
      }
      FailureOr<SmallVector<Value>> rhs = quarterRegisters(fma.getRhs(), quarter, fma);
      if (failed(rhs)) {
        return failure();
      }
      for (unsigned lane = 0; lane < floatsPerAccess; ++lane) {
        Value laneAccumulator = (*accumulator)[quarter * floatsPerAccess + lane];
        auto multiplyAdd = MaddSOp::create(
            builder, fma.getLoc(), TypeRange{floatType()},
            ValueRange{laneAccumulator, (*lhs)[lane], (*rhs)[lane]}
        );
        sums.push_back(multiplyAdd.getResult());
      }
    }
    vectorValues[fma.getResult()] = sums;
    return success();
  }

  //===--------------------------------------------------------------------===//
  // Int8 dots
  //===--------------------------------------------------------------------===//

  /// The dot `reduction` computes, if it is one: an add-reduction to a
  /// single i32, starting from zero, of the lane products of two
  /// sign-extended int8 rows read from memory. Fails, with an error, if it
  /// isn't.
  FailureOr<Int8Dot> matchInt8Dot(vector::MultiDimReductionOp reduction) {
    if (reduction.getKind() != vector::CombiningKind::ADD) {
      return reduction.emitError("esppie-lower-vector only lowers add-reductions");
    }
    auto resultType = dyn_cast<VectorType>(reduction.getDestType());
    if (!resultType || resultType.getNumElements() != 1 ||
        !resultType.getElementType().isInteger(32)) {
      return reduction.emitError("esppie-lower-vector only reduces to a single i32");
    }
    if (!isZeroIntegerVector(reduction.getAcc())) {
      return reduction.emitError(
          "esppie-lower-vector only lowers a dot that starts from zero (ee.zero.accx)"
      );
    }
    auto multiply = lookThroughShapeCasts(reduction.getSource()).getDefiningOp<arith::MulIOp>();
    if (!multiply) {
      return reduction.emitError("esppie-lower-vector only reduces lane products (arith.muli)");
    }
    FailureOr<RowAccess> lhs = int8Row(multiply.getLhs(), reduction);
    if (failed(lhs)) {
      return failure();
    }
    FailureOr<RowAccess> rhs = int8Row(multiply.getRhs(), reduction);
    if (failed(rhs)) {
      return failure();
    }
    if (lhs->elements != rhs->elements) {
      return reduction.emitError("the dot's operands have different lengths");
    }
    return Int8Dot{*lhs, *rhs};
  }

  /// The row `operand` of a dot's multiply comes from: a sign-extended
  /// int8 row read from memory. Fails, with an error on `reduction`, if it
  /// isn't one.
  FailureOr<RowAccess> int8Row(Value operand, vector::MultiDimReductionOp reduction) {
    auto extension = operand.getDefiningOp<arith::ExtSIOp>();
    auto sourceType = extension ? dyn_cast<VectorType>(extension.getIn().getType()) : VectorType();
    if (!sourceType || !sourceType.getElementType().isInteger(8)) {
      return reduction.emitError(
          "esppie-lower-vector only multiplies sign-extended int8 rows (ee.vmulas.s8)"
      );
    }
    FailureOr<std::optional<RowAccess>> row = memoryRowOf(extension.getIn());
    if (failed(row)) {
      return failure();
    }
    if (!*row) {
      return reduction.emitError("esppie-lower-vector only multiplies int8 rows read from memory");
    }
    return **row;
  }

  /// One int8 dot, 16 lanes per ee.vmulas.s8.accx, summed in ACCX and read
  /// out into an a register. Software pipelined like pie_q8_block_dots: the
  /// first chunks of both rows are loaded up front, and every multiply-add
  /// but the last also loads the rhs row's next chunk (.ld.ip), with the
  /// lhs row's next chunk loaded right after it. So each chunk arrives at
  /// least one instruction before the multiply-add that uses it:
  ///   ee.zero.accx
  ///   ee.vld.128.ip lhs0;  ee.vld.128.ip rhs0;  ee.vld.128.ip lhs1
  ///   ee.vmulas.s8.accx.ld.ip rhs1, lhs0 * rhs0;  ee.vld.128.ip lhs2
  ///   ee.vmulas.s8.accx.ld.ip rhs2, lhs1 * rhs1;  ee.vld.128.ip lhs3
  ///   ...
  ///   ee.vmulas.s8.accx lhs7 * rhs7
  ///   rur.accx_0
  LogicalResult emitInt8Dot(vector::MultiDimReductionOp reduction) {
    FailureOr<Int8Dot> dot = matchInt8Dot(reduction);
    if (failed(dot)) {
      return failure();
    }
    if (dot->lhs.elements % bytesPerAccess != 0) {
      return reduction.emitError("esppie-lower-vector only lowers dots of a multiple of ")
             << bytesPerAccess << " int8 lanes, not " << dot->lhs.elements;
    }
    int64_t chunks = dot->lhs.elements / bytesPerAccess;
    Location loc = reduction.getLoc();

    Value accumulator = EeZeroAccxOp::create(builder, loc, accumulatorType()).getAccx();
    SmallVector<Value> lhsChunks(chunks);
    SmallVector<Value> rhsChunks(chunks);
    if (failed(loadInt8Chunk(dot->lhs, 0, reduction, lhsChunks[0])) ||
        failed(loadInt8Chunk(dot->rhs, 0, reduction, rhsChunks[0]))) {
      return failure();
    }
    if (chunks > 1 && failed(loadInt8Chunk(dot->lhs, 1, reduction, lhsChunks[1]))) {
      return failure();
    }
    for (int64_t chunk = 0; chunk + 1 < chunks; ++chunk) {
      if (failed(multiplyAccumulateLoading(
              accumulator, lhsChunks[chunk], rhsChunks[chunk], dot->rhs, chunk + 1, reduction,
              rhsChunks[chunk + 1]
          ))) {
        return failure();
      }
      if (chunk + 2 < chunks &&
          failed(loadInt8Chunk(dot->lhs, chunk + 2, reduction, lhsChunks[chunk + 2]))) {
        return failure();
      }
    }
    accumulator = EeVmulasS8AccxOp::create(
                      builder, loc, accumulatorType(), accumulator, lhsChunks[chunks - 1],
                      rhsChunks[chunks - 1]
    )
                      .getAccxOut();

    // ACCX holds the exact sum in 40 bits, and its low 32 are the i32 the
    // vector code defines (arith wraps). ACCX would only saturate past 2^39,
    // over 2^25 int8 products, far more than a loop body holds. The int8
    // block dots' 128-term sums fit i32 anyway.
    Value sum = RurAccx0Op::create(builder, loc, addressType(), accumulator).getAu();
    wordValues[reduction.getResult()] = sum;
    return success();
  }

  /// Loads chunk `chunk` (16 bytes) of the int8 row `row` into `chunkValue`.
  LogicalResult loadInt8Chunk(RowAccess row, int64_t chunk, Operation *user, Value &chunkValue) {
    int64_t offset = row.offset + chunk * bytesPerAccess;
    if (failed(moveStreamTo(row.stream, offset, user))) {
      return failure();
    }
    StreamCursor &cursor = cursors[row.stream];
    auto load = EeVld128IpOp::create(
        builder, user->getLoc(), vectorType(), addressType(), cursor.pointer,
        builder.getI32IntegerAttr(0)
    );
    cursor.pointer = load.getAsOut();
    cursor.displacement = offset;
    cursor.pendingAccess = load;
    chunkValue = load.getQu();
    return success();
  }

  /// `accumulator += lhs . rhs` over 16 int8 lanes, loading chunk `chunk`
  /// of `row` into `loadedChunk` in the same instruction
  /// (ee.vmulas.s8.accx.ld.ip).
  LogicalResult multiplyAccumulateLoading(
      Value &accumulator, Value lhs, Value rhs, RowAccess row, int64_t chunk, Operation *user,
      Value &loadedChunk
  ) {
    int64_t offset = row.offset + chunk * bytesPerAccess;
    if (failed(moveStreamTo(row.stream, offset, user))) {
      return failure();
    }
    StreamCursor &cursor = cursors[row.stream];
    auto multiplyAdd = EeVmulasS8AccxLdIpOp::create(
        builder, user->getLoc(), vectorType(), addressType(), accumulatorType(), accumulator,
        cursor.pointer, builder.getI32IntegerAttr(0), lhs, rhs
    );
    cursor.pointer = multiplyAdd.getAsOut();
    cursor.displacement = offset;
    cursor.pendingAccess = multiplyAdd;
    accumulator = multiplyAdd.getAccxOut();
    loadedChunk = multiplyAdd.getQu();
    return success();
  }

  /// Stores a dot's i32 result (in an a register, from emitInt8Dot) with
  /// s32i. s32i has no post-increment, so the next access moves the
  /// pointer with addi.
  LogicalResult emitWordStore(vector::TransferWriteOp write) {
    auto known = wordValues.find(lookThroughShapeCasts(write.getVector()));
    if (known == wordValues.end()) {
      return write.emitError("esppie-lower-vector only stores an i32 that a lowered dot computed");
    }
    FailureOr<RowAccess> row = accessRow(write, /*row=*/0);
    if (failed(row)) {
      return failure();
    }
    if (failed(moveStreamTo(row->stream, row->offset, write))) {
      return failure();
    }
    StreamCursor &cursor = cursors[row->stream];
    S32iOp::create(
        builder, write.getLoc(), known->second, cursor.pointer, builder.getI32IntegerAttr(0)
    );
    cursor.displacement = row->offset;
    return success();
  }

  //===--------------------------------------------------------------------===//
  // Float rows
  //===--------------------------------------------------------------------===//

  /// Stores a row of floats, one quarter at a time, or a dot's i32 result.
  LogicalResult emitTransferWrite(vector::TransferWriteOp write) {
    if (write.getVectorType().getRank() != 1) {
      return write.emitError("esppie-lower-vector only writes 1-D vectors");
    }
    if (write.getVectorType().getElementType().isInteger(32)) {
      return emitWordStore(write);
    }
    FailureOr<SmallVector<Value>> values = vectorRegisters(write.getVector(), write);
    if (failed(values)) {
      return failure();
    }
    FailureOr<RowAccess> row = accessRow(write, /*row=*/0);
    if (failed(row)) {
      return failure();
    }
    for (unsigned quarter = 0; quarter < values->size() / floatsPerAccess; ++quarter) {
      ArrayRef<Value> lanes =
          ArrayRef<Value>(*values).slice(quarter * floatsPerAccess, floatsPerAccess);
      if (failed(storeQuarter(*row, quarter, lanes, write))) {
        return failure();
      }
    }
    return success();
  }

  /// An scf.for from 0 to a constant: loopnez if it contains no loop,
  /// bnez_loop otherwise. Its iter_args are, in order: bnez_loop's counter,
  /// the pointer of every stream used inside, then the lanes of every
  /// vector the scf.for carries.
  LogicalResult emitLoop(scf::ForOp loop) {
    std::optional<int64_t> lowerBound = getConstantIntValue(loop.getLowerBound());
    std::optional<int64_t> upperBound = getConstantIntValue(loop.getUpperBound());
    std::optional<int64_t> step = getConstantIntValue(loop.getStep());
    if (!lowerBound || !upperBound || !step || *lowerBound != 0 || *step <= 0) {
      return loop.emitError(
          "esppie-lower-vector needs loops from 0 to a constant bound with a constant step"
      );
    }
    int64_t tripCount = (*upperBound + *step - 1) / *step;
    if (tripCount <= 0) {
      return loop.emitError("loop runs no iterations");
    }
    bool innermost = !containsLoop(*loop.getBody());

    // The streams used inside, each with its first access: the pointer
    // enters the loop there, so the first iteration needs no adjustment.
    SmallVector<RowAccess> accesses;
    if (failed(collectAccessesInOrder(*loop.getBody(), accesses))) {
      return failure();
    }
    SmallVector<unsigned> carriedStreams;
    DenseMap<unsigned, int64_t> entryOffsets;
    for (RowAccess access : accesses) {
      if (entryOffsets.try_emplace(access.stream, access.offset).second) {
        carriedStreams.push_back(access.stream);
      }
    }
    DenseMap<unsigned, int64_t> advances;
    for (unsigned stream : carriedStreams) {
      int64_t advance = coefficientOf(stream, loop) * *step;
      if (advance % streamAlignments[stream] != 0) {
        return loop.emitError("each iteration moves a buffer address by ")
               << advance << " bytes, which isn't a multiple of " << streamAlignments[stream]
               << " (the alignment its accesses need)";
      }
      advances[stream] = advance;
    }
    for (unsigned stream : carriedStreams) {
      if (failed(moveStreamTo(stream, entryOffsets[stream], loop))) {
        return failure();
      }
    }

    SmallVector<SmallVector<Value>> initialVectors;
    for (Value initialValue : loop.getInitArgs()) {
      FailureOr<SmallVector<Value>> lanes = vectorRegisters(initialValue, loop);
      if (failed(lanes)) {
        return failure();
      }
      initialVectors.push_back(*lanes);
    }

    FailureOr<Value> count = materializeConstant(tripCount, builder, loop);
    if (failed(count)) {
      return failure();
    }
    SmallVector<Value> initialValues;
    if (!innermost) {
      initialValues.push_back(*count);
    }
    for (unsigned stream : carriedStreams) {
      initialValues.push_back(cursors[stream].pointer);
    }
    for (ArrayRef<Value> lanes : initialVectors) {
      llvm::append_range(initialValues, lanes);
    }
    SmallVector<Type> types = llvm::to_vector(ValueRange(initialValues).getTypes());

    Operation *newLoop = nullptr;
    if (innermost) {
      newLoop = LoopnezOp::create(builder, loop.getLoc(), types, *count, initialValues);
    }
    else {
      newLoop = BnezLoopOp::create(builder, loop.getLoc(), types, initialValues);
    }
    Block *body = new Block();
    newLoop->getRegion(0).push_back(body);
    for (Value initialValue : initialValues) {
      body->addArgument(initialValue.getType(), loop.getLoc());
    }

    // Inside the body: each carried stream's pointer is its body argument,
    // at its entry offset, and each carried vector is its lanes' arguments.
    DenseMap<unsigned, StreamCursor> outerCursors = cursors;
    unsigned argumentIndex = 0;
    Value counter;
    if (!innermost) {
      counter = body->getArgument(argumentIndex++);
    }
    for (unsigned stream : carriedStreams) {
      StreamCursor cursor;
      cursor.pointer = body->getArgument(argumentIndex++);
      cursor.displacement = entryOffsets[stream];
      cursors[stream] = cursor;
    }
    for (auto [iterArg, lanes] : llvm::zip_equal(loop.getRegionIterArgs(), initialVectors)) {
      SmallVector<Value> laneArguments;
      for (unsigned lane = 0; lane < lanes.size(); ++lane) {
        laneArguments.push_back(body->getArgument(argumentIndex++));
      }
      vectorValues[iterArg] = laneArguments;
    }

    {
      OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPointToEnd(body);
      if (failed(emitBlock(*loop.getBody()))) {
        return failure();
      }
      if (failed(emitLoopYield(loop, counter, carriedStreams, entryOffsets, advances))) {
        return failure();
      }
    }

    // After the loop: each pointer is its result, as far along as the
    // iterations moved it.
    cursors = outerCursors;
    unsigned resultIndex = innermost ? 0 : 1;
    for (unsigned stream : carriedStreams) {
      StreamCursor cursor;
      cursor.pointer = newLoop->getResult(resultIndex++);
      cursor.displacement = entryOffsets[stream] + advances[stream] * tripCount;
      cursors[stream] = cursor;
    }
    for (auto [result, lanes] : llvm::zip_equal(loop.getResults(), initialVectors)) {
      SmallVector<Value> laneResults;
      for (unsigned lane = 0; lane < lanes.size(); ++lane) {
        laneResults.push_back(newLoop->getResult(resultIndex++));
      }
      vectorValues[result] = laneResults;
    }
    return success();
  }

  /// The end of a loop body: every pointer moves to where the next
  /// iteration starts, bnez_loop's counter counts down, and the yield
  /// passes on the counter, the pointers and the carried vectors' lanes.
  LogicalResult emitLoopYield(
      scf::ForOp loop, Value counter, ArrayRef<unsigned> carriedStreams,
      DenseMap<unsigned, int64_t> &entryOffsets, DenseMap<unsigned, int64_t> &advances
  ) {
    for (unsigned stream : carriedStreams) {
      if (failed(moveStreamTo(stream, entryOffsets[stream] + advances[stream], loop))) {
        return failure();
      }
    }
    SmallVector<Value> yielded;
    if (counter) {
      auto decremented = AddiOp::create(
          builder, loop.getLoc(), addressType(), counter, builder.getI32IntegerAttr(-1)
      );
      yielded.push_back(decremented.getResult());
    }
    for (unsigned stream : carriedStreams) {
      yielded.push_back(cursors[stream].pointer);
    }
    auto scfYield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
    for (Value value : scfYield.getOperands()) {
      FailureOr<SmallVector<Value>> lanes = vectorRegisters(value, scfYield);
      if (failed(lanes)) {
        return failure();
      }
      llvm::append_range(yielded, *lanes);
    }
    YieldOp::create(builder, loop.getLoc(), yielded);
    return success();
  }

  //===--------------------------------------------------------------------===//
  // Vectors in registers
  //===--------------------------------------------------------------------===//

  /// The lanes of `vector` in f registers: emitted earlier, a zero
  /// constant (materialized here, at each use), or a row from memory
  /// (loaded here).
  FailureOr<SmallVector<Value>> vectorRegisters(Value vector, Operation *user) {
    auto known = vectorValues.find(vector);
    if (known != vectorValues.end()) {
      return known->second;
    }
    auto vectorType = dyn_cast<VectorType>(vector.getType());
    if (!vectorType || vectorType.getRank() != 1 || !vectorType.getElementType().isF32() ||
        vectorType.getNumElements() % floatsPerAccess != 0) {
      return user->emitError("esppie-lower-vector only handles vectors of f32 with a multiple of ")
             << floatsPerAccess << " lanes, not " << vector.getType();
    }
    if (isZeroVector(vector)) {
      return materializeZeros(vectorType.getNumElements(), user);
    }
    FailureOr<std::optional<RowAccess>> row = memoryRowOf(vector);
    if (failed(row)) {
      return failure();
    }
    if (*row) {
      SmallVector<Value> lanes;
      for (unsigned quarter = 0; quarter < (*row)->elements / floatsPerAccess; ++quarter) {
        FailureOr<SmallVector<Value>> quarterLanes = loadQuarter(**row, quarter, user);
        if (failed(quarterLanes)) {
          return failure();
        }
        llvm::append_range(lanes, *quarterLanes);
      }
      return lanes;
    }
    return user->emitError(
        "esppie-lower-vector can't put this operand in registers: it isn't a "
        "zero constant, a row read from memory, or computed by a lowered op"
    );
  }

  /// Four lanes of `vector`, starting at lane 4 * `quarter`. A row from
  /// memory loads just those.
  FailureOr<SmallVector<Value>> quarterRegisters(Value vector, unsigned quarter, Operation *user) {
    FailureOr<std::optional<RowAccess>> row = memoryRowOf(vector);
    if (failed(row)) {
      return failure();
    }
    if (*row) {
      return loadQuarter(**row, quarter, user);
    }
    FailureOr<SmallVector<Value>> lanes = vectorRegisters(vector, user);
    if (failed(lanes)) {
      return failure();
    }
    return llvm::to_vector(
        ArrayRef<Value>(*lanes).slice(quarter * floatsPerAccess, floatsPerAccess)
    );
  }

  /// `lanes` zeros: integer 0 and float 0.0 have the same bits, so one
  /// `movi 0` copied into each f register with wfr.
  SmallVector<Value> materializeZeros(int64_t lanes, Operation *user) {
    auto zero =
        MoviOp::create(builder, user->getLoc(), addressType(), builder.getI32IntegerAttr(0));
    SmallVector<Value> zeros;
    for (int64_t lane = 0; lane < lanes; ++lane) {
      zeros.push_back(WfrOp::create(builder, user->getLoc(), floatType(), zero).getResult());
    }
    return zeros;
  }

  //===--------------------------------------------------------------------===//
  // Memory accesses
  //===--------------------------------------------------------------------===//

  /// Row `row` of a transfer_read or transfer_write: which stream, at what
  /// offset. The transfer has to read or write whole rows along the
  /// buffer's last dimensions, in bounds and unmasked, at an affine index.
  /// A row is f32 or int8 in 16-byte accesses (a multiple of 4 or 16
  /// lanes), or a single i32 word.
  FailureOr<RowAccess> accessRow(Operation *transferOp, int64_t row) {
    auto transfer = cast<VectorTransferOpInterface>(transferOp);
    VectorType transferType = transfer.getVectorType();
    int64_t vectorRank = transferType.getRank();
    int64_t elements = transferType.getShape().back();
    Type elementType = transferType.getElementType();
    int64_t elementBytes = bytesPerElement(elementType);
    bool isWord = elementType.isInteger(32) && elements == 1;
    bool isWholeAccesses = (elementType.isF32() || elementType.isInteger(8)) &&
                           (elements * elementBytes) % bytesPerAccess == 0;
    if (vectorRank > 2 || (!isWord && !isWholeAccesses)) {
      return transferOp->emitError(
                 "esppie-lower-vector only moves rows of f32 or i8 in whole 16-byte accesses, "
                 "or a single i32, not "
             )
             << transferType;
    }
    if (transfer.getMask() || !transfer.getPermutationMap().isMinorIdentity()) {
      return transferOp->emitError(
          "esppie-lower-vector only moves unmasked rows along the buffer's last dimensions"
      );
    }
    for (int64_t dimension = 0; dimension < vectorRank; ++dimension) {
      if (!transfer.isDimInBounds(dimension)) {
        return transferOp->emitError("esppie-lower-vector only moves rows that are in bounds");
      }
    }

    Value memref = transfer.getBase();
    auto argument = dyn_cast<BlockArgument>(rootMemref(memref));
    if (!argument || argument.getOwner() != &function.getBody().front()) {
      return transferOp->emitError("esppie-lower-vector needs every buffer to be an argument");
    }
    auto memrefType = cast<MemRefType>(memref.getType());
    SmallVector<int64_t> strides;
    int64_t offset = 0;
    if (failed(memrefType.getStridesAndOffset(strides, offset)) || ShapedType::isDynamic(offset) ||
        llvm::any_of(strides, ShapedType::isDynamic) || strides.back() != 1) {
      return transferOp->emitError(
          "esppie-lower-vector needs static strides, with the last dimension contiguous"
      );
    }

    // The address in elements, then bytes.
    LinearIndex address = constantIndex(offset);
    for (auto [index, stride] : llvm::zip_equal(transfer.getIndices(), strides)) {
      std::optional<LinearIndex> indexValue = linearIndex(index);
      if (!indexValue) {
        return transferOp->emitError(
            "esppie-lower-vector needs indices that are affine in the loop counters"
        );
      }
      address = addIndices(address, scaleIndex(*indexValue, stride));
    }
    if (vectorRank == 2) {
      address.constant += row * strides[strides.size() - 2];
    }
    address = scaleIndex(address, elementBytes);

    StreamKey key;
    key.argumentNumber = argument.getArgNumber();
    for (auto [loop, coefficient] : address.coefficients) {
      if (coefficient != 0) {
        key.coefficients.push_back({loop, coefficient});
      }
    }
    llvm::sort(key.coefficients, loopOrder);

    RowAccess access;
    access.stream = streamId(key);
    access.offset = address.constant;
    access.elements = elements;
    // Every address the stream's pointer is moved to has to keep each of
    // its accesses aligned: 16 bytes for the PIE loads and stores, 4 for
    // s32i.
    int64_t &alignment = streamAlignments[access.stream];
    alignment = std::max(alignment, isWord ? bytesPerWord : bytesPerAccess);
    return access;
  }

  /// If `vector` is a row of memory that hasn't been loaded (a 1-D
  /// transfer_read, or one row of a 2-D one taken with vector.extract),
  /// which. Fails, with an error, if it is one but can't be lowered.
  FailureOr<std::optional<RowAccess>> memoryRowOf(Value vector) {
    if (auto extract = vector.getDefiningOp<vector::ExtractOp>()) {
      auto read = extract.getSource().getDefiningOp<vector::TransferReadOp>();
      if (!read || extract.hasDynamicPosition() || extract.getStaticPosition().size() != 1) {
        return std::optional<RowAccess>();
      }
      FailureOr<RowAccess> row = accessRow(read, extract.getStaticPosition().front());
      if (failed(row)) {
        return failure();
      }
      return std::optional<RowAccess>(*row);
    }
    auto read = vector.getDefiningOp<vector::TransferReadOp>();
    if (read && read.getVectorType().getRank() == 1) {
      FailureOr<RowAccess> row = accessRow(read, /*row=*/0);
      if (failed(row)) {
        return failure();
      }
      return std::optional<RowAccess>(*row);
    }
    return std::optional<RowAccess>();
  }

  /// Appends `vector`'s row to `accesses` if it is one from memory.
  LogicalResult appendMemoryRow(Value vector, SmallVectorImpl<RowAccess> &accesses) {
    FailureOr<std::optional<RowAccess>> row = memoryRowOf(vector);
    if (failed(row)) {
      return failure();
    }
    if (*row) {
      accesses.push_back(**row);
    }
    return success();
  }

  /// The rows `block` accesses, in the order their first loads and stores
  /// will be emitted (emitFma: the accumulator, then lhs and rhs;
  /// emitInt8Dot: lhs, then rhs).
  LogicalResult collectAccessesInOrder(Block &block, SmallVectorImpl<RowAccess> &accesses) {
    for (Operation &op : block) {
      if (auto fma = dyn_cast<vector::FMAOp>(&op)) {
        for (Value operand : {fma.getAcc(), fma.getLhs(), fma.getRhs()}) {
          if (failed(appendMemoryRow(operand, accesses))) {
            return failure();
          }
        }
      }
      else if (auto reduction = dyn_cast<vector::MultiDimReductionOp>(&op)) {
        FailureOr<Int8Dot> dot = matchInt8Dot(reduction);
        if (failed(dot)) {
          return failure();
        }
        accesses.push_back(dot->lhs);
        accesses.push_back(dot->rhs);
      }
      else if (auto write = dyn_cast<vector::TransferWriteOp>(&op)) {
        if (failed(appendMemoryRow(write.getVector(), accesses))) {
          return failure();
        }
        FailureOr<RowAccess> row = accessRow(write, /*row=*/0);
        if (failed(row)) {
          return failure();
        }
        accesses.push_back(*row);
      }
      else if (auto loop = dyn_cast<scf::ForOp>(&op)) {
        if (failed(collectAccessesInOrder(*loop.getBody(), accesses))) {
          return failure();
        }
      }
    }
    return success();
  }

  /// Loads quarter `quarter` of `row` into four f registers.
  FailureOr<SmallVector<Value>> loadQuarter(RowAccess row, unsigned quarter, Operation *user) {
    int64_t offset = row.offset + quarter * bytesPerAccess;
    if (failed(moveStreamTo(row.stream, offset, user))) {
      return failure();
    }
    StreamCursor &cursor = cursors[row.stream];
    SmallVector<Type> resultTypes = {
        addressType(), floatType(), floatType(), floatType(), floatType()
    };
    auto load = EeLdf128IpOp::create(
        builder, user->getLoc(), resultTypes, cursor.pointer, builder.getI32IntegerAttr(0)
    );
    cursor.pointer = load.getUpdatedAddress();
    cursor.displacement = offset;
    cursor.pendingAccess = load;
    return SmallVector<Value>{load.getLane0(), load.getLane1(), load.getLane2(), load.getLane3()};
  }

  /// Stores four lanes as quarter `quarter` of `row`.
  LogicalResult
  storeQuarter(RowAccess row, unsigned quarter, ArrayRef<Value> lanes, Operation *user) {
    int64_t offset = row.offset + quarter * bytesPerAccess;
    if (failed(moveStreamTo(row.stream, offset, user))) {
      return failure();
    }
    StreamCursor &cursor = cursors[row.stream];
    auto store = EeStf128IpOp::create(
        builder, user->getLoc(), addressType(), lanes[0], lanes[1], lanes[2], lanes[3],
        cursor.pointer, builder.getI32IntegerAttr(0)
    );
    cursor.pointer = store.getUpdatedAddress();
    cursor.displacement = offset;
    cursor.pendingAccess = store;
    return success();
  }

  //===--------------------------------------------------------------------===//
  // Moving pointers
  //===--------------------------------------------------------------------===//

  /// The id of the stream with `key`, adding it if it's new.
  unsigned streamId(const StreamKey &key) {
    for (auto [id, existing] : llvm::enumerate(streams)) {
      if (existing == key) {
        return id;
      }
    }
    streams.push_back(key);
    streamAlignments.push_back(0);
    return streams.size() - 1;
  }

  /// Bytes the stream's addresses move per unit of `loop`'s counter.
  int64_t coefficientOf(unsigned stream, Operation *loop) {
    for (auto [coefficientLoop, coefficient] : streams[stream].coefficients) {
      if (coefficientLoop == loop) {
        return coefficient;
      }
    }
    return 0;
  }

  /// Points `stream`'s pointer at `target` bytes (see StreamCursor). The
  /// first use starts it at its buffer argument. If the last access through
  /// it is still open, its post-increment does the move; otherwise an add.
  LogicalResult moveStreamTo(unsigned stream, int64_t target, Operation *user) {
    if (target % streamAlignments[stream] != 0) {
      return user->emitError("a buffer access at byte offset ")
             << target << " isn't " << streamAlignments[stream]
             << "-byte aligned (the PIE loads and stores ignore the low 4 bits of an address; "
                "s32i needs 4-byte alignment)";
    }
    if (!cursors.count(stream)) {
      StreamCursor start;
      start.pointer = pointerArguments[streams[stream].argumentNumber];
      cursors[stream] = start;
    }
    StreamCursor &cursor = cursors[stream];
    int64_t distance = target - cursor.displacement;
    cursor.displacement = target;
    if (cursor.pendingAccess) {
      return setPendingIncrement(cursor, distance, user);
    }
    if (distance == 0) {
      return success();
    }
    if (fitsAddImmediate(distance)) {
      cursor.pointer = AddiOp::create(
                           builder, user->getLoc(), addressType(), cursor.pointer,
                           builder.getI32IntegerAttr(distance)
      )
                           .getResult();
      return success();
    }
    FailureOr<Value> amount = constantFor(distance, builder.getInsertionBlock(), builder, user);
    if (failed(amount)) {
      return failure();
    }
    cursor.pointer =
        AddOp::create(builder, user->getLoc(), addressType(), cursor.pointer, *amount).getResult();
    return success();
  }

  /// Closes `cursor`'s open access with post-increment `increment`: in the
  /// immediate if it fits, else by rebuilding it as the .xp form with the
  /// increment in a register.
  LogicalResult setPendingIncrement(StreamCursor &cursor, int64_t increment, Operation *user) {
    Operation *access = cursor.pendingAccess;
    cursor.pendingAccess = nullptr;
    if (fitsPostIncrement(access, increment)) {
      setImmediateIncrement(access, builder.getI32IntegerAttr(increment));
      return success();
    }

    OpBuilder accessBuilder(access);
    FailureOr<Value> step = constantFor(increment, access->getBlock(), accessBuilder, user);
    if (failed(step)) {
      return failure();
    }
    Value updatedAddress = replaceWithRegisterIncrement(access, *step, accessBuilder);
    access->erase();
    cursor.pointer = updatedAddress;
    return success();
  }

  /// Sets the post-increment immediate of `access`, an .ip load or store.
  static void setImmediateIncrement(Operation *access, IntegerAttr increment) {
    if (auto load = dyn_cast<EeLdf128IpOp>(access)) {
      load.setIncrementAttr(increment);
    }
    else if (auto store = dyn_cast<EeStf128IpOp>(access)) {
      store.setIncrementAttr(increment);
    }
    else if (auto load = dyn_cast<EeVld128IpOp>(access)) {
      load.setImmAttr(increment);
    }
    else {
      cast<EeVmulasS8AccxLdIpOp>(access).setImmAttr(increment);
    }
  }

  /// Builds the .xp form of `access`, an .ip load or store, with its
  /// post-increment in the register `step`, and points `access`'s uses at
  /// it. Returns the new form's updated address.
  static Value replaceWithRegisterIncrement(Operation *access, Value step, OpBuilder &atAccess) {
    Location loc = access->getLoc();
    if (auto load = dyn_cast<EeLdf128IpOp>(access)) {
      auto replacement = EeLdf128XpOp::create(
          atAccess, loc, access->getResultTypes(), ValueRange{load.getAddress(), step}
      );
      access->replaceAllUsesWith(replacement);
      return replacement.getUpdatedAddress();
    }
    if (isa<EeStf128IpOp>(access)) {
      SmallVector<Value> operands = llvm::to_vector(access->getOperands());
      operands.push_back(step);
      auto replacement = EeStf128XpOp::create(atAccess, loc, access->getResultTypes(), operands);
      access->replaceAllUsesWith(replacement);
      return replacement.getUpdatedAddress();
    }
    if (auto load = dyn_cast<EeVld128IpOp>(access)) {
      auto replacement =
          EeVld128XpOp::create(atAccess, loc, access->getResultTypes(), load.getAs(), step);
      access->replaceAllUsesWith(replacement);
      return replacement.getAsOut();
    }
    auto multiplyAdd = cast<EeVmulasS8AccxLdIpOp>(access);
    auto replacement = EeVmulasS8AccxLdXpOp::create(
        atAccess, loc, access->getResultTypes(), multiplyAdd.getAccx(), multiplyAdd.getAs(), step,
        multiplyAdd.getQx(), multiplyAdd.getQy()
    );
    access->replaceAllUsesWith(replacement);
    return replacement.getAsOut();
  }

  /// `value` in an address register, for use in `useBlock` at `atUse`'s
  /// insertion point. Inside a loopnez it is materialized once, before the
  /// loop, instead of on every iteration.
  FailureOr<Value> constantFor(int64_t value, Block *useBlock, OpBuilder &atUse, Operation *user) {
    auto loop = dyn_cast<LoopnezOp>(useBlock->getParentOp());
    if (!loop) {
      return materializeConstant(value, atUse, user);
    }
    auto cached = hoistedConstants.find({loop, value});
    if (cached != hoistedConstants.end()) {
      return cached->second;
    }
    OpBuilder beforeLoop(loop);
    FailureOr<Value> constant = materializeConstant(value, beforeLoop, user);
    if (succeeded(constant)) {
      hoistedConstants[{loop, value}] = *constant;
    }
    return constant;
  }

  /// `value` in a new address register: `movi`, or `movi` and `slli` when it
  /// is a small number times a power of two.
  FailureOr<Value> materializeConstant(int64_t value, OpBuilder &atPoint, Operation *user) {
    if (fitsMoveImmediate(value)) {
      return MoviOp::create(
                 atPoint, user->getLoc(), addressType(), atPoint.getI32IntegerAttr(value)
      )
          .getResult();
    }
    unsigned shift = llvm::countr_zero(static_cast<uint64_t>(value));
    int64_t base = value / (int64_t(1) << shift);
    if (shift > maximumShift || !fitsMoveImmediate(base)) {
      return user->emitError("the constant ")
             << value << " doesn't fit movi or movi + slli (esppie has no l32r yet)";
    }
    auto baseValue =
        MoviOp::create(atPoint, user->getLoc(), addressType(), atPoint.getI32IntegerAttr(base));
    return SlliOp::create(
               atPoint, user->getLoc(), addressType(), baseValue, atPoint.getI32IntegerAttr(shift)
    )
        .getResult();
  }

  func::FuncOp function;
  OpBuilder builder;
  Location location;

  /// The new body's arguments, one pointer per buffer argument.
  SmallVector<Value> pointerArguments;
  /// Every stream seen so far, by id.
  SmallVector<StreamKey> streams;
  /// The alignment in bytes each stream's accesses need, by id: 16 for the
  /// PIE loads and stores, 4 for s32i (the largest, if a stream has both).
  SmallVector<int64_t> streamAlignments;
  /// The a register holding each i32 a dot computed (a vector.multi_reduction
  /// result), for the store that writes it.
  DenseMap<Value, Value> wordValues;
  /// Where each stream's pointer is at the current insertion point.
  DenseMap<unsigned, StreamCursor> cursors;
  /// The f registers holding each vector value lowered so far.
  DenseMap<Value, SmallVector<Value>> vectorValues;
  /// Constants materialized before a loopnez, by loop and value.
  DenseMap<std::pair<Operation *, int64_t>, Value> hoistedConstants;
};

struct EsPieLowerVector : esppie::impl::EsPieLowerVectorBase<EsPieLowerVector> {
  /// Runs once per module (the anchor set in the .td file).
  void runOnOperation() override {
    for (auto function : getOperation().getOps<func::FuncOp>()) {
      KernelLowering lowering(function);
      if (failed(lowering.run())) {
        signalPassFailure();
        return;
      }
    }
  }
};
} // namespace
