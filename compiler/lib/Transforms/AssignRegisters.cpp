//===- AssignRegisters.cpp - physical register assignment -----------------===//
//
// Gives every esppie value a physical register, so the assembly printer can
// name it. The register is part of the value's type, so assigning one means
// rewriting `!esppie.fr` to `!esppie.fr<f3>`; no ops move.
//
// Each function is walked once, in order (the IR is straight-line code and
// structured loops, so order is enough):
//   - Every register file (a, f, q) keeps track of which registers are
//     busy. a0 (return address) and a1 (stack pointer) always are, and the
//     arguments arrive in a2..a7.
//   - The special registers the PIE instructions read and write implicitly
//     (SAR, SAR_BYTE, ACCX, QACC_L, QACC_H) are files of one register each.
//     Their types carry no number, so "assigning" one only checks that no
//     other value of it is live: two ACCX accumulations can't overlap.
//   - A value's register is freed after its last use. A use inside a loop
//     keeps a value defined outside the loop alive to the end of the loop,
//     since the next iteration uses it again.
//   - An op's results take free registers, the lowest first. Registers its
//     operands free at that op can be reused, since an instruction reads its
//     operands before writing its results (`add a5, a5, a6`).
//
// Some values must share a register:
//   - Tied operands: madd.s writes its accumulator, and the post-increment
//     loads and stores write their address, in place (the PIE instructions
//     name theirs through InstructionOpInterface::getTiedOperand). The
//     result takes the operand's register.
//   - Loops: each iter_arg's initial value, body argument, yielded value and
//     result. The iter_arg keeps its initial value's register for the whole
//     loop, and the value the body yields is given that register when it is
//     defined, if it is free by then. A yielded value written in place
//     (movgez.s into a value computed earlier in the body) gets its register
//     from the op that started the chain, so that op is the one offered it.
// Both only work if the old value has no later uses, since its register is
// overwritten. A first pass inserts a copy where it does
// (breakSharedRegisters): esppie.mov for an a register, esppie.mv.qr for a
// q register, esppie.mov.s for an f register. A special register has
// nowhere to copy to, so for one it is an error.
//
// There is no spilling: running out of registers in a file is an error on
// the op. The lowering is expected to produce code that fits.
//
//===----------------------------------------------------------------------===//

#include "EsPie/EsPiePasses.h"

#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"

#include <optional>

// Generates impl::EsPieAssignRegistersBase and the
// createEsPieAssignRegisters() factory from the declaration in
// EsPiePasses.td (see Vectorize.cpp for how this works).
namespace mlir::esppie {
#define GEN_PASS_DEF_ESPIEASSIGNREGISTERS
#include "EsPie/EsPiePasses.h.inc"
} // namespace mlir::esppie

using namespace mlir;
using namespace mlir::esppie;

/// Windowed ABI: a0 holds the return address, a1 the stack pointer, and the
/// arguments arrive in a2..a7.
static constexpr unsigned returnAddressRegister = 0;
static constexpr unsigned stackPointerRegister = 1;
static constexpr unsigned firstArgumentRegister = 2;
static constexpr unsigned lastArgumentRegister = 7;

//===----------------------------------------------------------------------===//
// Register types
//===----------------------------------------------------------------------===//

namespace {
/// The register files values can be assigned in.
enum class RegisterFileKind {
  Address,
  Float,
  Vector,
  // The special registers, one register each.
  ShiftAmount,
  ShiftAmountByte,
  Accumulator,
  QuadAccumulatorLow,
  QuadAccumulatorHigh,
};
} // namespace

/// Whether `type` is one of the special registers, whose type names the
/// register itself rather than a number in a file.
static bool isSpecialRegister(Type type) {
  return isa<
      ShiftAmountRegisterType, ShiftAmountByteRegisterType, AccumulatorRegisterType,
      QuadAccumulatorLowRegisterType, QuadAccumulatorHighRegisterType>(type);
}

/// The register file a value of `type` lives in, or nothing if `type` isn't
/// an assignable register type.
static std::optional<RegisterFileKind> registerFileKind(Type type) {
  if (isa<AddressRegisterType>(type)) {
    return RegisterFileKind::Address;
  }
  if (isa<FloatRegisterType>(type)) {
    return RegisterFileKind::Float;
  }
  if (isa<VectorRegisterType>(type)) {
    return RegisterFileKind::Vector;
  }
  if (isa<ShiftAmountRegisterType>(type)) {
    return RegisterFileKind::ShiftAmount;
  }
  if (isa<ShiftAmountByteRegisterType>(type)) {
    return RegisterFileKind::ShiftAmountByte;
  }
  if (isa<AccumulatorRegisterType>(type)) {
    return RegisterFileKind::Accumulator;
  }
  if (isa<QuadAccumulatorLowRegisterType>(type)) {
    return RegisterFileKind::QuadAccumulatorLow;
  }
  if (isa<QuadAccumulatorHighRegisterType>(type)) {
    return RegisterFileKind::QuadAccumulatorHigh;
  }
  return std::nullopt;
}

/// The register number in `type`, or nothing if it is unassigned (or not a
/// register type). A special register is always register 0 of its file.
static std::optional<unsigned> assignedNumber(Type type) {
  if (isSpecialRegister(type)) {
    return 0;
  }
  if (auto addressRegister = dyn_cast<AddressRegisterType>(type)) {
    return addressRegister.getNumber();
  }
  if (auto floatRegister = dyn_cast<FloatRegisterType>(type)) {
    return floatRegister.getNumber();
  }
  if (auto vectorRegister = dyn_cast<VectorRegisterType>(type)) {
    return vectorRegister.getNumber();
  }
  return std::nullopt;
}

/// `type`'s register file, with register `number` assigned. A special
/// register's type is already as assigned as it gets.
static Type withRegister(Type type, unsigned number) {
  MLIRContext *context = type.getContext();
  if (isSpecialRegister(type)) {
    return type;
  }
  if (isa<AddressRegisterType>(type)) {
    return AddressRegisterType::get(context, number);
  }
  if (isa<FloatRegisterType>(type)) {
    return FloatRegisterType::get(context, number);
  }
  assert(isa<VectorRegisterType>(type) && "not a register type");
  return VectorRegisterType::get(context, number);
}

//===----------------------------------------------------------------------===//
// Values that must share a register
//===----------------------------------------------------------------------===//

/// The operand `result` must share a register with, because the
/// instruction writes the result in place of it, or null.
static OpOperand *tiedOperand(OpResult result) {
  Operation *op = result.getOwner();
  if (auto load = dyn_cast<EeLdf128IpOp>(op)) {
    return result == load.getUpdatedAddress() ? &load.getAddressMutable() : nullptr;
  }
  if (auto load = dyn_cast<EeLdf128XpOp>(op)) {
    return result == load.getUpdatedAddress() ? &load.getAddressMutable() : nullptr;
  }
  if (auto store = dyn_cast<EeStf128IpOp>(op)) {
    return &store.getAddressMutable();
  }
  if (auto store = dyn_cast<EeStf128XpOp>(op)) {
    return &store.getAddressMutable();
  }
  if (auto multiplyAdd = dyn_cast<MaddSOp>(op)) {
    return &multiplyAdd.getAccumulatorMutable();
  }
  if (auto instruction = dyn_cast<InstructionOpInterface>(op)) {
    return instruction.getTiedOperand(result);
  }
  return nullptr;
}

/// Whether `op` is one of the loops.
static bool isLoop(Operation *op) {
  return isa<LoopnezOp, BnezLoopOp>(op);
}

/// The operands of `loop` that are its iter_args' initial values (they come
/// after loopnez's count).
static MutableArrayRef<OpOperand> initialValueOperands(Operation *loop) {
  return loop->getOpOperands().take_back(loop->getNumResults());
}

/// Whether `value` is used again at or after `op`, in `op`'s block: by a
/// later op, or by an op nested inside `op` or a later op. Direct operands
/// of `op` itself don't count.
static bool isUsedAtOrAfter(Value value, Operation *op) {
  Block *block = op->getBlock();
  for (OpOperand &use : value.getUses()) {
    Operation *user = use.getOwner();
    if (user == op) {
      continue;
    }
    Operation *ancestor = block->findAncestorOpInBlock(*user);
    if (ancestor == op || (ancestor && op->isBeforeInBlock(ancestor))) {
      return true;
    }
  }
  return false;
}

/// Whether `op` overwriting `use`'s value in place would destroy a value the
/// program still needs: one used at or after `op`, or one defined outside
/// `op`'s block, i.e. before a loop that `op` is in, whose next iteration
/// reads it again.
static bool overwriteNeedsCopy(OpOperand &use) {
  Operation *op = use.getOwner();
  Value value = use.get();
  return value.getParentBlock() != op->getBlock() || isUsedAtOrAfter(value, op);
}

/// Whether `loop`'s initial-value operand `use` can't simply hand its
/// register to the iter_arg: on top of overwriteNeedsCopy, the same value
/// can't start two iter_args (both would want its register).
static bool initialValueNeedsCopy(Operation *loop, OpOperand &use) {
  if (overwriteNeedsCopy(use)) {
    return true;
  }
  for (OpOperand &otherUse : initialValueOperands(loop)) {
    if (&otherUse != &use && otherUse.get() == use.get()) {
      return true;
    }
  }
  return false;
}

/// Makes `use` read a fresh copy of its value (`esppie.mov`, `esppie.mv.qr`
/// or `esppie.mov.s`, inserted just before the user), so the original keeps
/// its own register.
static LogicalResult insertCopy(OpOperand &use, StringRef reason) {
  Operation *user = use.getOwner();
  Value value = use.get();
  OpBuilder builder(user);
  MLIRContext *context = builder.getContext();
  if (isa<AddressRegisterType>(value.getType())) {
    auto copy =
        MovOp::create(builder, user->getLoc(), AddressRegisterType::getUnassigned(context), value);
    use.set(copy.getResult());
    return success();
  }
  if (isa<VectorRegisterType>(value.getType())) {
    auto copy =
        MvQrOp::create(builder, user->getLoc(), VectorRegisterType::getUnassigned(context), value);
    use.set(copy.getQu());
    return success();
  }
  if (isa<FloatRegisterType>(value.getType())) {
    auto copy =
        MovSOp::create(builder, user->getLoc(), FloatRegisterType::getUnassigned(context), value);
    use.set(copy.getFr());
    return success();
  }
  if (isSpecialRegister(value.getType())) {
    return user->emitError("can't copy a value of type ")
           << value.getType() << " (" << reason
           << "): there is only one such register, so only one of its values can be live at "
              "a time";
  }
  return user->emitError("can't copy a value of type ")
         << value.getType() << " (" << reason
         << "): esppie only has moves for address, float and q registers";
}

/// Inserts the copies that tied operands and iter_args need (see
/// overwriteNeedsCopy) in `block` and the loop bodies inside it, before any
/// register is assigned.
static LogicalResult breakSharedRegisters(Block &block) {
  for (Operation &op : block) {
    for (OpResult result : op.getResults()) {
      OpOperand *tied = tiedOperand(result);
      if (tied && overwriteNeedsCopy(*tied)) {
        if (failed(insertCopy(*tied, "it is still needed after this op overwrites it"))) {
          return failure();
        }
      }
    }
    if (!isLoop(&op)) {
      continue;
    }
    for (OpOperand &initialValue : initialValueOperands(&op)) {
      if (initialValueNeedsCopy(&op, initialValue)) {
        if (failed(insertCopy(
                initialValue, "it is still needed while the loop's iter_arg has its "
                              "register"
            ))) {
          return failure();
        }
      }
    }
    if (failed(breakSharedRegisters(op.getRegion(0).front()))) {
      return failure();
    }
  }
  return success();
}

//===----------------------------------------------------------------------===//
// Liveness
//===----------------------------------------------------------------------===//

namespace {
/// Where a value's register can be freed.
struct ValueLifetime {
  /// The op in the value's defining block that uses it last, directly or
  /// through an op nested inside it; null if the value is unused.
  Operation *lastUser = nullptr;
  /// Whether that use is nested inside `lastUser` (a loop's body), so the
  /// value is live until `lastUser` ends, not just until it starts.
  bool usedInsideLastUser = false;
};
} // namespace

static ValueLifetime computeLifetime(Value value) {
  Block *definingBlock = value.getParentBlock();
  ValueLifetime lifetime;
  for (OpOperand &use : value.getUses()) {
    Operation *user = use.getOwner();
    Operation *ancestor = definingBlock->findAncestorOpInBlock(*user);
    bool nested = ancestor != user;
    if (!lifetime.lastUser || lifetime.lastUser->isBeforeInBlock(ancestor)) {
      lifetime.lastUser = ancestor;
      lifetime.usedInsideLastUser = nested;
    }
    else if (ancestor == lifetime.lastUser && nested) {
      lifetime.usedInsideLastUser = true;
    }
  }
  return lifetime;
}

//===----------------------------------------------------------------------===//
// Assignment
//===----------------------------------------------------------------------===//

namespace {
/// Which registers of one register file are taken.
struct RegisterFile {
  RegisterFile(StringRef prefix, unsigned count) : prefix(prefix), busy(count), held(count) {
  }

  /// The lowest register that is neither busy nor held, if any.
  std::optional<unsigned> findFree() const {
    for (unsigned number = 0; number < busy.size(); ++number) {
      if (!busy[number] && !held[number]) {
        return number;
      }
    }
    return std::nullopt;
  }

  /// "a", "f" or "q", or a special register's name, for messages.
  StringRef prefix;
  /// Registers that hold a live value.
  llvm::BitVector busy;
  /// Registers kept for a loop's iter_arg while the loop runs, even between
  /// its body argument's last use and the definition of the value the body
  /// yields. Only that value may take one.
  llvm::BitVector held;
};

/// Assigns registers in one function.
class FunctionRegisterAssigner {
public:
  explicit FunctionRegisterAssigner(func::FuncOp function)
      : function(function), addressRegisters("a", AddressRegisterType::registerCount),
        floatRegisters("f", FloatRegisterType::registerCount),
        vectorRegisters("q", VectorRegisterType::registerCount), shiftAmountRegister("SAR", 1),
        shiftAmountByteRegister("SAR_BYTE", 1), accumulatorRegister("ACCX", 1),
        quadAccumulatorLowRegister("QACC_L", 1), quadAccumulatorHighRegister("QACC_H", 1) {
    addressRegisters.busy.set(returnAddressRegister);
    addressRegisters.busy.set(stackPointerRegister);
  }

  LogicalResult run() {
    if (function.isExternal()) {
      return success();
    }
    if (function.getNumResults() != 0) {
      return function.emitError("returning values isn't supported yet");
    }
    Block &entry = function.getBody().front();
    if (failed(breakSharedRegisters(entry))) {
      return failure();
    }
    if (failed(assignArguments(entry))) {
      return failure();
    }
    if (failed(assignBlock(entry))) {
      return failure();
    }
    // The arguments' types changed, so the function's type has to match.
    function.setFunctionType(
        FunctionType::get(function.getContext(), entry.getArgumentTypes(), /*results=*/{})
    );
    return success();
  }

private:
  RegisterFile &fileFor(Type type) {
    switch (*registerFileKind(type)) {
    case RegisterFileKind::Address:
      return addressRegisters;
    case RegisterFileKind::Float:
      return floatRegisters;
    case RegisterFileKind::Vector:
      return vectorRegisters;
    case RegisterFileKind::ShiftAmount:
      return shiftAmountRegister;
    case RegisterFileKind::ShiftAmountByte:
      return shiftAmountByteRegister;
    case RegisterFileKind::Accumulator:
      return accumulatorRegister;
    case RegisterFileKind::QuadAccumulatorLow:
      return quadAccumulatorLowRegister;
    case RegisterFileKind::QuadAccumulatorHigh:
      return quadAccumulatorHighRegister;
    }
    llvm_unreachable("unknown register file");
  }

  /// The arguments arrive in a2, a3, ... in order.
  LogicalResult assignArguments(Block &entry) {
    for (BlockArgument argument : entry.getArguments()) {
      unsigned number = firstArgumentRegister + argument.getArgNumber();
      if (!isa<AddressRegisterType>(argument.getType())) {
        return function.emitError("argument ")
               << argument.getArgNumber() << " has type " << argument.getType()
               << "; arguments arrive in address registers";
      }
      if (number > lastArgumentRegister) {
        return function.emitError("more than ")
               << lastArgumentRegister - firstArgumentRegister + 1
               << " arguments; the rest would arrive on the stack, which isn't supported yet";
      }
      std::optional<unsigned> alreadyAssigned = assignedNumber(argument.getType());
      if (alreadyAssigned && *alreadyAssigned != number) {
        return function.emitError("argument ") << argument.getArgNumber() << " arrives in a"
                                               << number << ", not a" << *alreadyAssigned;
      }
      assignRegister(argument, number);
    }
    return success();
  }

  /// Assigns registers to everything defined in `block`, in order.
  LogicalResult assignBlock(Block &block) {
    // Copies inserted before a yield go in front of the op being visited.
    for (Operation &op : llvm::make_early_inc_range(block)) {
      LogicalResult assigned = success();
      if (isLoop(&op)) {
        assigned = assignLoop(&op);
      }
      else if (auto yield = dyn_cast<YieldOp>(&op)) {
        assigned = assignYield(yield);
      }
      else {
        assigned = assignOp(&op);
      }
      if (failed(assigned)) {
        return failure();
      }
    }
    return success();
  }

  /// An instruction: its dying operands' registers are freed first, so its
  /// results can reuse them.
  LogicalResult assignOp(Operation *op) {
    releaseScheduled(releaseBefore, op);
    for (OpResult result : op->getResults()) {
      if (failed(assignResult(result))) {
        return failure();
      }
    }
    // Results nobody uses still need a register for the instruction to
    // write, but only until it has written them all.
    releaseScheduled(releaseAfter, op);
    return success();
  }

  LogicalResult assignResult(OpResult result) {
    Operation *op = result.getOwner();
    Type type = result.getType();
    if (!registerFileKind(type)) {
      return op->emitError("can't assign a register to a value of type ")
             << type << "; lower this op to esppie first";
    }
    RegisterFile &file = fileFor(type);

    // Written in place of an operand: breakSharedRegisters made sure the
    // operand dies here, so its register was just freed.
    if (OpOperand *tied = tiedOperand(result)) {
      unsigned number = *assignedNumber(tied->get().getType());
      assert(!file.busy[number] && "tied operand still live");
      assignRegister(result, number);
      return success();
    }

    // Already assigned in the input, or a special register (always
    // "assigned"). A register held for a loop's iter_arg only takes the
    // value the body yields.
    if (std::optional<unsigned> number = assignedNumber(type)) {
      bool heldForOtherValue = file.held[*number] && !isPreferredRegister(result, *number);
      if (file.busy[*number] || heldForOtherValue) {
        return emitRegisterTaken(op, file, *number);
      }
      assignRegister(result, *number);
      return success();
    }

    // Yielded by a loop body: take the iter_arg's register if it's free.
    auto preferred = preferredRegister.find(result);
    if (preferred != preferredRegister.end() && !file.busy[preferred->second]) {
      assignRegister(result, preferred->second);
      return success();
    }

    std::optional<unsigned> number = file.findFree();
    if (!number) {
      return op->emitError("ran out of ") << file.prefix << " registers: all " << file.busy.size()
                                          << " hold live values here (spilling isn't supported)";
    }
    assignRegister(result, *number);
    return success();
  }

  /// Whether `value` is a loop body's yielded value whose iter_arg is in
  /// register `number`.
  bool isPreferredRegister(Value value, unsigned number) const {
    auto preferred = preferredRegister.find(value);
    return preferred != preferredRegister.end() && preferred->second == number;
  }

  /// The error for a result whose register holds another live value.
  static LogicalResult emitRegisterTaken(Operation *op, const RegisterFile &file, unsigned number) {
    if (file.busy.size() == 1) {
      return op->emitError("result is written to ")
             << file.prefix << ", which holds another live value here (there is one " << file.prefix
             << " register, so its values can't overlap)";
    }
    return op->emitError("result is assigned ")
           << file.prefix << number << ", which holds another live value here";
  }

  /// A loop: each iter_arg takes its initial value's register and keeps it
  /// until the loop ends, when the loop's result takes it over.
  LogicalResult assignLoop(Operation *loop) {
    Block &body = loop->getRegion(0).front();
    auto yield = cast<YieldOp>(body.back());

    // breakSharedRegisters made sure every initial value dies at the loop's
    // start, with a register of its own.
    SmallVector<unsigned> iterArgRegisters;
    for (OpOperand &initialValue : initialValueOperands(loop)) {
      iterArgRegisters.push_back(*assignedNumber(initialValue.get().getType()));
    }
    // Frees loopnez's count (the hardware copies it into LCOUNT) and the
    // initial values' registers, which the body arguments take next.
    releaseScheduled(releaseBefore, loop);

    for (auto [argument, number] : llvm::zip_equal(body.getArguments(), iterArgRegisters)) {
      fileFor(argument.getType()).held.set(number);
      assignRegister(argument, number);
    }
    for (auto [yielded, number] : llvm::zip_equal(yield.getValues(), iterArgRegisters)) {
      preferIterArgRegister(body, yielded, number);
    }
    iterArgRegistersOfLoop[loop] = iterArgRegisters;

    if (failed(assignBlock(body))) {
      return failure();
    }

    // The yielded values were freed at the yield; the results take their
    // registers.
    for (auto [result, number] : llvm::zip_equal(loop->getResults(), iterArgRegisters)) {
      fileFor(result.getType()).held.reset(number);
      assignRegister(result, number);
    }
    // Values from outside the loop that the body used, and unused results.
    releaseScheduled(releaseAfter, loop);
    return success();
  }

  /// Offers `yielded`'s iter_arg register `number` to the op that defines
  /// it. Only a value defined by an op directly in the body can take the
  /// register when it's defined; anything else needs a copy at the yield.
  /// A value written in place of an operand gets the operand's register,
  /// so the offer goes back along the chain of tied operands to the op
  /// that started it (each link offered the register too, since assignment
  /// checks a tied result's operand first).
  void preferIterArgRegister(Block &body, Value yielded, unsigned number) {
    Value value = yielded;
    while (auto result = dyn_cast<OpResult>(value)) {
      if (result.getOwner()->getBlock() != &body) {
        return;
      }
      preferredRegister.try_emplace(value, number);
      OpOperand *tied = tiedOperand(result);
      if (!tied) {
        return;
      }
      value = tied->get();
    }
  }

  /// The end of a loop body: every yielded value has to be in its
  /// iter_arg's register. One that isn't (it was defined while that
  /// register was still busy, or outside the body) is copied into it.
  LogicalResult assignYield(YieldOp yield) {
    ArrayRef<unsigned> iterArgRegisters = iterArgRegistersOfLoop[yield->getParentOp()];
    for (auto [index, number] : llvm::enumerate(iterArgRegisters)) {
      Value yielded = yield.getValues()[index];
      if (assignedNumber(yielded.getType()) == number) {
        continue;
      }
      RegisterFile &file = fileFor(yielded.getType());
      if (file.busy[number] || isYieldedFrom(yield, file, number)) {
        return yield.emitError("can't move yielded value ")
               << index << " into its iter_arg's register " << file.prefix << number
               << ", which still holds a value the loop needs";
      }
      if (failed(
              insertCopy(yield->getOpOperand(index), "to move it into its iter_arg's register")
          )) {
        return failure();
      }
      assignRegister(yield.getValues()[index], number);
    }
    releaseScheduled(releaseBefore, yield);
    return success();
  }

  /// Whether one of `yield`'s operands is in register `number` of `file`.
  bool isYieldedFrom(YieldOp yield, RegisterFile &file, unsigned number) {
    for (Value yielded : yield.getValues()) {
      if (&fileFor(yielded.getType()) == &file && assignedNumber(yielded.getType()) == number) {
        return true;
      }
    }
    return false;
  }

  /// Puts `value` in register `number` and schedules the register's release
  /// after the value's last use.
  void assignRegister(Value value, unsigned number) {
    RegisterFile &file = fileFor(value.getType());
    assert(!file.busy[number] && "register already holds a live value");
    file.busy.set(number);
    value.setType(withRegister(value.getType(), number));

    ValueLifetime lifetime = computeLifetime(value);
    if (!lifetime.lastUser) {
      // Unused. A result keeps its register until its op has assigned all
      // of its results, so two of them don't share one.
      if (auto result = dyn_cast<OpResult>(value)) {
        releaseAfter[result.getOwner()].push_back(value);
      }
      else {
        file.busy.reset(number);
      }
    }
    else if (lifetime.usedInsideLastUser) {
      releaseAfter[lifetime.lastUser].push_back(value);
    }
    else {
      releaseBefore[lifetime.lastUser].push_back(value);
    }
  }

  /// Frees the registers of the values scheduled in `schedule` for `op`.
  void releaseScheduled(DenseMap<Operation *, SmallVector<Value>> &schedule, Operation *op) {
    auto scheduled = schedule.find(op);
    if (scheduled == schedule.end()) {
      return;
    }
    for (Value value : scheduled->second) {
      fileFor(value.getType()).busy.reset(*assignedNumber(value.getType()));
    }
    schedule.erase(scheduled);
  }

  func::FuncOp function;
  RegisterFile addressRegisters;
  RegisterFile floatRegisters;
  RegisterFile vectorRegisters;
  RegisterFile shiftAmountRegister;
  RegisterFile shiftAmountByteRegister;
  RegisterFile accumulatorRegister;
  RegisterFile quadAccumulatorLowRegister;
  RegisterFile quadAccumulatorHighRegister;

  /// Values whose register is freed when the walk reaches an op, before its
  /// results are assigned: the op is their last user.
  DenseMap<Operation *, SmallVector<Value>> releaseBefore;
  /// Values whose register is freed once an op is done: a loop whose body
  /// uses them, or the op that defines them, if unused.
  DenseMap<Operation *, SmallVector<Value>> releaseAfter;
  /// For each value a loop body yields, its iter_arg's register.
  DenseMap<Value, unsigned> preferredRegister;
  /// For each loop, its iter_args' registers, in order.
  DenseMap<Operation *, SmallVector<unsigned>> iterArgRegistersOfLoop;
};

struct EsPieAssignRegisters : esppie::impl::EsPieAssignRegistersBase<EsPieAssignRegisters> {
  /// Runs once per module (the anchor set in the .td file).
  void runOnOperation() override {
    for (auto function : getOperation().getOps<func::FuncOp>()) {
      FunctionRegisterAssigner assigner(function);
      if (failed(assigner.run())) {
        signalPassFailure();
        return;
      }
    }
  }
};
} // namespace
