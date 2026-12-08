//===- EsPieAsmEmitter.cpp - esppie to .S ---------------------------------===//
//
// The last stage of the pipeline. Prints each func.func as a windowed-ABI
// function (entry / retw) in its own IRAM section, as the hand-written
// pie_*.S files do. The body is printed one instruction per esppie op.
//
// The output is GNU as syntax, built by the ESP-IDF toolchain like any
// other .S file in a component, so LLVM never needs an Xtensa backend.
//
//===----------------------------------------------------------------------===//

#include "EsPie/EsPieAsmEmitter.h"
#include "EsPie/EsPieDialect.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Tools/mlir-translate/Translation.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Format.h"

#include <optional>
#include <string>

using namespace mlir;
using namespace mlir::esppie;

/// The assembly name of an assigned register (`a5`, `f8`, `q0`), or nothing
/// if it isn't assigned yet.
template <typename RegisterType>
static std::optional<std::string> assignedRegisterName(RegisterType registerType) {
  std::optional<unsigned> number = registerType.getNumber();
  if (!number) {
    return std::nullopt;
  }
  return (Twine(RegisterType::registerPrefix) + Twine(*number)).str();
}

/// The assembly name of the register `value` is in, or nothing if `value`
/// isn't in a register or its register isn't assigned yet.
static std::optional<std::string> registerName(Value value) {
  Type type = value.getType();
  if (auto addressRegister = dyn_cast<AddressRegisterType>(type)) {
    return assignedRegisterName(addressRegister);
  }
  if (auto floatRegister = dyn_cast<FloatRegisterType>(type)) {
    return assignedRegisterName(floatRegister);
  }
  if (auto vectorRegister = dyn_cast<VectorRegisterType>(type)) {
    return assignedRegisterName(vectorRegister);
  }
  return std::nullopt;
}

/// An immediate operand, as a signed number. (The generated getters, such as
/// AddiOp::getImmediate(), return it as uint32_t, which would print -1 as
/// 4294967295.)
static std::string immediate(IntegerAttr attribute) {
  return std::to_string(attribute.getInt());
}

namespace {

/// Prints the body of one function, one instruction per esppie op.
class FunctionBodyEmitter {
public:
  FunctionBodyEmitter(func::FuncOp function, llvm::raw_ostream &os) : function(function), os(os) {
  }

  /// Prints every op in `block`, in order.
  LogicalResult emitBlock(Block &block) {
    for (Operation &op : block) {
      if (failed(emitOp(&op))) {
        return failure();
      }
    }
    return success();
  }

private:
  /// Prints `op` with the function for its kind. Fails, with an error on
  /// `op`, if it has no instruction or one of its registers isn't assigned.
  LogicalResult emitOp(Operation *op) {
    if (auto load = dyn_cast<EeLdf128IpOp>(op)) {
      return emitLoadFloat128Immediate(load);
    }
    if (auto load = dyn_cast<EeLdf128XpOp>(op)) {
      return emitLoadFloat128Register(load);
    }
    if (auto store = dyn_cast<EeStf128IpOp>(op)) {
      return emitStoreFloat128Immediate(store);
    }
    if (auto store = dyn_cast<EeStf128XpOp>(op)) {
      return emitStoreFloat128Register(store);
    }
    if (auto multiplyAdd = dyn_cast<MaddSOp>(op)) {
      return emitMultiplyAdd(multiplyAdd);
    }
    if (auto move = dyn_cast<WfrOp>(op)) {
      return emitMoveToFloat(move);
    }
    if (auto move = dyn_cast<MoviOp>(op)) {
      return emitMoveImmediate(move);
    }
    if (auto move = dyn_cast<MovOp>(op)) {
      return emitMove(move);
    }
    if (auto add = dyn_cast<AddOp>(op)) {
      return emitAdd(add);
    }
    if (auto add = dyn_cast<AddiOp>(op)) {
      return emitAddImmediate(add);
    }
    if (auto shift = dyn_cast<SlliOp>(op)) {
      return emitShiftLeftImmediate(shift);
    }
    if (auto load = dyn_cast<L32iOp>(op)) {
      return emitLoad32(load);
    }
    if (auto store = dyn_cast<S32iOp>(op)) {
      return emitStore32(store);
    }
    // Every PIE instruction (EsPie_InstructionOp in EsPieOps.td) lists its
    // own assembly operands.
    if (auto instruction = dyn_cast<InstructionOpInterface>(op)) {
      return emitPieInstruction(instruction);
    }
    if (auto loop = dyn_cast<LoopnezOp>(op)) {
      return emitZeroOverheadLoop(loop);
    }
    if (auto loop = dyn_cast<BnezLoopOp>(op)) {
      return emitBranchLoop(loop);
    }
    // The yielded values are already in the iter_args' registers (they have
    // the same types), so there is nothing to move.
    if (isa<YieldOp>(op)) {
      return success();
    }
    // Becomes the `retw` that emitFunction() prints after the body.
    if (isa<func::ReturnOp>(op)) {
      return success();
    }
    // Anything else means the input wasn't fully lowered, and skipping it
    // would silently drop code.
    return op->emitError("no assembly for this op; lower it to esppie first");
  }

  //===--------------------------------------------------------------------===//
  // Four-float loads and stores
  //===--------------------------------------------------------------------===//
  //
  // The instruction lists the f registers highest lane first. The address
  // operand and the updated-address result share a register, which the
  // instruction names once.

  /// ee.ldf.128.ip f3, f2, f1, f0, a2, 16
  LogicalResult emitLoadFloat128Immediate(EeLdf128IpOp load) {
    return emitInstruction(
        load,
        {load.getLane3(), load.getLane2(), load.getLane1(), load.getLane0(), load.getAddress()},
        {immediate(load.getIncrementAttr())}
    );
  }

  /// ee.ldf.128.xp f3, f2, f1, f0, a2, a6
  LogicalResult emitLoadFloat128Register(EeLdf128XpOp load) {
    return emitInstruction(
        load, {load.getLane3(), load.getLane2(), load.getLane1(), load.getLane0(), load.getAddress(),
               load.getIncrement()}
    );
  }

  /// ee.stf.128.ip f3, f2, f1, f0, a4, 16
  LogicalResult emitStoreFloat128Immediate(EeStf128IpOp store) {
    return emitInstruction(
        store,
        {store.getLane3(), store.getLane2(), store.getLane1(), store.getLane0(), store.getAddress()},
        {immediate(store.getIncrementAttr())}
    );
  }

  /// ee.stf.128.xp f3, f2, f1, f0, a4, a5
  LogicalResult emitStoreFloat128Register(EeStf128XpOp store) {
    return emitInstruction(
        store, {store.getLane3(), store.getLane2(), store.getLane1(), store.getLane0(),
                store.getAddress(), store.getIncrement()}
    );
  }

  //===--------------------------------------------------------------------===//
  // Floating point
  //===--------------------------------------------------------------------===//

  /// madd.s f8, f0, f4. The accumulator and the result share a register.
  LogicalResult emitMultiplyAdd(MaddSOp multiplyAdd) {
    return emitInstruction(
        multiplyAdd,
        {multiplyAdd.getAccumulator(), multiplyAdd.getMultiplicand(), multiplyAdd.getMultiplier()}
    );
  }

  /// wfr f8, a8
  LogicalResult emitMoveToFloat(WfrOp move) {
    return emitInstruction(move, {move.getResult(), move.getSource()});
  }

  //===--------------------------------------------------------------------===//
  // Integer and address arithmetic
  //===--------------------------------------------------------------------===//

  /// movi a5, -2048
  LogicalResult emitMoveImmediate(MoviOp move) {
    return emitInstruction(move, {move.getResult()}, {immediate(move.getValueAttr())});
  }

  /// mov a6, a5
  LogicalResult emitMove(MovOp move) {
    return emitInstruction(move, {move.getResult(), move.getSource()});
  }

  /// add a6, a6, a5
  LogicalResult emitAdd(AddOp add) {
    return emitInstruction(add, {add.getResult(), add.getLhs(), add.getRhs()});
  }

  /// addi a5, a5, -128
  LogicalResult emitAddImmediate(AddiOp add) {
    return emitInstruction(
        add, {add.getResult(), add.getSource()}, {immediate(add.getImmediateAttr())}
    );
  }

  /// slli a6, a6, 2
  LogicalResult emitShiftLeftImmediate(SlliOp shift) {
    return emitInstruction(
        shift, {shift.getResult(), shift.getSource()}, {immediate(shift.getShiftAmountAttr())}
    );
  }

  /// l32i a7, a2, 1020
  LogicalResult emitLoad32(L32iOp load) {
    return emitInstruction(
        load, {load.getResult(), load.getBase()}, {immediate(load.getOffsetAttr())}
    );
  }

  /// s32i a8, a6, 0
  LogicalResult emitStore32(S32iOp store) {
    return emitInstruction(
        store, {store.getValue(), store.getBase()}, {immediate(store.getOffsetAttr())}
    );
  }

  //===--------------------------------------------------------------------===//
  // PIE instructions
  //===--------------------------------------------------------------------===//

  /// Prints the registers and immediates the instruction lists, in its
  /// order. The special registers it reads and writes (SAR, ACCX, ...) are
  /// implicit, so they aren't among them:
  ///   ee.vmulas.s8.accx.ld.ip q0, a2, 16, q1, q2
  LogicalResult emitPieInstruction(InstructionOpInterface instruction) {
    SmallVector<AssemblyOperand> assemblyOperands;
    instruction.getAssemblyOperands(assemblyOperands);
    SmallVector<std::string> operands;
    for (const AssemblyOperand &operand : assemblyOperands) {
      if (!operand.registerValue) {
        operands.push_back(std::to_string(operand.immediate));
        continue;
      }
      if (failed(appendRegisterName(instruction, operand.registerValue, operands))) {
        return failure();
      }
    }
    printInstruction(instruction->getName().stripDialect(), operands);
    return success();
  }

  //===--------------------------------------------------------------------===//
  // Loops
  //===--------------------------------------------------------------------===//

  /// The hardware runs the instructions between the loopnez and the end
  /// label `count` times, and skips them when `count` is 0:
  ///       loopnez a8, .Lname_0
  ///       <body>
  ///   .Lname_0:
  LogicalResult emitZeroOverheadLoop(LoopnezOp loop) {
    std::string endLabel = createLabel();
    if (failed(emitInstruction(loop, {loop.getCount()}, {endLabel}))) {
      return failure();
    }
    if (failed(emitBlock(loop.getRegion().front()))) {
      return failure();
    }
    os << endLabel << ":\n";
    return success();
  }

  /// Branches back to the start while the counter the body yields first is
  /// nonzero. Each loop gets its own label, so a nested loop's branch can't
  /// jump to the wrong start:
  ///   .Lname_1:
  ///       <body>
  ///       bnez    a7, .Lname_1
  LogicalResult emitBranchLoop(BnezLoopOp loop) {
    std::string startLabel = createLabel();
    os << startLabel << ":\n";
    Block &body = loop.getRegion().front();
    if (failed(emitBlock(body))) {
      return failure();
    }
    // The verifier checked that the body ends in a yield whose first
    // operand is the counter.
    auto yield = cast<YieldOp>(body.back());
    return emitNamedInstruction(loop, "bnez", {yield.getValues().front()}, {startLabel});
  }

  //===--------------------------------------------------------------------===//
  // Helpers
  //===--------------------------------------------------------------------===//

  /// Prints one instruction whose mnemonic is the op's name without the
  /// `esppie.` prefix, which is the assembly mnemonic.
  LogicalResult emitInstruction(
      Operation *op, ArrayRef<Value> registers, ArrayRef<std::string> trailingOperands = {}
  ) {
    return emitNamedInstruction(op, op->getName().stripDialect(), registers, trailingOperands);
  }

  /// Prints `mnemonic`, then the names of `registers`, then
  /// `trailingOperands` (immediates and labels), comma-separated:
  ///   addi    a7, a7, -1
  LogicalResult emitNamedInstruction(
      Operation *op, StringRef mnemonic, ArrayRef<Value> registers,
      ArrayRef<std::string> trailingOperands = {}
  ) {
    SmallVector<std::string> operands;
    for (Value value : registers) {
      if (failed(appendRegisterName(op, value, operands))) {
        return failure();
      }
    }
    llvm::append_range(operands, trailingOperands);
    printInstruction(mnemonic, operands);
    return success();
  }

  /// Appends the name of `value`'s register to `operands`. Fails, with an
  /// error on `op`, if it has none yet.
  static LogicalResult
  appendRegisterName(Operation *op, Value value, SmallVectorImpl<std::string> &operands) {
    std::optional<std::string> name = registerName(value);
    if (!name) {
      return op->emitError("no register assigned to a value of type ")
             << value.getType() << "; run esppie-assign-registers first";
    }
    operands.push_back(*name);
    return success();
  }

  /// Prints one line: the mnemonic, padded to 8 columns as in
  /// `entry   sp, 32`, then the operands.
  void printInstruction(StringRef mnemonic, ArrayRef<std::string> operands) {
    if (operands.empty()) {
      os << "    " << mnemonic << '\n';
      return;
    }
    os << "    " << llvm::left_justify(mnemonic, 7) << ' ' << llvm::join(operands, ", ") << '\n';
  }

  /// A label no other loop in the file uses: `.L` makes it local to the
  /// file, and the function name keeps two functions' labels apart.
  std::string createLabel() {
    return (".L" + function.getSymName() + "_" + Twine(labelCount++)).str();
  }

  func::FuncOp function;
  llvm::raw_ostream &os;
  /// How many labels this function has used.
  unsigned labelCount = 0;
};

} // namespace

/// Prints one function: the directives and prologue, the body, then the
/// epilogue. Fails on the first op it has no instruction for.
static LogicalResult emitFunction(func::FuncOp func, llvm::raw_ostream &os) {
  StringRef name = func.getSymName();

  // Directives, matching the hand-written kernels:
  //   .section .iram1.<name>  run from internal RAM, where code fetch is
  //                           fastest; "ax" = allocatable + executable
  //   .global / .type         export the symbol as a function for the C side
  //   .align 4                functions start 4-byte aligned
  // Then the prologue: `entry sp, 32` rotates the register window and
  // reserves the minimum 32-byte stack frame of the windowed ABI.
  os << "    .section .iram1." << name << ", \"ax\", @progbits\n"
     << "    .global " << name << "\n"
     << "    .type " << name << ", @function\n"
     << "    .align 4\n"
     << name << ":\n"
     << "    entry   sp, 32\n";

  FunctionBodyEmitter bodyEmitter(func, os);
  for (Block &block : func.getBody()) {
    if (failed(bodyEmitter.emitBlock(block))) {
      return failure();
    }
  }

  // Epilogue: `retw` returns and rotates the register window back. .size
  // records the function's length for the symbol table and the linker.
  os << "    retw\n"
     << "    .size " << name << ", .-" << name << "\n\n";
  return success();
}

LogicalResult mlir::esppie::emitAssembly(ModuleOp module, llvm::raw_ostream &os) {
  // The generated files get checked into other projects, so say where
  // they came from and that hand edits will be overwritten.
  os << "/* Generated from esppie IR by the ee compiler. Do not edit. */\n\n";
  for (auto func : module.getOps<func::FuncOp>()) {

    if (failed(emitFunction(func, os))) {
      return failure();
    }
  }
  return success();
}

/// The dialects an ee-translate input file may contain, so the parser knows
/// them.
static void registerTranslationDialects(DialectRegistry &registry) {
  registry.insert<esppie::EsPieDialect, func::FuncDialect>();
}

void mlir::esppie::registerToAsmTranslation() {
  // Constructing a TranslateFromMLIRRegistration adds a translation to a
  // global list; mlirTranslateMain then turns each one into a command-line
  // flag (--esppie-to-asm). The object itself can go out of scope.
  // emitAssembly is called with the parsed input file.
  TranslateFromMLIRRegistration registration(
      "esppie-to-asm", "Print esppie IR as ESP32-S3 assembly (.S)", emitAssembly,
      registerTranslationDialects
  );
}
