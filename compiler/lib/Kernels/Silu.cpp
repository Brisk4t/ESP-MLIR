//===- Silu.cpp - SiLU and sigmoid gates, built directly in esppie --------===//
//
// Two kernels around the reference's sigmoid (ref_sigmoidf, in
// benchmarker/main/kernels/ref_math.h), each bit-identical to its C:
//   ee_silu          data[i] = data[i] * sigmoid(data[i])       in place
//   ee_sigmoid_gate  output[i] = output[i] * sigmoid(gate[i])  in place
// The second also does a GLU (each row's first half gated by its second)
// and attention output gates. Both are one builder: a value multiplied by the sigmoid
// of a gate, with the value, gate and output arrays mapped onto one or two
// pointers. (Three would not fit the a registers alongside the constants.)
//
// Unlike the other kernels, these are not linalg. Each element needs an
// exp polynomial and a divide on the scalar FPU, and a sigmoid spends its
// time waiting: every step of the exp, and every one of the divide's 25,
// needs the step before it. The way to go faster is to give the FPU two
// elements' independent work at once, which is a question of instruction
// order. The builder therefore writes the instructions itself, in the order
// the assembly prints them (the IR order is the assembly order). Only
// register assignment runs after it. CSE and the canonicalizer would merge
// the repeated constants and undo the order, so the kernels skip the
// pipeline.
//
// The schedule is a software pipeline. Element 0's exp runs first. Then,
// count - 1 times, element i's divide runs interleaved, one instruction each
// in turn, with element i + 1's exp, and element i is stored. The last
// element's divide runs on its own at the end.
//
// One element, as the C computes it (ref_expf, ref_sigmoidf), for gate g:
//
//   if g >= 0:  e = exp(-g)   sigmoid = 1 / (1 + e)     (1 + e fused: madd.s)
//   else:       e = exp(g)    sigmoid = e / (1 + e)     (e, then add.s)
//   exp(y) = 0 for y < -88, else  2^k * p(f)  with  k = (int)(z +- 0.5),
//            z = y * log2(e), f = z - k, p a degree-5 polynomial
//   output = value * sigmoid
//
// Both branches take exp of y = -|g|, so the exp needs no branch. Writing it
// that way changes no bit:
//   - z = |g| * -log2(e) is (-|g|) * log2(e): rounding to nearest doesn't
//     depend on the sign.
//   - z <= 0, so the reference's rounding offset is -0.5 except at z = -0,
//     where +0.5 and -0.5 both truncate to k = 0.
//   - y < -88 is |g| > 88. Clamping |g| to 88 instead gives k = -127, so 2^k
//     is built as 0.0 and e = p * 0 = 0, the reference's result. The clamp is
//     an integer min on |g|'s bits, which order like the floats, infinity
//     included. A NaN's bits are above infinity's, and a NaN is left
//     unclamped (movltz on inf_bits - bits), so it runs through the exp and
//     the divide and comes out NaN, as in the reference.
// The two branches differ only in what is divided, and movgez.s picks it
// on g's sign bit, with no branch: 1 and the fused 1 + p * 2^k for g >= 0,
// e and e + 1 otherwise. g = -0.0 takes the second pair where the C
// takes the first; both give 0.5. The divide is the ROM's __divsf3
// sequence (see EsPieOps.td), instruction for instruction, so it returns
// the correctly rounded quotient, as the C's call does.
//
// The constants are built once per call from movi / slli / add. The sign
// mask, the clamp, infinity's bits and the four coefficients that start a
// madd.s stay in a registers and are moved into an f register (wfr) where they are needed,
// as the C compiler's code does; the three used as plain operands
// (-log2(e), -0.5 and the first coefficient) stay in f registers, which
// leaves the a registers for two pointers.
//
//===----------------------------------------------------------------------===//

#include "EsPie/EsPieDialect.h"
#include "EsPie/EsPieHeaderEmitter.h"
#include "EsPie/Kernels.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"

#include <array>
#include <cassert>
#include <cstring>

using namespace mlir;
using namespace mlir::esppie;

namespace {

/// The values one element passes through, by name. An element's values are
/// a table indexed by these; each step reads some and writes one.
enum Slot : unsigned {
  NoSlot,

  // Shared by every element: the pointers to its arrays (array + 4 * i
  // for element i; ee_silu's are one pointer, ee_sigmoid_gate's value and
  // output another) and the constants.
  GatePointer,
  ValuePointer,
  OutputPointer,
  MagnitudeMask,     // a register: 0x7fffffff, clears the sign bit
  MagnitudeLimit,    // a register: 88.0f, exp(y) is 0 below y = -88
  InfinityBits,      // a register: 0x7f800000; a NaN's magnitude is above it
  NegativeLog2e,     // f register: -1.44269504f
  NegativeHalf,      // f register: -0.5f, the rounding offset for z <= 0
  Coefficient0,      // f register; the polynomial's coefficients, highest
  Coefficient1,      // power first, the rest in a registers
  Coefficient2,
  Coefficient3,
  Coefficient4,

  // The exp, and the choice of what to divide.
  Bits,              // the gate's bits (a register): the sign picks the branch
  Magnitude,         // |gate|'s bits
  NanTest,           // InfinityBits - Magnitude: negative for a NaN
  Clamped,           // Magnitude clamped to 88's bits, unless a NaN
  Absolute,          // |gate| (f register)
  Scaled,            // z = |gate| * -log2(e)
  Rounded,           // z - 0.5
  Exponent,          // k, then the bits of 2^k
  ExponentFloat,     // (float)k
  Fraction,          // f = z - k
  PolynomialA,       // p(f), built alternating between A and B
  PolynomialB,
  Scale,             // 2^k
  PositiveDenominator, // 1 + p * 2^k, fused
  One,               // 1.0
  Numerator,         // e = p * 2^k, then 1.0 if gate >= 0
  Denominator,       // e + 1, then 1 + p * 2^k if gate >= 0

  // The divide (the ROM's __divsf3), then the store.
  Seed,
  DenominatorMantissa,
  NewtonError,
  Reciprocal,
  ExponentAdjust,
  NumeratorMantissa,
  Quotient,
  Remainder,
  SecondError,
  Input,             // the value, loaded for the final multiply
  Output,            // value * sigmoid

  SlotCount
};

/// The instructions the steps use.
enum class Opcode {
  LoadWord,     // l32i result, operand0, offset
  And,
  Min,
  Sub,
  Movltz,       // operand0 is the value kept when operand2 >= 0
  Wfr,
  Addi,         // immediate: the addend
  Slli,         // immediate: the shift
  MulS,
  AddS,
  SubS,
  MaddS,        // operand0 is the accumulator
  ConstS,       // immediate: the table index
  TruncS,       // immediate: the scale
  FloatS,       // immediate: the scale
  MovgezS,      // operand0 is the value kept when operand2 < 0
  MovS,
  NegS,
  Div0S,
  Nexp01S,
  MaddnS,       // operand0 is the accumulator
  MkdadjS,      // operand0 is updated in place
  AddexpS,
  AddexpmS,
  DivnS,        // operand0 is updated in place
  LoadFloat,    // lsi result, operand0, offset
  StoreFloat,   // ssi operand0, operand1, offset (no result)
};

/// One instruction of one element. Loads and stores add the element's own
/// byte offset to `immediate`.
struct Step {
  Opcode opcode;
  Slot result;
  std::array<Slot, 3> operands;
  int32_t immediate = 0;
};

/// The exp of -|x| and the choice of numerator and denominator (see the
/// file comment), in the order the C compiler computes them.
constexpr Step expSteps[] = {
    {Opcode::LoadWord, Bits, {GatePointer}, 0},
    {Opcode::And, Magnitude, {Bits, MagnitudeMask}},
    {Opcode::Sub, NanTest, {InfinityBits, Magnitude}},
    {Opcode::Min, Clamped, {Magnitude, MagnitudeLimit}},
    {Opcode::Movltz, Clamped, {Clamped, Magnitude, NanTest}},
    {Opcode::Wfr, Absolute, {Clamped}},
    {Opcode::MulS, Scaled, {Absolute, NegativeLog2e}},
    {Opcode::AddS, Rounded, {Scaled, NegativeHalf}},
    {Opcode::TruncS, Exponent, {Rounded}, 0},
    {Opcode::FloatS, ExponentFloat, {Exponent}, 0},
    {Opcode::SubS, Fraction, {Scaled, ExponentFloat}},
    // p = (((c0 f + c1) f + c2) f + c3) f + c4) f + 1, each step one madd.s
    // into a fresh accumulator holding the next coefficient.
    {Opcode::Wfr, PolynomialA, {Coefficient1}},
    {Opcode::MaddS, PolynomialA, {PolynomialA, Fraction, Coefficient0}},
    {Opcode::Wfr, PolynomialB, {Coefficient2}},
    {Opcode::MaddS, PolynomialB, {PolynomialB, Fraction, PolynomialA}},
    {Opcode::Wfr, PolynomialA, {Coefficient3}},
    {Opcode::MaddS, PolynomialA, {PolynomialA, Fraction, PolynomialB}},
    {Opcode::Wfr, PolynomialB, {Coefficient4}},
    {Opcode::MaddS, PolynomialB, {PolynomialB, Fraction, PolynomialA}},
    {Opcode::ConstS, PolynomialA, {}, 1},
    {Opcode::MaddS, PolynomialA, {PolynomialA, Fraction, PolynomialB}},
    // 2^k from its exponent field.
    {Opcode::Addi, Exponent, {Exponent}, 127},
    {Opcode::Slli, Exponent, {Exponent}, 23},
    {Opcode::Wfr, Scale, {Exponent}},
    // Both branches' operands, then the one the gate's sign picks.
    {Opcode::MulS, Numerator, {PolynomialA, Scale}},
    {Opcode::ConstS, PositiveDenominator, {}, 1},
    {Opcode::MaddS, PositiveDenominator, {PositiveDenominator, PolynomialA, Scale}},
    {Opcode::ConstS, One, {}, 1},
    {Opcode::AddS, Denominator, {Numerator, One}},
    {Opcode::MovgezS, Numerator, {Numerator, One, Bits}},
    {Opcode::MovgezS, Denominator, {Denominator, PositiveDenominator, Bits}},
};

/// Numerator / Denominator, as the ROM's __divsf3 (0x40056124) computes it:
/// the same instructions, in the same order, reading the same values. Then
/// value * the quotient, stored to the output.
constexpr Step divideSteps[] = {
    {Opcode::Div0S, Seed, {Denominator}},
    {Opcode::Nexp01S, DenominatorMantissa, {Denominator}},
    {Opcode::ConstS, NewtonError, {}, 1},
    {Opcode::MaddnS, NewtonError, {NewtonError, DenominatorMantissa, Seed}},
    {Opcode::MovS, Reciprocal, {Seed}},
    {Opcode::MovS, ExponentAdjust, {Denominator}},
    {Opcode::Nexp01S, NumeratorMantissa, {Numerator}},
    {Opcode::MaddnS, Reciprocal, {Reciprocal, NewtonError, Reciprocal}},
    {Opcode::ConstS, NewtonError, {}, 1},
    {Opcode::ConstS, Quotient, {}, 0},
    {Opcode::NegS, Remainder, {NumeratorMantissa}},
    {Opcode::MaddnS, NewtonError, {NewtonError, DenominatorMantissa, Reciprocal}},
    {Opcode::MaddnS, Quotient, {Quotient, Remainder, Seed}},
    {Opcode::MkdadjS, ExponentAdjust, {ExponentAdjust, Numerator}},
    {Opcode::MaddnS, Reciprocal, {Reciprocal, NewtonError, Reciprocal}},
    {Opcode::MaddnS, Remainder, {Remainder, DenominatorMantissa, Quotient}},
    {Opcode::ConstS, SecondError, {}, 1},
    {Opcode::MaddnS, SecondError, {SecondError, DenominatorMantissa, Reciprocal}},
    {Opcode::MaddnS, Quotient, {Quotient, Remainder, Reciprocal}},
    {Opcode::NegS, NumeratorMantissa, {NumeratorMantissa}},
    {Opcode::MaddnS, Reciprocal, {Reciprocal, SecondError, Reciprocal}},
    {Opcode::MaddnS, NumeratorMantissa, {NumeratorMantissa, DenominatorMantissa, Quotient}},
    {Opcode::AddexpmS, Quotient, {Quotient, ExponentAdjust}},
    {Opcode::AddexpS, Reciprocal, {Reciprocal, ExponentAdjust}},
    {Opcode::DivnS, Quotient, {Quotient, NumeratorMantissa, Reciprocal}},
    {Opcode::LoadFloat, Input, {ValuePointer}, 0},
    {Opcode::MulS, Output, {Input, Quotient}},
    {Opcode::StoreFloat, NoSlot, {Output, OutputPointer}, 0},
};

/// One element on its way through a list of steps.
struct Element {
  std::array<Value, SlotCount> values;
  ArrayRef<Step> steps;
  size_t nextStep = 0;
  int32_t byteOffset = 0; // from the pointers to this element

  bool isDone() const { return nextStep == steps.size(); }
};

/// The bits of float `value`, as the a-register constant the steps use.
uint32_t floatBits(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

/// Writes the SiLU's instructions at the builder's insertion point.
class SiluEmitter {
public:
  SiluEmitter(OpBuilder &builder, Location loc) : builder(builder), loc(loc) {}

  /// Builds `bits` in an a register: movi of the top 11 bits (signed),
  /// then the next 11 and the low 10 shifted in and added.
  Value materializeConstant(uint32_t bits) {
    int32_t top = static_cast<int32_t>(bits) >> 21;
    int32_t middle = static_cast<int32_t>((bits >> 10) & 0x7ff);
    int32_t low = static_cast<int32_t>(bits & 0x3ff);
    Value value = MoviOp::create(builder, loc, addressType(), builder.getI32IntegerAttr(top));
    value = SlliOp::create(builder, loc, addressType(), value, builder.getI32IntegerAttr(11));
    value = addSmallConstant(value, middle);
    value = SlliOp::create(builder, loc, addressType(), value, builder.getI32IntegerAttr(10));
    return addSmallConstant(value, low);
  }

  /// The float `value` in an f register: its bits built in an a register,
  /// then moved over.
  Value materializeFloat(float value) {
    return WfrOp::create(builder, loc, floatType(), materializeConstant(floatBits(value)));
  }

  /// Runs every remaining step of `element`.
  void emitAll(Element &element) {
    while (!element.isDone()) {
      emitStep(element);
    }
  }

  /// Runs the remaining steps of `first` and `second`, one of each in turn,
  /// so each one's instructions fill the other's waits.
  void emitInterleaved(Element &first, Element &second) {
    while (!first.isDone() || !second.isDone()) {
      if (!first.isDone()) {
        emitStep(first);
      }
      if (!second.isDone()) {
        emitStep(second);
      }
    }
  }

  Type addressType() { return AddressRegisterType::getUnassigned(builder.getContext()); }
  Type floatType() { return FloatRegisterType::getUnassigned(builder.getContext()); }

private:
  /// value + addend, for addend in 0..2047; nothing for 0.
  Value addSmallConstant(Value value, int32_t addend) {
    if (addend == 0) {
      return value;
    }
    Value constant =
        MoviOp::create(builder, loc, addressType(), builder.getI32IntegerAttr(addend));
    return AddOp::create(builder, loc, addressType(), value, constant);
  }

  /// Emits `element`'s next step and records the value it writes.
  void emitStep(Element &element) {
    const Step &step = element.steps[element.nextStep++];
    Value result = createInstruction(step, element);
    if (step.result != NoSlot) {
      element.values[step.result] = result;
    }
  }

  /// The instruction for `step`, reading `element`'s values; its result,
  /// or null for a store.
  Value createInstruction(const Step &step, const Element &element) {
    Value first = element.values[step.operands[0]];
    Value second = element.values[step.operands[1]];
    Value third = element.values[step.operands[2]];
    IntegerAttr immediate = builder.getI32IntegerAttr(step.immediate);
    IntegerAttr offset = builder.getI32IntegerAttr(step.immediate + element.byteOffset);
    switch (step.opcode) {
    case Opcode::LoadWord:
      return L32iOp::create(builder, loc, addressType(), first, offset);
    case Opcode::And:
      return AndOp::create(builder, loc, addressType(), first, second);
    case Opcode::Min:
      return MinOp::create(builder, loc, addressType(), first, second);
    case Opcode::Sub:
      return SubOp::create(builder, loc, addressType(), first, second);
    case Opcode::Movltz:
      return MovltzOp::create(builder, loc, addressType(), first, second, third);
    case Opcode::Wfr:
      return WfrOp::create(builder, loc, floatType(), first);
    case Opcode::Addi:
      return AddiOp::create(builder, loc, addressType(), first, immediate);
    case Opcode::Slli:
      return SlliOp::create(builder, loc, addressType(), first, immediate);
    case Opcode::MulS:
      return MulSOp::create(builder, loc, floatType(), first, second);
    case Opcode::AddS:
      return AddSOp::create(builder, loc, floatType(), first, second);
    case Opcode::SubS:
      return SubSOp::create(builder, loc, floatType(), first, second);
    case Opcode::MaddS:
      return MaddSOp::create(builder, loc, floatType(), first, second, third);
    case Opcode::ConstS:
      return ConstSOp::create(builder, loc, floatType(), immediate);
    case Opcode::TruncS:
      return TruncSOp::create(builder, loc, addressType(), first, immediate);
    case Opcode::FloatS:
      return FloatSOp::create(builder, loc, floatType(), first, immediate);
    case Opcode::MovgezS:
      return MovgezSOp::create(builder, loc, floatType(), first, second, third);
    case Opcode::MovS:
      return MovSOp::create(builder, loc, floatType(), first);
    case Opcode::NegS:
      return NegSOp::create(builder, loc, floatType(), first);
    case Opcode::Div0S:
      return Div0SOp::create(builder, loc, floatType(), first);
    case Opcode::Nexp01S:
      return Nexp01SOp::create(builder, loc, floatType(), first);
    case Opcode::MaddnS:
      return MaddnSOp::create(builder, loc, floatType(), first, second, third);
    case Opcode::MkdadjS:
      return MkdadjSOp::create(builder, loc, floatType(), first, second);
    case Opcode::AddexpS:
      return AddexpSOp::create(builder, loc, floatType(), first, second);
    case Opcode::AddexpmS:
      return AddexpmSOp::create(builder, loc, floatType(), first, second);
    case Opcode::DivnS:
      return DivnSOp::create(builder, loc, floatType(), first, second, third);
    case Opcode::LoadFloat:
      return LsiOp::create(builder, loc, floatType(), first, offset);
    case Opcode::StoreFloat:
      SsiOp::create(builder, loc, first, second, offset);
      return Value();
    }
    llvm_unreachable("unknown opcode");
  }

  OpBuilder &builder;
  Location loc;
};

/// One argument of a kernel, for its C declaration.
struct KernelArgument {
  StringRef name;
  StringRef cType;
  StringRef description;
};

/// Which argument each of the kernel's arrays and its count is. Arrays may
/// share an argument (ee_silu's are all one).
struct SigmoidKernel {
  StringRef name;
  ArrayRef<KernelArgument> arguments;
  unsigned gate, value, output, count;
};

/// Sets the C type and header description of every argument.
void describeArguments(func::FuncOp function, ArrayRef<KernelArgument> arguments) {
  Builder builder(function.getContext());
  for (auto [index, argument] : llvm::enumerate(arguments)) {
    function.setArgAttr(index, argumentNameAttribute, builder.getStringAttr(argument.name));
    function.setArgAttr(index, argumentCTypeAttribute, builder.getStringAttr(argument.cType));
    function.setArgAttr(index, argumentDescriptionAttribute,
                        builder.getStringAttr(argument.description));
  }
}

/// The argument indices of the kernel's distinct arrays, in argument order:
/// the pointers the loop carries and advances.
SmallVector<unsigned> arrayArguments(const SigmoidKernel &kernel) {
  SmallVector<unsigned> arrays;
  for (unsigned index = 0; index < kernel.arguments.size(); ++index) {
    if (index != kernel.count &&
        (index == kernel.gate || index == kernel.value || index == kernel.output)) {
      arrays.push_back(index);
    }
  }
  return arrays;
}

/// Points `element`'s array slots at `pointers` (one per entry of
/// arrayArguments, in its order).
void setPointers(Element &element, const SigmoidKernel &kernel, ArrayRef<unsigned> arrays,
                 ValueRange pointers) {
  for (auto [argument, pointer] : llvm::zip_equal(arrays, pointers)) {
    if (argument == kernel.gate) {
      element.values[GatePointer] = pointer;
    }
    if (argument == kernel.value) {
      element.values[ValuePointer] = pointer;
    }
    if (argument == kernel.output) {
      element.values[OutputPointer] = pointer;
    }
  }
}

/// Builds `kernel` (see the file comment) at the builder's insertion point.
void buildSigmoidKernel(OpBuilder &builder, Location loc, const SigmoidKernel &kernel) {
  SiluEmitter emitter(builder, loc);
  Type address = emitter.addressType();
  Type floating = emitter.floatType();

  SmallVector<Type> argumentTypes(kernel.arguments.size(), address);
  auto function =
      func::FuncOp::create(builder, loc, kernel.name, builder.getFunctionType(argumentTypes, {}));
  describeArguments(function, kernel.arguments);
  Block *entry = function.addEntryBlock();

  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(entry);
  SmallVector<unsigned> arrays = arrayArguments(kernel);
  SmallVector<Value> arrayPointers;
  for (unsigned argument : arrays) {
    arrayPointers.push_back(entry->getArgument(argument));
  }
  Value count = entry->getArgument(kernel.count);

  // The constants every element shares (the reference's, from ref_expf).
  std::array<Value, SlotCount> shared;
  shared[MagnitudeMask] = emitter.materializeConstant(0x7fffffffu);
  shared[MagnitudeLimit] = emitter.materializeConstant(floatBits(88.0f));
  shared[InfinityBits] = emitter.materializeConstant(0x7f800000u);
  shared[NegativeLog2e] = emitter.materializeFloat(-1.44269504f);
  shared[NegativeHalf] = emitter.materializeFloat(-0.5f);
  shared[Coefficient0] = emitter.materializeFloat(0.0013333f);
  shared[Coefficient1] = emitter.materializeConstant(floatBits(0.0096181f));
  shared[Coefficient2] = emitter.materializeConstant(floatBits(0.0555041f));
  shared[Coefficient3] = emitter.materializeConstant(floatBits(0.2402265f));
  shared[Coefficient4] = emitter.materializeConstant(floatBits(0.6931472f));

  // Element 0's exp, before the loop.
  Element firstExp;
  firstExp.values = shared;
  setPointers(firstExp, kernel, arrays, arrayPointers);
  firstExp.steps = expSteps;
  emitter.emitAll(firstExp);

  // count - 1 iterations, each finishing element i and starting i + 1. The
  // pointers and element i's numerator and denominator are carried.
  Value iterations = AddiOp::create(builder, loc, address, count, builder.getI32IntegerAttr(-1));
  SmallVector<Value> initialValues = arrayPointers;
  initialValues.push_back(firstExp.values[Numerator]);
  initialValues.push_back(firstExp.values[Denominator]);
  SmallVector<Type> carriedTypes(arrays.size(), address);
  carriedTypes.push_back(floating);
  carriedTypes.push_back(floating);
  auto loop = LoopnezOp::create(builder, loc, carriedTypes, iterations, initialValues);
  Block *body = new Block();
  loop.getRegion().push_back(body);
  for (Type type : carriedTypes) {
    body->addArgument(type, loc);
  }
  size_t pointerCount = arrays.size();
  {
    OpBuilder::InsertionGuard bodyGuard(builder);
    builder.setInsertionPointToStart(body);
    ValueRange bodyPointers = body->getArguments().take_front(pointerCount);

    Element current;
    current.values = shared;
    setPointers(current, kernel, arrays, bodyPointers);
    current.values[Numerator] = body->getArgument(pointerCount);
    current.values[Denominator] = body->getArgument(pointerCount + 1);
    current.steps = divideSteps;

    Element next;
    next.values = shared;
    setPointers(next, kernel, arrays, bodyPointers);
    next.steps = expSteps;
    next.byteOffset = 4;

    emitter.emitInterleaved(current, next);
    SmallVector<Value> yielded;
    for (Value pointer : bodyPointers) {
      yielded.push_back(
          AddiOp::create(builder, loc, address, pointer, builder.getI32IntegerAttr(4)));
    }
    yielded.push_back(next.values[Numerator]);
    yielded.push_back(next.values[Denominator]);
    YieldOp::create(builder, loc, yielded);
  }

  // The last element's divide.
  Element last;
  last.values = shared;
  setPointers(last, kernel, arrays, loop.getResults().take_front(pointerCount));
  last.values[Numerator] = loop.getResult(pointerCount);
  last.values[Denominator] = loop.getResult(pointerCount + 1);
  last.steps = divideSteps;
  emitter.emitAll(last);

  func::ReturnOp::create(builder, loc);
}

} // namespace

void esppie::kernels::buildSilu(OpBuilder &builder, Location loc) {
  static constexpr KernelArgument arguments[] = {
      {"data", "float *", "float[count]   written, in place"},
      {"count", "uint32_t", "uint32_t, 1 or more"},
  };
  buildSigmoidKernel(builder, loc,
                     {"ee_silu", arguments, /*gate=*/0, /*value=*/0, /*output=*/0, /*count=*/1});
}

void esppie::kernels::buildSigmoidGate(OpBuilder &builder, Location loc) {
  static constexpr KernelArgument arguments[] = {
      {"output", "float *", "float[count]   written, output[i] *= sigmoid(gate[i])"},
      {"gate", "const float *", "float[count]; may be output"},
      {"count", "uint32_t", "uint32_t, 1 or more"},
  };
  buildSigmoidKernel(
      builder, loc,
      {"ee_sigmoid_gate", arguments, /*gate=*/1, /*value=*/0, /*output=*/0, /*count=*/2});
}
