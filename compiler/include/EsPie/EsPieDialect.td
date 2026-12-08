//===- EsPieDialect.td - esppie dialect --------------------*- tablegen -*-===//

#ifndef ESPPIE_DIALECT_TD
#define ESPPIE_DIALECT_TD

include "mlir/IR/OpBase.td"

def EsPie_Dialect : Dialect {
  let name = "esppie";
  let cppNamespace = "::mlir::esppie";
  let summary = "ESP32-S3 Xtensa LX7 + PIE (ee.*) instructions";
  let description = [{
    One op per machine instruction, sitting just above assembly. Linalg
    kernels are tiled and vectorized (esppie-vectorize), lowered to it
    (esppie-lower-vector), given registers
    (esppie-assign-registers), and printed as .S (esppie-to-asm).
  }];

  // Generate the dialect's parseType/printType: they read or write a type's
  // mnemonic (`ar` in `!esppie.ar<a5>`) and hand the rest to that type's
  // own parser and printer.
  let useDefaultTypePrinterParser = 1;

}

// A register file of `count` registers, named `prefix`0 .. `prefix`<count-1>
// in assembly. `number` is unset until the register is assigned.
class EsPie_RegisterType<string name,
                        string typeMnemonic,
                        string prefix,
                        int count,
                        string summaryText
                        > : TypeDef<EsPie_Dialect, name>
{
  let mnemonic = typeMnemonic;
  let summary = summaryText;
  let description = "`!esppie." # typeMnemonic # "` is a register of this "
      # "file not yet assigned; `!esppie." # typeMnemonic # "<" # prefix
      # "N>` is register " # prefix # "N, for N in 0.." # !sub(count, 1)
      # ".";

  let parameters = (ins OptionalParameter<"std::optional<unsigned>">:$number);

  // `<a5>` rather than a bare number, so the IR names registers the way
  // the assembly does. Declares parse() and print().
  let hasCustomAssemblyFormat = 1;
  // Rejects register numbers past the end of the file. Declares verify().
  let genVerifyDecl = 1;

  // Default definitions of parse(), print() and verify(), shared by every
  // register file. They call the templates in EsPieDialect.cpp, which use
  // the file's registerPrefix and registerCount. A def replaces any of
  // them by setting the field, e.g.
  //   let printDefinition = [{
  //     void $cppClass::print(::mlir::AsmPrinter &printer) const { ... }
  //   }];
  // `$cppClass` becomes the C++ class name (AddressRegisterType, ...).
  code parseDefinition = [{
    ::mlir::Type $cppClass::parse(::mlir::AsmParser &parser) {
      return parseRegister<$cppClass>(parser);
    }
  }];
  code printDefinition = [{
    void $cppClass::print(::mlir::AsmPrinter &printer) const {
      printRegister(printer, *this);
    }
  }];
  code verifyDefinition = [{
    ::llvm::LogicalResult $cppClass::verify(
        ::llvm::function_ref<::mlir::InFlightDiagnostic()> emitError,
        std::optional<unsigned> number) {
      return verifyRegister<$cppClass>(emitError, number);
    }
  }];
  let extraClassDefinition = parseDefinition # printDefinition # verifyDefinition;

  let extraClassDeclaration = [{
    /// The register name prefix in assembly, and how many registers the
    /// file has.
    static constexpr ::llvm::StringLiteral registerPrefix = "}] # prefix # [{";
    static constexpr unsigned registerCount = }] # count # [{;

    /// The same register file, unassigned.
    static }] # name # [{Type getUnassigned(::mlir::MLIRContext *context) {
      return get(context, std::nullopt);
    }

    bool isAssigned() const { return getNumber().has_value(); }
  }];
}

// AR: 16 visible 32-bit address registers, named a0..a15. With the windowed
// ABI, a0 holds the return address, a1 is the stack pointer, and arguments
// arrive in a2..a7.
def EsPie_AddressRegister
    : EsPie_RegisterType<"AddressRegister", "ar", "a", 16,
                         "32-bit address register (a0-a15)">;

// FR: 16 visible 32-bit floating-point registers, named f0..f15. They hold
// single-precision IEEE 754 values and provide the PIE floating-point data
// access path.
def EsPie_FloatRegister
    : EsPie_RegisterType<"FloatRegister", "fr", "f", 16,
                         "32-bit floating-point register (f0-f15)">;

// QR: eight visible 128-bit vector registers, named q0..q7. Each register
// can be viewed as sixteen 8-bit, eight 16-bit, or four 32-bit integer lanes.
// QR registers carry values for the PIE 128-bit memory and vector operations.
def EsPie_VectorRegister
    : EsPie_RegisterType<"VectorRegister", "qr", "q", 8,
                         "128-bit PIE vector register (q0-q7)">;

// Special registers are implicit operands of the instructions that use them.
class EsPie_SpecialRegisterType<string name,
                                string typeMnemonic,
                                int width,
                                string summaryText
                                > : TypeDef<EsPie_Dialect, name>
{
  let mnemonic = typeMnemonic;
  let summary = summaryText;
  let description = "`!esppie." # typeMnemonic
      # "` is the " # summaryText # ".";

  let extraClassDeclaration = [{
    /// The architectural width of this special register.
    static constexpr unsigned bitWidth = }] # width # [{;
  }];
}

// SAR: 6-bit shift amount register. Vector shifts use its lower five bits;
// multiplication and FFT instructions use its value to shift intermediate
// multiplication results.
def EsPie_ShiftAmountRegister
    : EsPie_SpecialRegisterType<"ShiftAmountRegister", "sar", 6,
                                "6-bit shift amount register">;

// SAR_BYTE: 4-bit byte shift amount register used for non-aligned 128-bit
// data. Load instructions write the byte offset, and source/unaligned
// arithmetic instructions consume it.
def EsPie_ShiftAmountByteRegister
    : EsPie_SpecialRegisterType<"ShiftAmountByteRegister", "sar_byte", 4,
                                "4-bit byte shift amount register">;

// ACCX: 40-bit multiplier-accumulator register. Vector multiply-accumulate
// instructions accumulate their results here, and SRS.ACCX shifts it when
// producing a result.
def EsPie_AccumulatorRegister
    : EsPie_SpecialRegisterType<"AccumulatorRegister", "accx", 40,
                                "40-bit multiplier-accumulator register">;

// QACC_H: 160-bit high successive accumulator. Segmented vector multiply-
// accumulate instructions add results to its corresponding accumulator
// segments.
def EsPie_QuadAccumulatorHighRegister
    : EsPie_SpecialRegisterType<"QuadAccumulatorHighRegister", "qacc_h", 160,
                                "160-bit high successive accumulator register">;

// QACC_L: 160-bit low successive accumulator. It is the paired low
// accumulator used with QACC_H for segmented vector multiply-accumulate
// operations.
def EsPie_QuadAccumulatorLowRegister
    : EsPie_SpecialRegisterType<"QuadAccumulatorLowRegister", "qacc_l", 160,
                                "160-bit low successive accumulator register">;

// FFT_BIT_WIDTH: 4-bit mode register used by EE.BITREV. Values 0..7 select
// the documented 3-bit through 10-bit bit-reversal operating modes.
def EsPie_FftBitWidthRegister
    : EsPie_SpecialRegisterType<"FftBitWidthRegister", "fft_bit_width", 4,
                                "4-bit FFT bit-width register">;

// UA_STATE: 128-bit state register for the unaligned FFT load instruction.
// It retains the prior non-aligned data so the next load can concatenate and
// shift it into the required aligned 128-bit result.
def EsPie_UaStateRegister
    : EsPie_SpecialRegisterType<"UaStateRegister", "ua_state", 128,
                                "128-bit unaligned-access state register">;

// Union of all register types exposed by the dialect. Special registers are
// included for type constraints even though instructions address them
// implicitly rather than naming them as explicit operands.
def EsPie_AnyRegister
    : AnyTypeOf<[EsPie_AddressRegister, EsPie_FloatRegister,
                 EsPie_VectorRegister, EsPie_ShiftAmountRegister,
                 EsPie_ShiftAmountByteRegister, EsPie_AccumulatorRegister,
                 EsPie_QuadAccumulatorHighRegister,
                 EsPie_QuadAccumulatorLowRegister,
                 EsPie_FftBitWidthRegister, EsPie_UaStateRegister],
                "any esppie register">;

#endif // ESPPIE_DIALECT_TD
