//===- EsPieOps.td - esppie ops ----------------------------*- tablegen -*-===//
//
// The ops of the esppie dialect, one per machine instruction. TableGen
// turns each `def` here into a C++ op class (EsPieOps.h.inc / .cpp.inc)
// with builders, accessors and, if an assemblyFormat is given, a parser
// and printer for its textual form.
//
// The first ops below are the ones the float kernels need. The
// PIE section after them adds most of the other ESP32-S3 PIE instructions
// (the TRM's chapter 1.8):
// 128-bit q-register loads and stores, the int8/int16 vector arithmetic,
// multiply-accumulate into ACCX and QACC, comparisons, logic, shifts and
// unaligned access. Left out, as no kernel here needs them: the
// fixed-point FFT instructions (ee.fft.*, ee.bitrev, ee.cmul.*), the GPIO
// instructions, UA_STATE, the unsigned (u8/u16) forms, the .qup
// multiply-accumulate forms, ee.ldxq.32 / ee.stxq.32, ld.qr / st.qr, ee.vldhbc.16.incp,
// ee.srcq.128.st.incp and ee.slcxxp.2q / ee.srcxxp.2q. Each is one more def
// in the same pattern if it's ever needed.
//
// The semantics and immediate ranges come from esp-dl's
// ESP32-S3 references (tools/agents/skills/esp32s3-pie-simd/references/
// xtensa_isa.md and pie_instruction_set.md), checked against
// xtensa-esp32s3-elf-as with `.begin no-transform`, so the assembler can't
// quietly expand an out-of-range immediate into several instructions.
// Where the two disagree, the assembler wins:
//   - ee.ldf.128 / ee.stf.128 are missing from esp-dl's PIE reference; their
//     operands follow esp-dl's dl_fft2r_fc32_aes3.S (the .64 forms) and the
//     hand-written benchmarker/main/pie/pie_conv_px.S.
//   - xtensa_isa.md swaps WFR and RFR: `wfr fr, as` moves an a register
//     into an f register.
//   - xtensa_isa.md gives SLLI a shift of 0..31; 0 doesn't encode.
//
// Values are SSA, so an instruction that overwrites one of its inputs (a
// post-incremented address, an accumulator) takes the old value and
// returns the new one, and AllTypesMatch ties the two to one register.
// Register assignment must then give the old value no later uses.
//
//===----------------------------------------------------------------------===//

#ifndef ESPPIE_OPS_TD
#define ESPPIE_OPS_TD

include "EsPie/EsPieDialect.td"
include "EsPie/EsPieInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

// Base class for every esppie op: puts the op in the esppie dialect, so
// `def EsPie_FooOp : EsPie_Op<"foo">` is spelled `esppie.foo` in IR. The
// mnemonics are the assembly mnemonics, so the IR reads like the .S.
class EsPie_Op<string mnemonic, list<Trait> traits = []>
    : Op<EsPie_Dialect, mnemonic, traits>;

//===----------------------------------------------------------------------===//
// Immediates
//===----------------------------------------------------------------------===//

class EsPie_IntMultipleOf<int step>
    : AttrConstraint<
          CPred<"::llvm::cast<::mlir::IntegerAttr>($_self).getInt() % "
                # step # " == 0">,
          "whose value is a multiple of " # step>;

class EsPie_Immediate<int minimum, int maximum, list<AttrConstraint> extra = []>
    : ConfinedAttr<I32Attr,
                   !listconcat([IntMinValue<minimum>, IntMaxValue<maximum>],
                               extra)>;

// The range each instruction can encode in one word.
def EsPie_AddiImmediate : EsPie_Immediate<-128, 127>;
def EsPie_MoviImmediate : EsPie_Immediate<-2048, 2047>;
def EsPie_SlliShiftAmount : EsPie_Immediate<1, 31>;
def EsPie_L32iOffset : EsPie_Immediate<0, 1020, [EsPie_IntMultipleOf<4>]>;
// A 4-bit signed count of 16-byte steps.
def EsPie_Float128Increment
    : EsPie_Immediate<-128, 112, [EsPie_IntMultipleOf<16>]>;

//===----------------------------------------------------------------------===//
// PIE loads and stores of four floats
//===----------------------------------------------------------------------===//

// ee.ldf.128.{ip,xp}: loads 16 bytes into four f registers, then adds the
// increment to the address. The address is forced down to a multiple of 16.
class EsPie_LoadFloat128Op<string mnemonic, dag incrementArgument,
                           string incrementType, string incrementSummary>
    : EsPie_Op<mnemonic, [MemoryEffects<[MemRead]>,
                          AllTypesMatch<["address", "updated_address"]>]> {
  let summary = "load four floats into f registers, post-increment";
  let description = [{
    `lane0` is the float at the lowest address and `lane3` the highest. The
    assembly lists the f registers the other way round:

      }] # mnemonic # [{ <lane3>, <lane2>, <lane1>, <lane0>, <address>, <increment>

    `updated_address` is `address` plus }] # incrementSummary # [{, in the same
    register. `address` should be 16-byte aligned: its low 4 bits are
    ignored.
  }];

  let arguments = !con((ins EsPie_AddressRegister:$address), incrementArgument);
  let results = (outs EsPie_AddressRegister:$updated_address,
                      EsPie_FloatRegister:$lane0, EsPie_FloatRegister:$lane1,
                      EsPie_FloatRegister:$lane2, EsPie_FloatRegister:$lane3);
  let assemblyFormat = "$address `,` $increment attr-dict `:` qualified(type($address)) "
      # incrementType # " `->` qualified(type($lane0)) `,` qualified(type($lane1)) `,` "
      # "qualified(type($lane2)) `,` qualified(type($lane3))";
}

// ee.ldf.128.ip: the load with a constant increment, for walking a buffer in
// fixed steps (16 moves on to the next four floats).
//   %next, %f0, %f1, %f2, %f3 = esppie.ee.ldf.128.ip %address, 16
//       : !esppie.ar -> !esppie.fr, !esppie.fr, !esppie.fr, !esppie.fr
def EsPie_EeLdf128IpOp
    : EsPie_LoadFloat128Op<"ee.ldf.128.ip",
                           (ins EsPie_Float128Increment:$increment), "",
                           "the immediate `increment` (-128..112, a multiple of 16)">;

// ee.ldf.128.xp: the load with the increment in an a register, for steps the
// immediate can't hold, such as a row stride.
//   %next, %f0, %f1, %f2, %f3 = esppie.ee.ldf.128.xp %address, %step
//       : !esppie.ar, !esppie.ar -> !esppie.fr, !esppie.fr, !esppie.fr, !esppie.fr
def EsPie_EeLdf128XpOp
    : EsPie_LoadFloat128Op<"ee.ldf.128.xp",
                           (ins EsPie_AddressRegister:$increment),
                           "`,` qualified(type($increment))",
                           "the register `increment`">;

// ee.stf.128.{ip,xp}: stores four f registers as 16 bytes, then adds the
// increment to the address.
class EsPie_StoreFloat128Op<string mnemonic, dag incrementArgument,
                            string incrementType, string incrementSummary>
    : EsPie_Op<mnemonic, [MemoryEffects<[MemWrite]>,
                          AllTypesMatch<["address", "updated_address"]>]> {
  let summary = "store four floats from f registers, post-increment";
  let description = [{
    `lane0` goes to the lowest address and `lane3` the highest. The assembly
    lists the f registers the other way round:

      }] # mnemonic # [{ <lane3>, <lane2>, <lane1>, <lane0>, <address>, <increment>

    `updated_address` is `address` plus }] # incrementSummary # [{, in the same
    register. `address` should be 16-byte aligned: its low 4 bits are
    ignored.
  }];

  let arguments = !con((ins EsPie_FloatRegister:$lane0,
                            EsPie_FloatRegister:$lane1,
                            EsPie_FloatRegister:$lane2,
                            EsPie_FloatRegister:$lane3,
                            EsPie_AddressRegister:$address),
                       incrementArgument);
  let results = (outs EsPie_AddressRegister:$updated_address);
  let assemblyFormat = "$lane0 `,` $lane1 `,` $lane2 `,` $lane3 `,` $address "
      # "`,` $increment attr-dict `:` qualified(type($lane0)) `,` qualified(type($lane1)) `,` "
      # "qualified(type($lane2)) `,` qualified(type($lane3)) `,` qualified(type($address)) " # incrementType;
}

// ee.stf.128.ip: the store with a constant increment, for writing a buffer in
// fixed steps (16 moves on to the next four floats).
//   %next = esppie.ee.stf.128.ip %f0, %f1, %f2, %f3, %address, 16
//       : !esppie.fr, !esppie.fr, !esppie.fr, !esppie.fr, !esppie.ar
def EsPie_EeStf128IpOp
    : EsPie_StoreFloat128Op<"ee.stf.128.ip",
                            (ins EsPie_Float128Increment:$increment), "",
                            "the immediate `increment` (-128..112, a multiple of 16)">;

// ee.stf.128.xp: the store with the increment in an a register, for steps the
// immediate can't hold, such as a row stride.
//   %next = esppie.ee.stf.128.xp %f0, %f1, %f2, %f3, %address, %step
//       : !esppie.fr, !esppie.fr, !esppie.fr, !esppie.fr, !esppie.ar, !esppie.ar
def EsPie_EeStf128XpOp
    : EsPie_StoreFloat128Op<"ee.stf.128.xp",
                            (ins EsPie_AddressRegister:$increment),
                            "`,` qualified(type($increment))",
                            "the register `increment`">;

//===----------------------------------------------------------------------===//
// Floating point
//===----------------------------------------------------------------------===//

// madd.s: one step of a float dot product. Chaining the result into the next
// madd.s's accumulator sums the products in one register, with no separate
// add.
//   %sum1 = esppie.madd.s %sum0, %input, %weight
//       : !esppie.fr, !esppie.fr, !esppie.fr
def EsPie_MaddSOp
    : EsPie_Op<"madd.s", [Pure, AllTypesMatch<["accumulator", "result"]>]> {
  let summary = "float multiply-add into an accumulator";
  let description = [{
    `result = accumulator + multiplicand * multiplier`, fused, in the
    accumulator's register:

      madd.s <accumulator>, <multiplicand>, <multiplier>
  }];
  let arguments = (ins EsPie_FloatRegister:$accumulator,
                       EsPie_FloatRegister:$multiplicand,
                       EsPie_FloatRegister:$multiplier);
  let results = (outs EsPie_FloatRegister:$result);
  let assemblyFormat = "$accumulator `,` $multiplicand `,` $multiplier "
      "attr-dict `:` qualified(type($accumulator)) `,` qualified(type($multiplicand)) `,` "
      "qualified(type($multiplier))";
}

// wfr: copies an a register into an f register. After `movi 0` it gives a
// float accumulator its starting 0.0, since the bits of integer 0 and of
// float 0.0 are the same.
//   %zero_float = esppie.wfr %zero : !esppie.ar -> !esppie.fr
def EsPie_WfrOp : EsPie_Op<"wfr", [Pure]> {
  let summary = "move an address register's bits into a float register";
  let description = [{
    Copies the 32 bits unchanged; no conversion. With `source` 0, it zeroes
    an accumulator:

      wfr <result>, <source>
  }];
  let arguments = (ins EsPie_AddressRegister:$source);
  let results = (outs EsPie_FloatRegister:$result);
  let assemblyFormat = "$source attr-dict `:` qualified(type($source)) `->` qualified(type($result))";
}

//===----------------------------------------------------------------------===//
// Integer and address arithmetic
//===----------------------------------------------------------------------===//

// movi: puts a constant in an a register, such as a loop count, a step too
// large for an instruction's immediate, or the 0 that wfr turns into 0.0.
//   %count = esppie.movi 8 : !esppie.ar
def EsPie_MoviOp : EsPie_Op<"movi", [Pure]> {
  let summary = "load a 12-bit signed immediate";
  let description = [{
      movi <result>, <value>        value in -2048..2047
  }];
  let arguments = (ins EsPie_MoviImmediate:$value);
  let results = (outs EsPie_AddressRegister:$result);
  let assemblyFormat = "$value attr-dict `:` qualified(type($result))";
}

// mov: copies an a register, for example to keep a base address that a
// post-incrementing load or store would otherwise use up.
//   %copy = esppie.mov %address : !esppie.ar -> !esppie.ar
def EsPie_MovOp : EsPie_Op<"mov", [Pure]> {
  let summary = "copy an address register";
  let description = [{
      mov <result>, <source>
  }];
  let arguments = (ins EsPie_AddressRegister:$source);
  let results = (outs EsPie_AddressRegister:$result);
  let assemblyFormat = "$source attr-dict `:` qualified(type($source)) `->` qualified(type($result))";
}

// add: adds two a registers, such as a base address and an offset that is
// only known at run time.
//   %sum = esppie.add %base, %offset : !esppie.ar, !esppie.ar -> !esppie.ar
def EsPie_AddOp : EsPie_Op<"add", [Pure, Commutative]> {
  let summary = "32-bit add";
  let description = [{
      add <result>, <lhs>, <rhs>
  }];
  let arguments = (ins EsPie_AddressRegister:$lhs,
                       EsPie_AddressRegister:$rhs);
  let results = (outs EsPie_AddressRegister:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` qualified(type($lhs)) `,` qualified(type($rhs)) "
      "`->` qualified(type($result))";
}

// addi: adds a small constant to an a register. Used to move a pointer and to
// count down a bnez_loop's counter.
//   %next = esppie.addi %counter, -1 : !esppie.ar -> !esppie.ar
def EsPie_AddiOp : EsPie_Op<"addi", [Pure]> {
  let summary = "add an 8-bit signed immediate";
  let description = [{
      addi <result>, <source>, <immediate>     immediate in -128..127
  }];
  let arguments = (ins EsPie_AddressRegister:$source,
                       EsPie_AddiImmediate:$immediate);
  let results = (outs EsPie_AddressRegister:$result);
  let assemblyFormat = "$source `,` $immediate attr-dict `:` qualified(type($source)) "
      "`->` qualified(type($result))";
}

// slli: multiplies an a register by a power of two, for example turning a
// float index into a byte offset (a shift of 2 multiplies by 4).
//   %bytes = esppie.slli %index, 2 : !esppie.ar -> !esppie.ar
def EsPie_SlliOp : EsPie_Op<"slli", [Pure]> {
  let summary = "shift left by an immediate";
  let description = [{
      slli <result>, <source>, <shift_amount>   shift_amount in 1..31

    A shift of 0 doesn't encode; use `mov`.
  }];
  let arguments = (ins EsPie_AddressRegister:$source,
                       EsPie_SlliShiftAmount:$shift_amount);
  let results = (outs EsPie_AddressRegister:$result);
  let assemblyFormat = "$source `,` $shift_amount attr-dict `:` qualified(type($source)) "
      "`->` qualified(type($result))";
}

// l32i: loads one 32-bit word into an a register, for example a function
// argument past a7, which the caller passes on the stack.
//   %value = esppie.l32i %base, 4 : !esppie.ar -> !esppie.ar
def EsPie_L32iOp : EsPie_Op<"l32i", [MemoryEffects<[MemRead]>]> {
  let summary = "load 32 bits from base + offset";
  let description = [{
      l32i <result>, <base>, <offset>     offset in 0..1020, a multiple of 4

    `base + offset` must be 4-byte aligned.
  }];
  let arguments = (ins EsPie_AddressRegister:$base,
                       EsPie_L32iOffset:$offset);
  let results = (outs EsPie_AddressRegister:$result);
  let assemblyFormat = "$base `,` $offset attr-dict `:` qualified(type($base)) `->` "
      "qualified(type($result))";
}

// s32i: stores one 32-bit word from an a register, for example a dot
// product read out of ACCX with rur.accx_0. It has no post-increment: the
// lowering moves the pointer with addi.
//   esppie.s32i %value, %base, 0 : !esppie.ar, !esppie.ar
def EsPie_S32iOp : EsPie_Op<"s32i", [MemoryEffects<[MemWrite]>]> {
  let summary = "store 32 bits to base + offset";
  let description = [{
      s32i <value>, <base>, <offset>     offset in 0..1020, a multiple of 4

    `base + offset` must be 4-byte aligned.
  }];
  let arguments = (ins EsPie_AddressRegister:$value,
                       EsPie_AddressRegister:$base,
                       EsPie_L32iOffset:$offset);
  let assemblyFormat = "$value `,` $base `,` $offset attr-dict `:` qualified(type($value)) `,` "
      "qualified(type($base))";
}

//===----------------------------------------------------------------------===//
// PIE instructions
//===----------------------------------------------------------------------===//
//
// Every op in this section derives from EsPie_InstructionOp, which gives it
// InstructionOpInterface: the assembly printer and register assignment
// handle all of them through it, so a new instruction needs only its def.
//
// Operand names follow the TRM's instruction fields (chapter 1.4.2):
//   as        address register, updated after the access; asOut is its new
//             value, in the same register
//   ad        address register holding the increment of an .xp form
//   ax, ay    address registers holding data (a multiplier, a shift)
//   au        address register an instruction writes
//   qx, qy    q registers read by vector arithmetic
//   qa, qz    q register written by vector arithmetic
//   qu        q register written by a load
//   qv        q register stored to memory
//   qs, qs0, qs1  q registers read (and, with an Out result, updated)
//   imm, sel, shift  immediates
//
// The special registers an instruction reads or writes implicitly (SAR,
// SAR_BYTE, ACCX, QACC_L, QACC_H) are SSA values of their register types,
// like any other register, so the IR shows the dataflow through them; they
// aren't printed in the assembly. Each has a single register, so register
// assignment rejects IR where two values of one are live at once.
//
// The IR form of every op is its operands (immediates included) in order,
// then the types:
//   %qu, %next = esppie.ee.vld.128.ip %as, 16
//       : (!esppie.ar) -> (!esppie.qr, !esppie.ar)

// The ranges below were checked against xtensa-esp32s3-elf-as at both ends
// and one past each. Where the TRM gives a different range, the assembler's
// is the one used.
// ee.vld.128.ip / ee.vst.128.ip / ee.ld.128.usar.ip / ee.src.q.ld.ip and the
// 128-bit QACC loads and stores: 8 bits of 16-byte steps.
def EsPie_Vector128Increment
    : EsPie_Immediate<-2048, 2032, [EsPie_IntMultipleOf<16>]>;
// The 64-bit loads and stores (h/l halves of a q register, two f registers,
// ACCX): 8 bits of 8-byte steps.
def EsPie_Vector64Increment
    : EsPie_Immediate<-1024, 1016, [EsPie_IntMultipleOf<8>]>;
// ee.vldbc.32.ip and the 32-bit QACC loads and stores: 8 bits of 4-byte
// steps. (The TRM says -256..252 for ee.vldbc.32.ip.)
def EsPie_Word32Increment
    : EsPie_Immediate<-512, 508, [EsPie_IntMultipleOf<4>]>;
// ee.vldbc.16.ip: 7 unsigned bits of 2-byte steps.
def EsPie_Half16Increment : EsPie_Immediate<0, 254, [EsPie_IntMultipleOf<2>]>;
// ee.vldbc.8.ip: 7 unsigned bits of bytes.
def EsPie_Byte8Increment : EsPie_Immediate<0, 127>;
// The multiply-accumulate loads (ee.vmulas.*.ld.ip): 6 bits of 16-byte
// steps.
def EsPie_MacLoadIncrement
    : EsPie_Immediate<-512, 496, [EsPie_IntMultipleOf<16>]>;
// Which 32-bit lane of a q register (ee.movi.32.a / .q).
def EsPie_Lane32Select : EsPie_Immediate<0, 3>;
// Which 16-bit lane (ee.vsmulas.s16.*).
def EsPie_Lane16Select : EsPie_Immediate<0, 7>;
// Which 8-bit lane (ee.vsmulas.s8.*).
def EsPie_Lane8Select : EsPie_Immediate<0, 15>;
// ee.slci.2q / ee.srci.2q: shift by (shift + 1) bytes.
def EsPie_ByteShift : EsPie_Immediate<0, 15>;

// The C++ getter of an ODS operand or result called `name`. Names in this
// section are camelCase without underscores, so this is just the name
// capitalized. (!cond below evaluates every branch, so this also sees ""
// for a literal "0"; the !if keeps !substr in range.)
class EsPie_Getter<string name> {
  string value = "get" # !toupper(!substr(name, 0, 1))
      # !substr(name, !if(!empty(name), 0, 1));
}

// The C++ that appends one element of an EsPie_InstructionOp's
// assemblyOperands to `operands`:
//   "qu"     the register of the operand or result called qu
//   "#imm"   the immediate attribute called imm
//   "0"      a constant every use of the instruction takes
class EsPie_AssemblyOperandCode<string name> {
  string value = "operands.push_back(::mlir::esppie::AssemblyOperand::"
      # !cond(!eq(!substr(name, 0, 1), "#"):
                  "ofImmediate(" # EsPie_Getter<!substr(name, 1)>.value # "Attr()));",
              !ge(!find("0123456789", !substr(name, 0, 1)), 0):
                  "ofImmediate(int64_t{" # name # "}));",
              true:
                  "ofRegister(" # EsPie_Getter<name>.value # "()));");
}

// The C++ that returns the operand `pair[1]` for the result `pair[0]`.
class EsPie_TiedOperandCode<list<string> pair> {
  string value = "if (result == " # EsPie_Getter<pair[0]>.value # "()) {\n"
      # "    return &" # EsPie_Getter<pair[1]>.value # "Mutable();\n  }";
}

// One PIE instruction.
//   ins, outs          its operands and results, special registers included
//   assemblyOperands   the operands as the assembly lists them (see
//                      EsPie_AssemblyOperandCode)
//   tied               [result, operand] pairs: the instruction writes the
//                      result in the operand's register
class EsPie_InstructionOp<string mnemonic, dag ins, dag outs,
                          list<string> assemblyOperands,
                          list<list<string>> tied = [],
                          list<Trait> traits = []>
    : EsPie_Op<mnemonic,
               // A !foldl, not !listconcat of a !foreach: llvm-tblgen
               // asserts on a !foreach over an empty `tied`.
               !foldl(!listconcat(traits,
                                  [DeclareOpInterfaceMethods<EsPie_InstructionOpInterface>]),
                      tied, accumulated, pair,
                      !listconcat(accumulated, [AllTypesMatch<pair>]))> {
  let arguments = ins;
  let results = outs;
  let assemblyFormat =
      !interleave(!foreach(i, !range(!size(ins)), "$" # !getdagname(ins, i)), " `,` ")
      # " attr-dict `:` functional-type(operands, results)";

  let extraClassDefinition = [{
    void $cppClass::getAssemblyOperands(
        ::llvm::SmallVectorImpl<::mlir::esppie::AssemblyOperand> &operands) {
      }] # !interleave(!foreach(name, assemblyOperands,
                                EsPie_AssemblyOperandCode<name>.value), "\n  ") # [{
    }

    ::mlir::OpOperand *$cppClass::getTiedOperand(::mlir::OpResult result) {
      }] # !interleave(!foreach(pair, tied, EsPie_TiedOperandCode<pair>.value), "\n  ") # [{
      return nullptr;
    }
  }];
}

// The two increment forms of a post-incrementing access, as the dag and
// assembly operand each adds.
class EsPie_IncrementForm<string formSuffix, dag formIncrement, string formAssembly,
                          string formSummary> {
  string suffix = formSuffix;
  dag increment = formIncrement;
  string assembly = formAssembly;
  string summary = formSummary;
}
// .ip: the address moves by an immediate.
class EsPie_ImmediateIncrement<Attr immediate>
    : EsPie_IncrementForm<".ip", (ins immediate:$imm), "#imm",
                          "then adds an immediate to the address">;
// .xp: the address moves by an address register.
def EsPie_RegisterIncrement
    : EsPie_IncrementForm<".xp", (ins EsPie_AddressRegister:$ad), "ad",
                          "then adds a register to the address">;

//===----------------------------------------------------------------------===//
// PIE loads and stores of q registers
//===----------------------------------------------------------------------===//

// ee.vld.128.{ip,xp}, ee.ld.128.usar.{ip,xp}: 16 bytes into qu, then moves
// the address. The address's low 4 bits are ignored.
class EsPie_VectorLoadOp<string mnemonic, EsPie_IncrementForm form,
                         dag extraOuts = (outs), string extraSummary = "">
    : EsPie_InstructionOp<mnemonic # form.suffix,
                          !con((ins EsPie_AddressRegister:$as), form.increment),
                          !con((outs EsPie_VectorRegister:$qu,
                                     EsPie_AddressRegister:$asOut), extraOuts),
                          ["qu", "as", form.assembly], [["asOut", "as"]],
                          [MemoryEffects<[MemRead]>]> {
  let summary = "load 16 bytes into a q register" # extraSummary # ", " # form.summary;
}

// ee.vld.128.ip / .xp: the aligned load.
//   %qu, %next = esppie.ee.vld.128.ip %as, 16 : (!esppie.ar) -> (!esppie.qr, !esppie.ar)
def EsPie_EeVld128IpOp
    : EsPie_VectorLoadOp<"ee.vld.128", EsPie_ImmediateIncrement<EsPie_Vector128Increment>>;
def EsPie_EeVld128XpOp : EsPie_VectorLoadOp<"ee.vld.128", EsPie_RegisterIncrement>;

// ee.ld.128.usar.ip / .xp: the first load of an unaligned stream. Also writes
// the address's low 4 bits to SAR_BYTE, for ee.src.q to shift the loaded
// blocks by.
def EsPie_EeLd128UsarIpOp
    : EsPie_VectorLoadOp<"ee.ld.128.usar",
                         EsPie_ImmediateIncrement<EsPie_Vector128Increment>,
                         (outs EsPie_ShiftAmountByteRegister:$sarByte),
                         " and its misalignment into SAR_BYTE">;
def EsPie_EeLd128UsarXpOp
    : EsPie_VectorLoadOp<"ee.ld.128.usar", EsPie_RegisterIncrement,
                         (outs EsPie_ShiftAmountByteRegister:$sarByte),
                         " and its misalignment into SAR_BYTE">;

// ee.vld.{h,l}.64.{ip,xp}: 8 bytes into the high or low half of qu; the
// other half keeps its value, so qu is read as well as written. The
// address's low 3 bits are ignored.
class EsPie_VectorHalfLoadOp<string half, EsPie_IncrementForm form>
    : EsPie_InstructionOp<"ee.vld." # half # ".64" # form.suffix,
                          !con((ins EsPie_VectorRegister:$qu,
                                    EsPie_AddressRegister:$as), form.increment),
                          (outs EsPie_VectorRegister:$quOut,
                                EsPie_AddressRegister:$asOut),
                          ["qu", "as", form.assembly],
                          [["quOut", "qu"], ["asOut", "as"]],
                          [MemoryEffects<[MemRead]>]> {
  let summary = "load 8 bytes into one half of a q register, " # form.summary;
}

foreach half = ["h", "l"] in {
  def EsPie_EeVld # !toupper(half) # 64IpOp
      : EsPie_VectorHalfLoadOp<half, EsPie_ImmediateIncrement<EsPie_Vector64Increment>>;
  def EsPie_EeVld # !toupper(half) # 64XpOp
      : EsPie_VectorHalfLoadOp<half, EsPie_RegisterIncrement>;
}

// ee.vldbc.{8,16,32}: loads one element and broadcasts it to every lane of
// qu, for multiplying a vector by a scalar. The address is aligned down to
// the element size.
class EsPie_BroadcastLoadOp<string width>
    : EsPie_InstructionOp<"ee.vldbc." # width,
                          (ins EsPie_AddressRegister:$as),
                          (outs EsPie_VectorRegister:$qu), ["qu", "as"], [],
                          [MemoryEffects<[MemRead]>]> {
  let summary = "load one " # width # "-bit element into every lane of a q register";
}
// ee.vldbc.{8,16,32}.{ip,xp}: the same, then moves the address.
class EsPie_BroadcastLoadIncrementOp<string width, EsPie_IncrementForm form>
    : EsPie_VectorLoadOp<"ee.vldbc." # width, form> {
  let summary = "load one " # width # "-bit element into every lane of a q register, "
      # form.summary;
}

// An element width and the .ip increment that goes with it.
class EsPie_ElementWidth<string elementWidth, EsPie_Immediate elementImmediate> {
  string width = elementWidth;
  EsPie_Immediate immediate = elementImmediate;
}

foreach broadcast = [EsPie_ElementWidth<"8", EsPie_Byte8Increment>,
                     EsPie_ElementWidth<"16", EsPie_Half16Increment>,
                     EsPie_ElementWidth<"32", EsPie_Word32Increment>] in {
  defvar width = broadcast.width;
  def EsPie_EeVldbc # width # Op : EsPie_BroadcastLoadOp<width>;
  def EsPie_EeVldbc # width # IpOp
      : EsPie_BroadcastLoadIncrementOp<width, EsPie_ImmediateIncrement<broadcast.immediate>>;
  def EsPie_EeVldbc # width # XpOp
      : EsPie_BroadcastLoadIncrementOp<width, EsPie_RegisterIncrement>;
}

// ee.vst.128.{ip,xp}, ee.vst.{h,l}.64.{ip,xp}: stores qv (all of it, or one
// half), then moves the address. The address is aligned down to the size
// stored.
class EsPie_VectorStoreOp<string mnemonic, string what, EsPie_IncrementForm form>
    : EsPie_InstructionOp<mnemonic # form.suffix,
                          !con((ins EsPie_VectorRegister:$qv,
                                    EsPie_AddressRegister:$as), form.increment),
                          (outs EsPie_AddressRegister:$asOut),
                          ["qv", "as", form.assembly], [["asOut", "as"]],
                          [MemoryEffects<[MemWrite]>]> {
  let summary = "store " # what # ", " # form.summary;
}

def EsPie_EeVst128IpOp
    : EsPie_VectorStoreOp<"ee.vst.128", "a q register",
                          EsPie_ImmediateIncrement<EsPie_Vector128Increment>>;
def EsPie_EeVst128XpOp
    : EsPie_VectorStoreOp<"ee.vst.128", "a q register", EsPie_RegisterIncrement>;
foreach half = ["h", "l"] in {
  def EsPie_EeVst # !toupper(half) # 64IpOp
      : EsPie_VectorStoreOp<"ee.vst." # half # ".64", "one half of a q register",
                            EsPie_ImmediateIncrement<EsPie_Vector64Increment>>;
  def EsPie_EeVst # !toupper(half) # 64XpOp
      : EsPie_VectorStoreOp<"ee.vst." # half # ".64", "one half of a q register",
                            EsPie_RegisterIncrement>;
}

//===----------------------------------------------------------------------===//
// PIE loads and stores of two floats
//===----------------------------------------------------------------------===//

// ee.ldf.64.{ip,xp}: 8 bytes into two f registers, fu0 from the lower
// address. Like ee.ldf.128 the assembly lists them high first:
//   ee.ldf.64.ip <fu1>, <fu0>, <as>, <imm>
class EsPie_LoadFloat64Op<EsPie_IncrementForm form>
    : EsPie_InstructionOp<"ee.ldf.64" # form.suffix,
                          !con((ins EsPie_AddressRegister:$as), form.increment),
                          (outs EsPie_FloatRegister:$fu0, EsPie_FloatRegister:$fu1,
                                EsPie_AddressRegister:$asOut),
                          ["fu1", "fu0", "as", form.assembly], [["asOut", "as"]],
                          [MemoryEffects<[MemRead]>]> {
  let summary = "load two floats into f registers, " # form.summary;
}
def EsPie_EeLdf64IpOp
    : EsPie_LoadFloat64Op<EsPie_ImmediateIncrement<EsPie_Vector64Increment>>;
def EsPie_EeLdf64XpOp : EsPie_LoadFloat64Op<EsPie_RegisterIncrement>;

// ee.stf.64.{ip,xp}: stores two f registers, fv0 to the lower address.
class EsPie_StoreFloat64Op<EsPie_IncrementForm form>
    : EsPie_InstructionOp<"ee.stf.64" # form.suffix,
                          !con((ins EsPie_FloatRegister:$fv0, EsPie_FloatRegister:$fv1,
                                    EsPie_AddressRegister:$as), form.increment),
                          (outs EsPie_AddressRegister:$asOut),
                          ["fv1", "fv0", "as", form.assembly], [["asOut", "as"]],
                          [MemoryEffects<[MemWrite]>]> {
  let summary = "store two floats from f registers, " # form.summary;
}
def EsPie_EeStf64IpOp
    : EsPie_StoreFloat64Op<EsPie_ImmediateIncrement<EsPie_Vector64Increment>>;
def EsPie_EeStf64XpOp : EsPie_StoreFloat64Op<EsPie_RegisterIncrement>;

//===----------------------------------------------------------------------===//
// PIE accumulator loads and stores
//===----------------------------------------------------------------------===//
//
// For starting an accumulation from saved values (a bias, a partial sum)
// and for saving one. Only the .ip forms exist.

// ee.ld.accx.ip: loads 8 bytes; ACCX takes the low 40 bits.
def EsPie_EeLdAccxIpOp
    : EsPie_InstructionOp<"ee.ld.accx.ip",
                          (ins EsPie_AddressRegister:$as, EsPie_Vector64Increment:$imm),
                          (outs EsPie_AccumulatorRegister:$accx,
                                EsPie_AddressRegister:$asOut),
                          ["as", "#imm"], [["asOut", "as"]],
                          [MemoryEffects<[MemRead]>]> {
  let summary = "load ACCX from memory, then adds an immediate to the address";
}

// ee.st.accx.ip: stores ACCX zero-extended to 8 bytes.
def EsPie_EeStAccxIpOp
    : EsPie_InstructionOp<"ee.st.accx.ip",
                          (ins EsPie_AccumulatorRegister:$accx,
                               EsPie_AddressRegister:$as, EsPie_Vector64Increment:$imm),
                          (outs EsPie_AddressRegister:$asOut),
                          ["as", "#imm"], [["asOut", "as"]],
                          [MemoryEffects<[MemWrite]>]> {
  let summary = "store ACCX to memory, then adds an immediate to the address";
}

// ee.ld.qacc_{h,l}.{h.32,l.128}.ip: loads bits 159..128 (h.32) or 127..0
// (l.128) of QACC_H or QACC_L; the rest of the register keeps its value.
class EsPie_LoadQaccPartOp<string half, Type registerType, string part,
                           EsPie_Immediate increment>
    : EsPie_InstructionOp<"ee.ld.qacc_" # half # "." # part # ".ip",
                          (ins registerType:$qacc, EsPie_AddressRegister:$as,
                               increment:$imm),
                          (outs registerType:$qaccOut, EsPie_AddressRegister:$asOut),
                          ["as", "#imm"], [["qaccOut", "qacc"], ["asOut", "as"]],
                          [MemoryEffects<[MemRead]>]> {
  let summary = "load part of QACC_" # !toupper(half)
      # " from memory, then adds an immediate to the address";
}

// ee.st.qacc_{h,l}.{h.32,l.128}.ip: stores that part.
class EsPie_StoreQaccPartOp<string half, Type registerType, string part,
                            EsPie_Immediate increment>
    : EsPie_InstructionOp<"ee.st.qacc_" # half # "." # part # ".ip",
                          (ins registerType:$qacc, EsPie_AddressRegister:$as,
                               increment:$imm),
                          (outs EsPie_AddressRegister:$asOut),
                          ["as", "#imm"], [["asOut", "as"]],
                          [MemoryEffects<[MemWrite]>]> {
  let summary = "store part of QACC_" # !toupper(half)
      # " to memory, then adds an immediate to the address";
}

// One half of QACC: its name in the mnemonics and its register type.
class EsPie_QaccHalf<string halfName, Type halfType> {
  string name = halfName;
  Type registerType = halfType;
}

foreach qacc = [EsPie_QaccHalf<"h", EsPie_QuadAccumulatorHighRegister>,
                EsPie_QaccHalf<"l", EsPie_QuadAccumulatorLowRegister>] in {
  defvar half = qacc.name;
  defvar registerType = qacc.registerType;
  def EsPie_EeLdQacc # !toupper(half) # H32IpOp
      : EsPie_LoadQaccPartOp<half, registerType, "h.32", EsPie_Word32Increment>;
  def EsPie_EeLdQacc # !toupper(half) # L128IpOp
      : EsPie_LoadQaccPartOp<half, registerType, "l.128", EsPie_Vector128Increment>;
  def EsPie_EeStQacc # !toupper(half) # H32IpOp
      : EsPie_StoreQaccPartOp<half, registerType, "h.32", EsPie_Word32Increment>;
  def EsPie_EeStQacc # !toupper(half) # L128IpOp
      : EsPie_StoreQaccPartOp<half, registerType, "l.128", EsPie_Vector128Increment>;
}

// ee.ldqa.s{8,16}.128.{ip,xp}: loads 16 bytes of signed 8- or 16-bit
// values, sign-extends each into its QACC segment (20 or 40 bits), then
// moves the address. Starts a QACC accumulation from a vector of biases.
class EsPie_LoadQaccExtendedOp<string width, EsPie_IncrementForm form>
    : EsPie_InstructionOp<"ee.ldqa.s" # width # ".128" # form.suffix,
                          !con((ins EsPie_AddressRegister:$as), form.increment),
                          (outs EsPie_QuadAccumulatorLowRegister:$qaccL,
                                EsPie_QuadAccumulatorHighRegister:$qaccH,
                                EsPie_AddressRegister:$asOut),
                          ["as", form.assembly], [["asOut", "as"]],
                          [MemoryEffects<[MemRead]>]> {
  let summary = "load " # width # "-bit values sign-extended into QACC, " # form.summary;
}

foreach width = ["8", "16"] in {
  def EsPie_EeLdqaS # width # IpOp
      : EsPie_LoadQaccExtendedOp<width, EsPie_ImmediateIncrement<EsPie_Vector128Increment>>;
  def EsPie_EeLdqaS # width # XpOp
      : EsPie_LoadQaccExtendedOp<width, EsPie_RegisterIncrement>;
}

//===----------------------------------------------------------------------===//
// PIE register moves
//===----------------------------------------------------------------------===//

// mv.qr: copies a q register.
def EsPie_MvQrOp
    : EsPie_InstructionOp<"mv.qr", (ins EsPie_VectorRegister:$qs),
                          (outs EsPie_VectorRegister:$qu), ["qu", "qs"], [], [Pure]> {
  let summary = "copy a q register";
}

// ee.movi.32.a: copies 32-bit lane `sel` of qs into an a register.
def EsPie_EeMovi32AOp
    : EsPie_InstructionOp<"ee.movi.32.a",
                          (ins EsPie_VectorRegister:$qs, EsPie_Lane32Select:$sel),
                          (outs EsPie_AddressRegister:$au), ["qs", "au", "#sel"], [],
                          [Pure]> {
  let summary = "copy one 32-bit lane of a q register into an a register";
}

// ee.movi.32.q: copies an a register into 32-bit lane `sel` of qu; the other
// lanes keep their values.
def EsPie_EeMovi32QOp
    : EsPie_InstructionOp<"ee.movi.32.q",
                          (ins EsPie_VectorRegister:$qu, EsPie_AddressRegister:$as,
                               EsPie_Lane32Select:$sel),
                          (outs EsPie_VectorRegister:$quOut), ["qu", "as", "#sel"],
                          [["quOut", "qu"]], [Pure]> {
  let summary = "copy an a register into one 32-bit lane of a q register";
}

// ee.zero.q: zeroes a q register.
def EsPie_EeZeroQOp
    : EsPie_InstructionOp<"ee.zero.q", (ins), (outs EsPie_VectorRegister:$qa), ["qa"],
                          [], [Pure]> {
  let summary = "zero a q register";
}

// ee.zero.accx, ee.zero.qacc: start an accumulation from 0. Like every op
// that writes a special register, they aren't Pure: CSE merging two of them
// would leave one ACCX value feeding two accumulations, which the single
// ACCX register can't hold.
def EsPie_EeZeroAccxOp
    : EsPie_InstructionOp<"ee.zero.accx", (ins),
                          (outs EsPie_AccumulatorRegister:$accx), []> {
  let summary = "zero ACCX";
}
def EsPie_EeZeroQaccOp
    : EsPie_InstructionOp<"ee.zero.qacc", (ins),
                          (outs EsPie_QuadAccumulatorLowRegister:$qaccL,
                                EsPie_QuadAccumulatorHighRegister:$qaccH), []> {
  let summary = "zero QACC_L and QACC_H";
}

// ee.mov.s{8,16}.qacc: sign-extends each 8- or 16-bit lane of qs into its
// QACC segment.
foreach width = ["8", "16"] in
  def EsPie_EeMovS # width # QaccOp
      : EsPie_InstructionOp<"ee.mov.s" # width # ".qacc", (ins EsPie_VectorRegister:$qs),
                            (outs EsPie_QuadAccumulatorLowRegister:$qaccL,
                                  EsPie_QuadAccumulatorHighRegister:$qaccH), ["qs"]> {
    let summary = "copy " # width # "-bit lanes sign-extended into QACC";
  }

// ee.vzip.{8,16,32}: interleaves the lanes of qs0 and qs1 (qs0's low half
// with qs1's low half into qs0, the high halves into qs1).
// ee.vunzip.{8,16,32}: the inverse: even lanes into qs0, odd into qs1.
// Both rewrite both registers in place.
foreach zip = [["vzip", "Vzip", "interleave"], ["vunzip", "Vunzip", "de-interleave"]] in
  foreach width = ["8", "16", "32"] in
    def EsPie_Ee # zip[1] # width # Op
        : EsPie_InstructionOp<"ee." # zip[0] # "." # width,
                              (ins EsPie_VectorRegister:$qs0, EsPie_VectorRegister:$qs1),
                              (outs EsPie_VectorRegister:$qs0Out,
                                    EsPie_VectorRegister:$qs1Out),
                              ["qs0", "qs1"], [["qs0Out", "qs0"], ["qs1Out", "qs1"]],
                              [Pure]> {
      let summary = zip[2] # " the " # width # "-bit lanes of two q registers";
    }

// The special-register moves (RSR/WSR for SAR, RUR/WUR for the PIE
// registers; TRM 1.6.10). SAR sets the shift of ee.vmul.* and ee.vsl.32 /
// ee.vsr.32; reading ACCX is how a dot product's result reaches an a
// register.
//   wsr.sar <as>, rsr.sar <au>, rur.accx_0 <au>, ...
def EsPie_WsrSarOp
    : EsPie_InstructionOp<"wsr.sar", (ins EsPie_AddressRegister:$as),
                          (outs EsPie_ShiftAmountRegister:$sar), ["as"]> {
  let summary = "set SAR from an a register";
}
def EsPie_RsrSarOp
    : EsPie_InstructionOp<"rsr.sar", (ins EsPie_ShiftAmountRegister:$sar),
                          (outs EsPie_AddressRegister:$au), ["au"], [], [Pure]> {
  let summary = "read SAR into an a register";
}
def EsPie_WurSarByteOp
    : EsPie_InstructionOp<"wur.sar_byte", (ins EsPie_AddressRegister:$as),
                          (outs EsPie_ShiftAmountByteRegister:$sarByte), ["as"]> {
  let summary = "set SAR_BYTE from an a register";
}
def EsPie_RurSarByteOp
    : EsPie_InstructionOp<"rur.sar_byte", (ins EsPie_ShiftAmountByteRegister:$sarByte),
                          (outs EsPie_AddressRegister:$au), ["au"], [], [Pure]> {
  let summary = "read SAR_BYTE into an a register";
}
// rur.accx_0 reads ACCX's low 32 bits, rur.accx_1 its high 8 (zero-extended).
// wur.accx_0 / _1 write those parts; the rest of ACCX keeps its value.
foreach part = ["0", "1"] in {
  def EsPie_RurAccx # part # Op
      : EsPie_InstructionOp<"rur.accx_" # part, (ins EsPie_AccumulatorRegister:$accx),
                            (outs EsPie_AddressRegister:$au), ["au"], [], [Pure]> {
    let summary = "read part " # part # " of ACCX into an a register";
  }
  def EsPie_WurAccx # part # Op
      : EsPie_InstructionOp<"wur.accx_" # part,
                            (ins EsPie_AccumulatorRegister:$accx, EsPie_AddressRegister:$as),
                            (outs EsPie_AccumulatorRegister:$accxOut), ["as"],
                            [["accxOut", "accx"]]> {
    let summary = "write part " # part # " of ACCX from an a register";
  }
}

//===----------------------------------------------------------------------===//
// PIE lane-wise arithmetic, comparison and logic
//===----------------------------------------------------------------------===//

// A lane-wise op on two q registers into a third, called resultName:
//   <mnemonic> <resultName>, qx, qy
// `extraIns` are implicit special-register inputs (SAR for ee.vmul.*).
class EsPie_VectorBinaryOp<string mnemonic, string resultName, string summaryText,
                           dag extraIns = (ins)>
    : EsPie_InstructionOp<mnemonic,
                          !con(extraIns, (ins EsPie_VectorRegister:$qx,
                                              EsPie_VectorRegister:$qy)),
                          !dag(outs, [EsPie_VectorRegister], [resultName]),
                          [resultName, "qx", "qy"], [], [Pure]> {
  let summary = summaryText;
}

// <mnemonic>.ld.incp <qu>, <as>, <result>, qx, qy: the op, plus a 16-byte
// load into qu, then adds 16 to the address. Overlaps the next load with
// this op's arithmetic.
class EsPie_VectorBinaryLoadOp<string mnemonic, string resultName, string summaryText,
                                dag extraIns = (ins)>
    : EsPie_InstructionOp<mnemonic # ".ld.incp",
                          !con(extraIns, (ins EsPie_AddressRegister:$as,
                                              EsPie_VectorRegister:$qx,
                                              EsPie_VectorRegister:$qy)),
                          !con((outs EsPie_VectorRegister:$qu, EsPie_AddressRegister:$asOut),
                               !dag(outs, [EsPie_VectorRegister], [resultName])),
                          ["qu", "as", resultName, "qx", "qy"], [["asOut", "as"]],
                          [MemoryEffects<[MemRead]>]> {
  let summary = summaryText # ", and load 16 bytes, then adds 16 to the address";
}

// <mnemonic>.st.incp <qv>, <as>, <result>, qx, qy: the op, plus a 16-byte
// store of qv (typically the previous result), then adds 16 to the address.
class EsPie_VectorBinaryStoreOp<string mnemonic, string resultName, string summaryText,
                                 dag extraIns = (ins)>
    : EsPie_InstructionOp<mnemonic # ".st.incp",
                          !con(extraIns, (ins EsPie_VectorRegister:$qv,
                                              EsPie_AddressRegister:$as,
                                              EsPie_VectorRegister:$qx,
                                              EsPie_VectorRegister:$qy)),
                          !con((outs EsPie_AddressRegister:$asOut),
                               !dag(outs, [EsPie_VectorRegister], [resultName])),
                          ["qv", "as", resultName, "qx", "qy"], [["asOut", "as"]],
                          [MemoryEffects<[MemWrite]>]> {
  let summary = summaryText # ", and store 16 bytes, then adds 16 to the address";
}

// ee.vadds / ee.vsubs .s{8,16,32}: saturating add / subtract (qx - qy).
// ee.vmax / ee.vmin .s{8,16,32}: lane-wise maximum / minimum.
// Each with its .ld.incp and .st.incp forms.
foreach arithmetic = [["vadds", "Vadds", "saturating add of"],
                      ["vsubs", "Vsubs", "saturating subtract of"],
                      ["vmax", "Vmax", "lane-wise maximum of"],
                      ["vmin", "Vmin", "lane-wise minimum of"]] in
  foreach width = ["8", "16", "32"] in {
    defvar mnemonic = "ee." # arithmetic[0] # ".s" # width;
    defvar summaryText = arithmetic[2] # " signed " # width # "-bit lanes";
    def EsPie_Ee # arithmetic[1] # S # width # Op
        : EsPie_VectorBinaryOp<mnemonic, "qa", summaryText>;
    def EsPie_Ee # arithmetic[1] # S # width # LdIncpOp
        : EsPie_VectorBinaryLoadOp<mnemonic, "qa", summaryText>;
    def EsPie_Ee # arithmetic[1] # S # width # StIncpOp
        : EsPie_VectorBinaryStoreOp<mnemonic, "qa", summaryText>;
  }

// ee.vmul.s{8,16}: lane-wise signed multiply; each double-width product is
// shifted right by SAR and its low half kept. Reads SAR.
foreach width = ["8", "16"] in {
  defvar mnemonic = "ee.vmul.s" # width;
  defvar summaryText = "multiply signed " # width # "-bit lanes, shift right by SAR";
  def EsPie_EeVmulS # width # Op
      : EsPie_VectorBinaryOp<mnemonic, "qz", summaryText,
                             (ins EsPie_ShiftAmountRegister:$sar)>;
  def EsPie_EeVmulS # width # LdIncpOp
      : EsPie_VectorBinaryLoadOp<mnemonic, "qz", summaryText,
                                 (ins EsPie_ShiftAmountRegister:$sar)>;
  def EsPie_EeVmulS # width # StIncpOp
      : EsPie_VectorBinaryStoreOp<mnemonic, "qz", summaryText,
                                  (ins EsPie_ShiftAmountRegister:$sar)>;
}

// ee.vcmp.{eq,lt,gt}.s{8,16,32}: each lane all ones where the comparison of
// qx with qy holds, else 0. A mask for ee.andq / ee.orq selects.
foreach comparison = [["eq", "Eq", "equal"], ["lt", "Lt", "less than"],
                      ["gt", "Gt", "greater than"]] in
  foreach width = ["8", "16", "32"] in
    def EsPie_EeVcmp # comparison[1] # S # width # Op
        : EsPie_VectorBinaryOp<"ee.vcmp." # comparison[0] # ".s" # width, "qa",
                               "lane mask where signed " # width # "-bit lanes are "
                               # comparison[2]>;

// ee.andq / ee.orq / ee.xorq: bitwise logic on all 128 bits.
foreach logic = [["andq", "Andq", "and"], ["orq", "Orq", "or"], ["xorq", "Xorq", "xor"]] in
  def EsPie_Ee # logic[1] # Op
      : EsPie_VectorBinaryOp<"ee." # logic[0], "qa",
                             "bitwise " # logic[2] # " of two q registers">;

// ee.notq: bitwise not.
def EsPie_EeNotqOp
    : EsPie_InstructionOp<"ee.notq", (ins EsPie_VectorRegister:$qx),
                          (outs EsPie_VectorRegister:$qa), ["qa", "qx"], [],
                          [Pure]> {
  let summary = "bitwise not of a q register";
}

// ee.vrelu.s{8,16}: lanes of qs that are <= 0 become (lane * ax) >> ay
// (a leaky ReLU with one slope); the rest are unchanged. In place.
// ee.vprelu.s{8,16}: the same with a per-lane slope from qy, into qz.
foreach width = ["8", "16"] in {
  def EsPie_EeVreluS # width # Op
      : EsPie_InstructionOp<"ee.vrelu.s" # width,
                            (ins EsPie_VectorRegister:$qs, EsPie_AddressRegister:$ax,
                                 EsPie_AddressRegister:$ay),
                            (outs EsPie_VectorRegister:$qsOut), ["qs", "ax", "ay"],
                            [["qsOut", "qs"]], [Pure]> {
    let summary = "leaky ReLU of signed " # width # "-bit lanes, one slope";
  }
  def EsPie_EeVpreluS # width # Op
      : EsPie_InstructionOp<"ee.vprelu.s" # width,
                            (ins EsPie_VectorRegister:$qx, EsPie_VectorRegister:$qy,
                                 EsPie_AddressRegister:$ay),
                            (outs EsPie_VectorRegister:$qz), ["qz", "qx", "qy", "ay"], [],
                            [Pure]> {
    let summary = "leaky ReLU of signed " # width # "-bit lanes, a slope per lane";
  }
}

//===----------------------------------------------------------------------===//
// PIE multiply-accumulate
//===----------------------------------------------------------------------===//
//
// Into ACCX (40 bits): the sum of all lane products of qx and qy is added,
// saturating. A dot product, 16 (8-bit) or 8 (16-bit) terms per instruction.
// Into QACC (QACC_L and QACC_H, 16 x 20 or 8 x 40 bits): each lane product
// is added to its own segment, saturating. 16 or 8 dot products side by side.
//
// The .ld.ip / .ld.xp forms also load the next 16 bytes into qu, then move
// the address; .ldbc.incp loads one element, broadcast to every lane, then
// adds the element size.

// The accumulator operands and results of each kind.
class EsPie_Accumulators<dag accumulatorIns, dag accumulatorOuts,
                         list<list<string>> accumulatorTies> {
  dag ins = accumulatorIns;
  dag outs = accumulatorOuts;
  list<list<string>> tied = accumulatorTies;
}
def EsPie_AccxAccumulator
    : EsPie_Accumulators<(ins EsPie_AccumulatorRegister:$accx),
                         (outs EsPie_AccumulatorRegister:$accxOut),
                         [["accxOut", "accx"]]>;
def EsPie_QaccAccumulator
    : EsPie_Accumulators<(ins EsPie_QuadAccumulatorLowRegister:$qaccL,
                              EsPie_QuadAccumulatorHighRegister:$qaccH),
                         (outs EsPie_QuadAccumulatorLowRegister:$qaccLOut,
                               EsPie_QuadAccumulatorHighRegister:$qaccHOut),
                         [["qaccLOut", "qaccL"], ["qaccHOut", "qaccH"]]>;

// ee.vmulas.s{8,16}.{accx,qacc}: <mnemonic> qx, qy
class EsPie_MultiplyAccumulateOp<string mnemonic, EsPie_Accumulators accumulators,
                                 string summaryText>
    : EsPie_InstructionOp<mnemonic,
                          !con(accumulators.ins, (ins EsPie_VectorRegister:$qx,
                                                      EsPie_VectorRegister:$qy)),
                          accumulators.outs, ["qx", "qy"], accumulators.tied> {
  let summary = summaryText;
}

// .ld.ip / .ld.xp: <mnemonic> qu, as, <imm or ad>, qx, qy
class EsPie_MultiplyAccumulateLoadOp<string mnemonic, EsPie_Accumulators accumulators,
                                     EsPie_IncrementForm form, string summaryText>
    : EsPie_InstructionOp<mnemonic # ".ld" # form.suffix,
                          !con(accumulators.ins, (ins EsPie_AddressRegister:$as),
                               form.increment,
                               (ins EsPie_VectorRegister:$qx, EsPie_VectorRegister:$qy)),
                          !con((outs EsPie_VectorRegister:$qu, EsPie_AddressRegister:$asOut),
                               accumulators.outs),
                          ["qu", "as", form.assembly, "qx", "qy"],
                          !listconcat([["asOut", "as"]], accumulators.tied),
                          [MemoryEffects<[MemRead]>]> {
  let summary = summaryText # ", and load 16 bytes, " # form.summary;
}

// .ldbc.incp (QACC only): <mnemonic> qu, as, qx, qy
class EsPie_MultiplyAccumulateBroadcastOp<string mnemonic, string width,
                                          string summaryText>
    : EsPie_InstructionOp<mnemonic # ".ldbc.incp",
                          !con(EsPie_QaccAccumulator.ins,
                               (ins EsPie_AddressRegister:$as, EsPie_VectorRegister:$qx,
                                    EsPie_VectorRegister:$qy)),
                          !con((outs EsPie_VectorRegister:$qu, EsPie_AddressRegister:$asOut),
                               EsPie_QaccAccumulator.outs),
                          ["qu", "as", "qx", "qy"],
                          !listconcat([["asOut", "as"]], EsPie_QaccAccumulator.tied),
                          [MemoryEffects<[MemRead]>]> {
  let summary = summaryText # ", and broadcast-load one " # width
      # "-bit element, then moves the address past it";
}

foreach width = ["8", "16"] in {
  defvar accxMnemonic = "ee.vmulas.s" # width # ".accx";
  defvar accxSummary = "add the sum of signed " # width # "-bit lane products to ACCX";
  def EsPie_EeVmulasS # width # AccxOp
      : EsPie_MultiplyAccumulateOp<accxMnemonic, EsPie_AccxAccumulator, accxSummary>;
  def EsPie_EeVmulasS # width # AccxLdIpOp
      : EsPie_MultiplyAccumulateLoadOp<accxMnemonic, EsPie_AccxAccumulator,
                                       EsPie_ImmediateIncrement<EsPie_MacLoadIncrement>,
                                       accxSummary>;
  def EsPie_EeVmulasS # width # AccxLdXpOp
      : EsPie_MultiplyAccumulateLoadOp<accxMnemonic, EsPie_AccxAccumulator,
                                       EsPie_RegisterIncrement, accxSummary>;

  defvar qaccMnemonic = "ee.vmulas.s" # width # ".qacc";
  defvar qaccSummary = "add each signed " # width # "-bit lane product to its QACC segment";
  def EsPie_EeVmulasS # width # QaccOp
      : EsPie_MultiplyAccumulateOp<qaccMnemonic, EsPie_QaccAccumulator, qaccSummary>;
  def EsPie_EeVmulasS # width # QaccLdIpOp
      : EsPie_MultiplyAccumulateLoadOp<qaccMnemonic, EsPie_QaccAccumulator,
                                       EsPie_ImmediateIncrement<EsPie_MacLoadIncrement>,
                                       qaccSummary>;
  def EsPie_EeVmulasS # width # QaccLdXpOp
      : EsPie_MultiplyAccumulateLoadOp<qaccMnemonic, EsPie_QaccAccumulator,
                                       EsPie_RegisterIncrement, qaccSummary>;
  def EsPie_EeVmulasS # width # QaccLdbcIncpOp
      : EsPie_MultiplyAccumulateBroadcastOp<qaccMnemonic, width, qaccSummary>;
}

// ee.vsmulas.s{8,16}.qacc: each lane of qx times lane `sel` of qy, added to
// its QACC segment: a vector times a scalar held in a q register.
//   ee.vsmulas.s8.qacc qx, qy, sel
//   ee.vsmulas.s8.qacc.ld.incp qu, as, qx, qy, sel
foreach scalar = [EsPie_ElementWidth<"8", EsPie_Lane8Select>,
                  EsPie_ElementWidth<"16", EsPie_Lane16Select>] in {
  defvar width = scalar.width;
  defvar select = scalar.immediate;
  defvar summaryText = "add signed " # width
      # "-bit lanes times one lane to their QACC segments";
  def EsPie_EeVsmulasS # width # QaccOp
      : EsPie_InstructionOp<"ee.vsmulas.s" # width # ".qacc",
                            !con(EsPie_QaccAccumulator.ins,
                                 (ins EsPie_VectorRegister:$qx, EsPie_VectorRegister:$qy,
                                      select:$sel)),
                            EsPie_QaccAccumulator.outs, ["qx", "qy", "#sel"],
                            EsPie_QaccAccumulator.tied> {
    let summary = summaryText;
  }
  def EsPie_EeVsmulasS # width # QaccLdIncpOp
      : EsPie_InstructionOp<"ee.vsmulas.s" # width # ".qacc.ld.incp",
                            !con(EsPie_QaccAccumulator.ins,
                                 (ins EsPie_AddressRegister:$as, EsPie_VectorRegister:$qx,
                                      EsPie_VectorRegister:$qy, select:$sel)),
                            !con((outs EsPie_VectorRegister:$qu,
                                       EsPie_AddressRegister:$asOut),
                                 EsPie_QaccAccumulator.outs),
                            ["qu", "as", "qx", "qy", "#sel"],
                            !listconcat([["asOut", "as"]], EsPie_QaccAccumulator.tied),
                            [MemoryEffects<[MemRead]>]> {
    let summary = summaryText # ", and load 16 bytes, then adds 16 to the address";
  }
}

// ee.srcmb.s{8,16}.qacc: shifts every QACC segment right by as[4:0] (8-bit)
// or as[5:0] (16-bit), keeps the shifted values in QACC, and writes them
// saturated to 8 or 16 bits into qu. How a QACC accumulation becomes a
// vector of results.
//   ee.srcmb.s8.qacc qu, as, 0
// The trailing operand is 0 in the TRM; the assembler also takes 1, which
// encodes a different bit the TRM doesn't describe for the S3.
foreach width = ["8", "16"] in
  def EsPie_EeSrcmbS # width # QaccOp
      : EsPie_InstructionOp<"ee.srcmb.s" # width # ".qacc",
                            !con(EsPie_QaccAccumulator.ins, (ins EsPie_AddressRegister:$as)),
                            !con((outs EsPie_VectorRegister:$qu), EsPie_QaccAccumulator.outs),
                            ["qu", "as", "0"], EsPie_QaccAccumulator.tied> {
    let summary = "shift QACC right and saturate it to " # width # "-bit lanes";
  }

// ee.srs.accx: shifts ACCX right by as[5:0], keeps the shifted value in
// ACCX, and writes it saturated to 32 bits into au.
//   ee.srs.accx au, as, 0
def EsPie_EeSrsAccxOp
    : EsPie_InstructionOp<"ee.srs.accx",
                          (ins EsPie_AccumulatorRegister:$accx, EsPie_AddressRegister:$as),
                          (outs EsPie_AddressRegister:$au,
                                EsPie_AccumulatorRegister:$accxOut),
                          ["au", "as", "0"], [["accxOut", "accx"]]> {
  let summary = "shift ACCX right and saturate it to 32 bits";
}

//===----------------------------------------------------------------------===//
// PIE shifts and unaligned access
//===----------------------------------------------------------------------===//

// ee.vsl.32 / ee.vsr.32: shifts each 32-bit lane of qs left / right
// (arithmetic) by SAR.
foreach shift = [["vsl", "Vsl", "left"], ["vsr", "Vsr", "right (arithmetic)"]] in
  def EsPie_Ee # shift[1] # 32Op
      : EsPie_InstructionOp<"ee." # shift[0] # ".32",
                            (ins EsPie_ShiftAmountRegister:$sar, EsPie_VectorRegister:$qs),
                            (outs EsPie_VectorRegister:$qa), ["qa", "qs"], [], [Pure]> {
    let summary = "shift 32-bit lanes " # shift[2] # " by SAR";
  }

// ee.src.q: the 16 bytes at SAR_BYTE bytes into the 32 formed by qs0 (low)
// and qs1 (high): from two aligned loads, the unaligned block between them.
def EsPie_EeSrcQOp
    : EsPie_InstructionOp<"ee.src.q",
                          (ins EsPie_ShiftAmountByteRegister:$sarByte,
                               EsPie_VectorRegister:$qs0, EsPie_VectorRegister:$qs1),
                          (outs EsPie_VectorRegister:$qa), ["qa", "qs0", "qs1"], [],
                          [Pure]> {
  let summary = "extract an unaligned 16-byte block from two q registers";
}

// ee.src.q.qup: the same, and moves qs1 into qs0, ready for the next block.
def EsPie_EeSrcQQupOp
    : EsPie_InstructionOp<"ee.src.q.qup",
                          (ins EsPie_ShiftAmountByteRegister:$sarByte,
                               EsPie_VectorRegister:$qs0, EsPie_VectorRegister:$qs1),
                          (outs EsPie_VectorRegister:$qa, EsPie_VectorRegister:$qs0Out),
                          ["qa", "qs0", "qs1"], [["qs0Out", "qs0"]], [Pure]> {
  let summary = "extract an unaligned 16-byte block, and move the high block down";
}

// ee.src.q.ld.{ip,xp}: extracts the unaligned block into qs0 and loads the
// next 16 bytes into qu, then moves the address. The loop body of an
// unaligned stream.
//   ee.src.q.ld.ip qu, as, imm, qs0, qs1
class EsPie_SrcQLoadOp<EsPie_IncrementForm form>
    : EsPie_InstructionOp<"ee.src.q.ld" # form.suffix,
                          !con((ins EsPie_ShiftAmountByteRegister:$sarByte,
                                    EsPie_AddressRegister:$as), form.increment,
                               (ins EsPie_VectorRegister:$qs0, EsPie_VectorRegister:$qs1)),
                          (outs EsPie_VectorRegister:$qu, EsPie_AddressRegister:$asOut,
                                EsPie_VectorRegister:$qs0Out),
                          ["qu", "as", form.assembly, "qs0", "qs1"],
                          [["asOut", "as"], ["qs0Out", "qs0"]],
                          [MemoryEffects<[MemRead]>]> {
  let summary = "extract an unaligned 16-byte block into qs0, and load 16 bytes, "
      # form.summary;
}
def EsPie_EeSrcQLdIpOp
    : EsPie_SrcQLoadOp<EsPie_ImmediateIncrement<EsPie_Vector128Increment>>;
def EsPie_EeSrcQLdXpOp : EsPie_SrcQLoadOp<EsPie_RegisterIncrement>;

// ee.slci.2q / ee.srci.2q: shifts the 32 bytes formed by qs0 (low) and qs1
// (high) left / right by shift + 1 bytes, filling with zeros, in place.
//   ee.slci.2q qs1, qs0, shift
foreach shift = [["slci", "Slci", "left"], ["srci", "Srci", "right"]] in
  def EsPie_Ee # shift[1] # 2qOp
      : EsPie_InstructionOp<"ee." # shift[0] # ".2q",
                            (ins EsPie_VectorRegister:$qs1, EsPie_VectorRegister:$qs0,
                                 EsPie_ByteShift:$shift),
                            (outs EsPie_VectorRegister:$qs1Out,
                                  EsPie_VectorRegister:$qs0Out),
                            ["qs1", "qs0", "#shift"],
                            [["qs1Out", "qs1"], ["qs0Out", "qs0"]], [Pure]> {
      let summary = "shift two q registers " # shift[2] # " together by whole bytes";
    }

//===----------------------------------------------------------------------===//
// Scalar floating point
//===----------------------------------------------------------------------===//
//
// The FPU's one-float instructions beyond madd.s and wfr, for kernels that
// work element by element rather than in lanes, such as the SiLU
// (lib/Kernels/Silu.cpp): loads and stores of one float, arithmetic,
// conversions, conditional moves, and the steps of the divide.
//
// The S3's FPU has no divide instruction. libgcc's __divsf3, and the ROM's
// copy of it (0x40056124), run a fixed sequence of div0.s, nexp01.s,
// maddn.s, mkdadj.s, addexp.s, addexpm.s and divn.s that ends in the
// correctly rounded quotient, and a kernel can run that sequence inline.
// The steps are listed here as the sequence uses them; nothing else needs
// them on their own.

// trunc.s / float.s: convert through fs * 2^scale.
def EsPie_FloatScale : EsPie_Immediate<0, 15>;
// const.s: an entry of the FPU's constant table (0 is 0.0, 1 is 1.0).
def EsPie_FloatConstantIndex : EsPie_Immediate<0, 15>;

// lsi: loads the float at as + offset.
//   %x = esppie.lsi %as, 0 : (!esppie.ar) -> !esppie.fr
def EsPie_LsiOp
    : EsPie_InstructionOp<"lsi", (ins EsPie_AddressRegister:$as, EsPie_L32iOffset:$offset),
                          (outs EsPie_FloatRegister:$ft), ["ft", "as", "#offset"], [],
                          [MemoryEffects<[MemRead]>]> {
  let summary = "load one float from base + offset";
}

// ssi: stores a float to as + offset.
//   esppie.ssi %ft, %as, 0 : (!esppie.fr, !esppie.ar) -> ()
def EsPie_SsiOp
    : EsPie_InstructionOp<"ssi",
                          (ins EsPie_FloatRegister:$ft, EsPie_AddressRegister:$as,
                               EsPie_L32iOffset:$offset),
                          (outs), ["ft", "as", "#offset"], [], [MemoryEffects<[MemWrite]>]> {
  let summary = "store one float to base + offset";
}

// mul.s, add.s, sub.s: fr = fs op ft, rounded.
foreach arithmetic = [["mul.s", "MulS", "multiply"], ["add.s", "AddS", "add"],
                      ["sub.s", "SubS", "subtract"]] in
  def EsPie_ # arithmetic[1] # Op
      : EsPie_InstructionOp<arithmetic[0],
                            (ins EsPie_FloatRegister:$fs, EsPie_FloatRegister:$ft),
                            (outs EsPie_FloatRegister:$fr), ["fr", "fs", "ft"], [], [Pure]> {
      let summary = "float " # arithmetic[2];
    }

// mov.s, neg.s, and the divide's div0.s (its first approximation of
// 1 / fs) and nexp01.s: fr from fs alone.
foreach unary = [["mov.s", "MovS", "copy an f register"],
                 ["neg.s", "NegS", "float negate"],
                 ["div0.s", "Div0S", "divide step: the first approximation of 1 / fs"],
                 ["nexp01.s", "Nexp01S", "divide step: fs prepared for the Newton steps"]] in
  def EsPie_ # unary[1] # Op
      : EsPie_InstructionOp<unary[0], (ins EsPie_FloatRegister:$fs),
                            (outs EsPie_FloatRegister:$fr), ["fr", "fs"], [], [Pure]> {
      let summary = unary[2];
    }

// The divide's steps that update fr in place: maddn.s and divn.s
// (fr, fs, ft), mkdadj.s, addexp.s and addexpm.s (fr, fs).
foreach step = [["maddn.s", "MaddnS", "divide step: Newton multiply-add into fr"],
                ["divn.s", "DivnS", "divide step: the final, rounded quotient"]] in
  def EsPie_ # step[1] # Op
      : EsPie_InstructionOp<step[0],
                            (ins EsPie_FloatRegister:$fr, EsPie_FloatRegister:$fs,
                                 EsPie_FloatRegister:$ft),
                            (outs EsPie_FloatRegister:$frOut), ["fr", "fs", "ft"],
                            [["frOut", "fr"]], [Pure]> {
      let summary = step[2];
    }
foreach step = [["mkdadj.s", "MkdadjS", "divide step: the quotient's exponent adjustment"],
                ["addexp.s", "AddexpS", "divide step: apply the exponent adjustment"],
                ["addexpm.s", "AddexpmS", "divide step: apply the exponent adjustment"]] in
  def EsPie_ # step[1] # Op
      : EsPie_InstructionOp<step[0],
                            (ins EsPie_FloatRegister:$fr, EsPie_FloatRegister:$fs),
                            (outs EsPie_FloatRegister:$frOut), ["fr", "fs"],
                            [["frOut", "fr"]], [Pure]> {
      let summary = step[2];
    }

// const.s: an FPU table constant, such as 1.0, with no a register.
//   %one = esppie.const.s 1 : () -> !esppie.fr
def EsPie_ConstSOp
    : EsPie_InstructionOp<"const.s", (ins EsPie_FloatConstantIndex:$value),
                          (outs EsPie_FloatRegister:$fr), ["fr", "#value"], [], [Pure]> {
  let summary = "load a constant from the FPU's table";
}

// trunc.s: ar = (int)(fs * 2^scale), rounded toward zero.
def EsPie_TruncSOp
    : EsPie_InstructionOp<"trunc.s", (ins EsPie_FloatRegister:$fs, EsPie_FloatScale:$scale),
                          (outs EsPie_AddressRegister:$ar), ["ar", "fs", "#scale"], [],
                          [Pure]> {
  let summary = "convert a float to an integer, rounding toward zero";
}

// float.s: fr = (float)as / 2^scale.
def EsPie_FloatSOp
    : EsPie_InstructionOp<"float.s", (ins EsPie_AddressRegister:$as, EsPie_FloatScale:$scale),
                          (outs EsPie_FloatRegister:$fr), ["fr", "as", "#scale"], [], [Pure]> {
  let summary = "convert a signed integer to a float";
}

// movgez.s: fr = fs if at >= 0, else fr unchanged. A select with no
// branch, on an a register's sign.
def EsPie_MovgezSOp
    : EsPie_InstructionOp<"movgez.s",
                          (ins EsPie_FloatRegister:$fr, EsPie_FloatRegister:$fs,
                               EsPie_AddressRegister:$at),
                          (outs EsPie_FloatRegister:$frOut), ["fr", "fs", "at"],
                          [["frOut", "fr"]], [Pure]> {
  let summary = "copy fs into fr if an a register is not negative";
}

// and, min, sub: ar = as op at on a registers (min compares signed).
foreach integer = [["and", "And", "bitwise and"], ["min", "Min", "signed minimum"],
                   ["sub", "Sub", "32-bit subtract"]] in
  def EsPie_ # integer[1] # Op
      : EsPie_InstructionOp<integer[0],
                            (ins EsPie_AddressRegister:$as, EsPie_AddressRegister:$at),
                            (outs EsPie_AddressRegister:$ar), ["ar", "as", "at"], [], [Pure]> {
      let summary = integer[2];
    }

// movltz: ar = as if at < 0, else ar unchanged. The a register select.
def EsPie_MovltzOp
    : EsPie_InstructionOp<"movltz",
                          (ins EsPie_AddressRegister:$ar, EsPie_AddressRegister:$as,
                               EsPie_AddressRegister:$at),
                          (outs EsPie_AddressRegister:$arOut), ["ar", "as", "at"],
                          [["arOut", "ar"]], [Pure]> {
  let summary = "copy as into ar if at is negative";
}

//===----------------------------------------------------------------------===//
// Loops
//===----------------------------------------------------------------------===//
//
// The loops are the only ops that aren't one instruction: each prints its
// body between a loop instruction or label and the end of the loop.
// `iter_args` are the values carried from one iteration to the next. Each
// iter_arg's initial value, body argument, yielded value and result have
// the same type, and so share one register once registers are assigned.

// A loop over a single block. `leadingArguments` are the operands that come
// before the iter_args' initial values: loopnez's count, and none for
// bnez_loop. In the IR they're written before `iter_args`, with their types:
//
//   esppie.<loop> [%leading, ... : types] [iter_args(%x = %init, ...) -> (types)] {
//     ...
//     esppie.yield ...
//   } [attr-dict]
//
// Default definitions of parse(), print() and verifyRegions(), shared by
// both loops. They call parseLoop, printLoop and verifyLoopRegion in
// EsPieDialect.cpp. A def replaces any of them by setting the field, as
// both loops do below for verifyRegions(). `$cppClass` becomes the C++
// class name (LoopnezOp, BnezLoopOp).
class EsPie_LoopOp<string mnemonic, dag leadingArguments>
    : EsPie_Op<mnemonic, [RecursiveMemoryEffects, SingleBlock]> {
  let arguments = !con(leadingArguments,
                       (ins Variadic<EsPie_AnyRegister>:$initial_values));
  let results = (outs Variadic<EsPie_AnyRegister>:$results);
  let regions = (region SizedRegion<1>:$region);
  // Declares parse() and print().
  let hasCustomAssemblyFormat = 1;
  // Declares verifyRegions(), which runs after the body's ops are verified.
  let hasRegionVerifier = 1;

  code parseDefinition = [{
    ::mlir::ParseResult $cppClass::parse(::mlir::OpAsmParser &parser,
                                         ::mlir::OperationState &result) {
      return parseLoop(parser, result);
    }
  }];
  code printDefinition = [{
    void $cppClass::print(::mlir::OpAsmPrinter &printer) {
      printLoop(printer, getOperation(), getInitialValues());
    }
  }];
  // Checks that the iter_args' initial values, body arguments, yielded
  // values and results line up.
  code verifyRegionsDefinition = [{
    ::llvm::LogicalResult $cppClass::verifyRegions() {
      return verifyLoopRegion(getOperation(), getInitialValues());
    }
  }];
  let extraClassDefinition = parseDefinition # printDefinition
      # verifyRegionsDefinition;
}

// loopnez: for the innermost loop. It has no per-iteration cost, which pays
// off for a short body run many times, but it can't contain another loop.
// The description below shows the IR.
def EsPie_LoopnezOp
    : EsPie_LoopOp<"loopnez", (ins EsPie_AddressRegister:$count)> {
  let summary = "zero-overhead loop, skipped when the count is 0";
  let description = [{
    Runs the body `count` times using the hardware loop registers (LBEG,
    LEND, LCOUNT), with no branch per iteration:

          loopnez <count>, 1f
          <body>
      1:

    `count` is read once, at the start; its register is free inside the
    body. The S3 has one set of loop registers, so the body can't contain
    another loop (or any branch). It also has to fit in 256 bytes, which
    the assembler checks.

    ```mlir
    %sums:2 = esppie.loopnez %count : !esppie.ar
        iter_args(%sum0 = %zero0, %sum1 = %zero1) -> (!esppie.fr, !esppie.fr) {
      ...
      esppie.yield %next0, %next1 : !esppie.fr, !esppie.fr
    }
    ```
  }];

  // The shared checks, plus: no loop inside the body.
  let verifyRegionsDefinition = [{
    ::llvm::LogicalResult $cppClass::verifyRegions() {
      if (::mlir::failed(verifyLoopRegion(getOperation(), getInitialValues()))) {
        return ::mlir::failure();
      }
      return verifyNoNestedLoop(getOperation());
    }
  }];
}

// bnez_loop: for loops that contain other loops, which loopnez can't hold. It
// costs one branch per iteration and always runs the body at least once.
// The description below shows the IR.
def EsPie_BnezLoopOp : EsPie_LoopOp<"bnez_loop", (ins)> {
  let summary = "loop that branches back while a counter is nonzero";
  let description = [{
    For loops a zero-overhead loop can't be used for: ones that contain a
    loop. The first iter_arg is the counter. The body counts it down
    (usually with `esppie.addi ..., -1`) and yields it first, and the loop
    branches back while the yielded counter is nonzero:

      2:
          <body>
          bnez <counter>, 2b

    The body always runs at least once, so the counter must start at 1 or
    more.

    ```mlir
    %rows_left, %sum = esppie.bnez_loop
        iter_args(%counter = %rows, %acc = %zero) -> (!esppie.ar, !esppie.fr) {
      ...
      %decremented = esppie.addi %counter, -1 : !esppie.ar -> !esppie.ar
      esppie.yield %decremented, %next : !esppie.ar, !esppie.fr
    }
    ```
  }];

  // The shared checks, plus: the first iter_arg is an address-register
  // counter.
  let verifyRegionsDefinition = [{
    ::llvm::LogicalResult $cppClass::verifyRegions() {
      if (::mlir::failed(verifyLoopRegion(getOperation(), getInitialValues()))) {
        return ::mlir::failure();
      }
      return verifyLoopCounter(getOperation(), getInitialValues());
    }
  }];
}

// yield: ends a loop body and passes the values for the next iteration, in
// iter_args order. In a bnez_loop the counter comes first.
//   esppie.yield %next0, %next1 : !esppie.fr, !esppie.fr
def EsPie_YieldOp
    : EsPie_Op<"yield", [Pure, Terminator,
                         ParentOneOf<["LoopnezOp", "BnezLoopOp"]>]> {
  let summary = "end of a loop body; passes the carried values on";
  let description = [{
    Prints nothing: its operands already sit in the iter_args' registers.
  }];
  let arguments = (ins Variadic<EsPie_AnyRegister>:$values);
  let assemblyFormat = "attr-dict ($values^ `:` qualified(type($values)))?";
}

#endif // ESPPIE_OPS_TD
