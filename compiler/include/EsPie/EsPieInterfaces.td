//===- EsPieInterfaces.td - esppie op interfaces -----------*- tablegen -*-===//
//
// The interface the PIE instructions in EsPieOps.td implement, so the
// assembly printer and register assignment can handle every one of them
// the same way, without a case per op. TableGen turns it into
// EsPieInterfaces.h.inc / .cpp.inc.
//
//===----------------------------------------------------------------------===//

#ifndef ESPPIE_INTERFACES_TD
#define ESPPIE_INTERFACES_TD

include "mlir/IR/OpBase.td"

def EsPie_InstructionOpInterface : OpInterface<"InstructionOpInterface"> {
  let cppNamespace = "::mlir::esppie";
  let description = [{
    An op that is exactly one machine instruction, whose mnemonic is the
    op's name without `esppie.`. Implemented by every op derived from
    EsPie_InstructionOp, from that class's operand lists.
  }];

  let methods = [
    InterfaceMethod<[{
        Appends the instruction's operands in the order the assembly lists
        them: registers (each named once, even when the instruction updates
        it in place) and immediates. Special registers (SAR, ACCX, ...)
        are implicit and not listed.
      }],
      "void", "getAssemblyOperands",
      (ins "::llvm::SmallVectorImpl<::mlir::esppie::AssemblyOperand> &":$operands)>,
    InterfaceMethod<[{
        The operand `result` overwrites in place, which must share its
        register, or null.
      }],
      "::mlir::OpOperand *", "getTiedOperand",
      (ins "::mlir::OpResult":$result)>,
  ];
}

#endif // ESPPIE_INTERFACES_TD
