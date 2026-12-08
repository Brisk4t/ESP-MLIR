//===- EsPieAsmEmitter.h - esppie to .S -------------------------*- C++ -*-===//
//
// The assembly printer, the last stage of the pipeline. It is called
// directly by ee-kernelgen and, through a registered translation, by
// ee-translate.
//
//===----------------------------------------------------------------------===//

#ifndef ESPPIE_ESPPIEASMEMITTER_H
#define ESPPIE_ESPPIEASMEMITTER_H

#include "mlir/IR/BuiltinOps.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir::esppie {

/// Prints every func.func in `module` as GNU as assembly for the ESP-IDF
/// Xtensa toolchain. Every value must already have a physical register
/// (esppie-assign-registers). Fails, with an error on the op, if the
/// module contains an op that has no instruction.
LogicalResult emitAssembly(ModuleOp module, llvm::raw_ostream &os);

/// Registers the `esppie-to-asm` translation with ee-translate.
void registerToAsmTranslation();

} // namespace mlir::esppie

#endif // ESPPIE_ESPPIEASMEMITTER_H
