//===- EsPieHeaderEmitter.h - kernel declarations as C ----------*- C++ -*-===//
//
// The C header for the kernels ee-kernelgen generates: one declaration per
// kernel, matching what --emit=asm defines, so the code calling them
// (e.g. benchmarker/main/mlir/) never has to declare them by hand.
//
//===----------------------------------------------------------------------===//

#ifndef ESPPIE_ESPPIEHEADEREMITTER_H
#define ESPPIE_ESPPIEHEADEREMITTER_H

#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir::esppie {
/// The argument attribute a kernel builder names an argument with, for its
/// declaration in the header: `esppie.name = "input"`.
inline constexpr llvm::StringLiteral argumentNameAttribute = "esppie.name";

/// For a kernel built directly in esppie (its arguments are already
/// `!esppie.ar`, so there is no tensor to read a type from), each argument
/// also carries its C type, `esppie.c_type = "float *"`, and what the
/// header's comment says about it, `esppie.c_description = "float[count],
/// written"`.
inline constexpr llvm::StringLiteral argumentCTypeAttribute = "esppie.c_type";
inline constexpr llvm::StringLiteral argumentDescriptionAttribute = "esppie.c_description";

/// Prints a C header declaring every func.func in `module`. It reads the
/// kernels as the builders made them, before any pass: the arguments are
/// still tensors with their shapes, and the one the function returns (the
/// output, in destination-passing style) is the one it writes. Each
/// argument becomes a `float *`, `const` unless written, named by
/// argumentNameAttribute, and each declaration ends in EE_KERNEL_ATTRIBUTES,
/// empty unless the includer defines it. A kernel built in esppie is
/// declared from its arguments' argumentCTypeAttribute and
/// argumentDescriptionAttribute instead. Fails, with an error on the
/// function, for a kernel it can't declare.
LogicalResult emitHeader(ModuleOp module, llvm::raw_ostream &os);
} // namespace mlir::esppie

#endif // ESPPIE_ESPPIEHEADEREMITTER_H
