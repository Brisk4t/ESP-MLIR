# Runs TableGen over the .td files. The generated .inc files go to
# build/include/EsPie/ and are included by the headers next to this file.

# EsPieOps.td -> dialect, op and type declarations/definitions
# (EsPieOps*.inc), plus a target MLIREsPieOpsIncGen that libraries depend on
# so the files exist before any C++ that includes them is compiled.
add_mlir_dialect(EsPieOps esppie)
# Markdown reference for the ops (built by the mlir-doc target).
add_mlir_doc(EsPieOps EsPieOps EsPie/ -gen-op-doc)

# EsPieInterfaces.td -> the op interface the PIE instructions implement
# (EsPieInterfaces.h.inc / .cpp.inc).
set(LLVM_TARGET_DEFINITIONS EsPieInterfaces.td)
mlir_tablegen(EsPieInterfaces.h.inc -gen-op-interface-decls)
mlir_tablegen(EsPieInterfaces.cpp.inc -gen-op-interface-defs)
add_public_tablegen_target(MLIREsPieInterfacesIncGen)
add_dependencies(MLIREsPieOpsIncGen MLIREsPieInterfacesIncGen)

# EsPiePasses.td -> pass base classes, create functions and registration.
set(LLVM_TARGET_DEFINITIONS EsPiePasses.td)
mlir_tablegen(EsPiePasses.h.inc --gen-pass-decls)
add_public_tablegen_target(MLIREsPiePassesIncGen)
