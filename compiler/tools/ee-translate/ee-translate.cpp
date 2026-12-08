//===- ee-translate.cpp - esppie translations -----------------------------===//
//
// Converts a .mlir file to another format. Its one translation prints
// esppie IR as assembly, so the assembly printer can be tested on
// hand-written IR without running the passes before it:
//
//   ee-translate --esppie-to-asm kernel.mlir -o kernel.S
//
//===----------------------------------------------------------------------===//

#include "EsPie/EsPieAsmEmitter.h"

#include "mlir/Tools/mlir-translate/MlirTranslateMain.h"

int main(int argc, char **argv) {
  // Adds --esppie-to-asm; mlirTranslateMain parses the input file and
  // runs whichever translation flag was given.
  mlir::esppie::registerToAsmTranslation();
  return mlir::failed(
      mlir::mlirTranslateMain(argc, argv, "esppie translation tool\n"));
}
