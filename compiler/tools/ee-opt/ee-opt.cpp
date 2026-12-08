//===- ee-opt.cpp - esppie optimizer driver -------------------------------===//
//
// Runs passes on a .mlir file and prints the result, so each pass can be
// tested on its own with a hand-written input:
//
//   ee-opt kernel.mlir -esppie-vectorize
//   ee-opt kernel.mlir -esppie-pipeline
//
// MlirOptMain provides the standard driver flags, such as --pass-pipeline,
// -split-input-file, -verify-diagnostics and --mlir-print-ir-after-all.
//
//===----------------------------------------------------------------------===//

#include "EsPie/EsPiePasses.h"
#include "EsPie/Kernels.h"

#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "mlir/Transforms/Passes.h"

int main(int argc, char **argv) {
  // Each registered pass becomes a command-line flag: the esppie passes,
  // and the upstream ones the pipeline uses (canonicalize, cse,
  // loop-invariant-subset-hoisting, one-shot-bufferize, ...), so any stage
  // of the pipeline can be run on its own.
  mlir::registerTransformsPasses();
  mlir::bufferization::registerBufferizationPasses();
  mlir::memref::registerMemRefPasses();
  mlir::esppie::registerPasses();
  // The whole pipeline in one flag, -esppie-pipeline.
  mlir::esppie::registerPipeline();

  // The dialects an input file may contain, and the interface
  // implementations the passes need: the same as ee-kernelgen, so any
  // stage's output can be fed back in.
  mlir::DialectRegistry registry;
  mlir::esppie::kernels::registerKernelDialects(registry);
  mlir::esppie::registerPipelineDependencies(registry);

  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "esppie optimizer driver\n", registry));
}
