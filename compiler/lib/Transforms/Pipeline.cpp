//===- Pipeline.cpp - the esppie pass pipeline ----------------------------===//
//
// The one place the pass order is defined, used by ee-kernelgen and, as
// -esppie-pipeline, by ee-opt.
//
//===----------------------------------------------------------------------===//

#include "EsPie/EsPiePasses.h"

#include "mlir/Dialect/Affine/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/Arith/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/Arith/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Bufferization/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/Transforms/FuncBufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Linalg/Transforms/SubsetInsertionOpInterfaceImpl.h"
#include "mlir/Dialect/Linalg/Transforms/TilingInterfaceImpl.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/Dialect/SCF/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Dialect/SCF/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Tensor/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Dialect/Tensor/Transforms/SubsetInsertionOpInterfaceImpl.h"
#include "mlir/Dialect/Vector/Transforms/BufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Vector/Transforms/SubsetOpInterfaceImpl.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Transforms/Passes.h"

using namespace mlir;

/// Folds what each step leaves behind: dead ops, constant index
/// arithmetic, a vector read straight after the write that zeroed it, and
/// repeated computations of the same value. Canonicalize runs again after
/// CSE because merging identical values exposes more folds (two identical
/// views become one, and a copy between them becomes a no-op copy of a
/// view onto itself).
static void addCleanup(OpPassManager &passManager) {
  passManager.addPass(createCanonicalizerPass());
  passManager.addPass(createCSEPass());
  passManager.addPass(createCanonicalizerPass());
}

void esppie::buildVectorPipeline(OpPassManager &passManager) {

  // 1. Vectorize
  // linalg -> loops over tiles of vector ops, on tensors.
  passManager.addNestedPass<func::FuncOp>(createEsPieVectorize());
  addCleanup(passManager);

  // Each tile reads its 8 sums from the output, adds one tap row and writes
  // them back, once per tap row. The read and write don't depend on the
  // tap row, so move them out of the tap-row loop: the sums then stay in
  // registers across all the taps, as in pie_conv_px_dw, and the output is
  // written once per pixel. (The read then folds into the zero fill.)
  passManager.addPass(createLoopInvariantSubsetHoistingPass());
  addCleanup(passManager);

  // 2. Bufferize
  // Tensors -> buffers.
  bufferization::OneShotBufferizePassOptions bufferizeOptions;
  bufferizeOptions.bufferizeFunctionBoundaries = true;
  bufferizeOptions.functionBoundaryTypeConversion =
      bufferization::LayoutMapOption::IdentityLayoutMap;
  passManager.addPass(bufferization::createOneShotBufferizePass(bufferizeOptions));

  // A kernel whose tiled loops write the output directly (the int8 dots,
  // with no insert_slice around its loops) returns the loops' result, a
  // buffer carried through iter_args that only ever yield it back. Folding
  // those iter_args away makes it return the argument itself, which is the
  // form the next pass recognizes.
  passManager.addPass(createCanonicalizerPass());

  // The returned buffer is now the output argument itself, so drop the
  // return value: the function returns void, as the C kernels do. The
  // kernels are public (C calls them), and the pass leaves public
  // functions alone unless told otherwise.
  bufferization::DropEquivalentBufferResultsPassOptions dropOptions;
  dropOptions.modifyPublicFunctions = true;
  passManager.addPass(bufferization::createDropEquivalentBufferResultsPass(dropOptions));

  // Fold the views into the loads and stores that use them, so every access
  // is an index computation on a function argument. That is what the PIE
  // lowering turns into address arithmetic.
  passManager.addPass(memref::createFoldMemRefAliasOpsPass());
  addCleanup(passManager);
  
  // Each tile's zero store and the load right after it are now the same
  // memory: start the sums from the zero constant and drop the store.
  passManager.addNestedPass<func::FuncOp>(createEsPieForwardStores());
  addCleanup(passManager);
}

void esppie::buildPipeline(OpPassManager &passManager) {
  buildVectorPipeline(passManager);

  // 3. Lower to esppie
  // vector/scalar ops -> esppie instructions, then registers.
  passManager.addPass(createEsPieLowerVector());
  passManager.addPass(createEsPieAssignRegisters());
}

void esppie::registerPipeline() {
  PassPipelineRegistration<>(
      "esppie-pipeline", "The whole pipeline: linalg kernels to esppie IR",
      [](OpPassManager &passManager) { buildPipeline(passManager); }
  );
}

void esppie::registerPipelineDependencies(DialectRegistry &registry) {
  // Dialects whose ops the passes create or see along the way. (ub: the
  // vectorizer pads integer reads with ub.poison.)
  registry.insert<
      affine::AffineDialect, arith::ArithDialect, bufferization::BufferizationDialect,
      func::FuncDialect, linalg::LinalgDialect, memref::MemRefDialect, scf::SCFDialect,
      tensor::TensorDialect, ub::UBDialect, vector::VectorDialect, esppie::EsPieDialect>();

  // Tiling: how each linalg op computes one tile of itself.
  linalg::registerTilingInterfaceExternalModels(registry);

  // Bufferization: how each op that touches tensors maps onto buffers.
  arith::registerBufferizableOpInterfaceExternalModels(registry);
  bufferization::registerBufferizableOpInterfaceExternalModels(registry);
  bufferization::func_ext::registerBufferizableOpInterfaceExternalModels(registry);
  linalg::registerBufferizableOpInterfaceExternalModels(registry);
  scf::registerBufferizableOpInterfaceExternalModels(registry);
  tensor::registerBufferizableOpInterfaceExternalModels(registry);
  vector::registerBufferizableOpInterfaceExternalModels(registry);

  // Subset hoisting: which ops read or write a slice of a tensor, so
  // matching read/write pairs can be moved out of loops.
  linalg::registerSubsetOpInterfaceExternalModels(registry);
  tensor::registerSubsetOpInterfaceExternalModels(registry);
  vector::registerSubsetOpInterfaceExternalModels(registry);

  // Value bounds: what canonicalize asks about index values, such as the
  // range of a loop counter that a subview is indexed by. Canonicalizing
  // buffer code (after one-shot-bufferize) needs them for the loops, the
  // index arithmetic and the views.
  affine::registerValueBoundsOpInterfaceExternalModels(registry);
  arith::registerValueBoundsOpInterfaceExternalModels(registry);
  memref::registerValueBoundsOpInterfaceExternalModels(registry);
  scf::registerValueBoundsOpInterfaceExternalModels(registry);
}
