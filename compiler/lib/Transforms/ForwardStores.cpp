//===- ForwardStores.cpp - vector store-to-load forwarding ----------------===//
//
// After bufferization, each tile still stores zeros to its 8 outputs and
// immediately loads them back as the starting sums: on tensors the two
// accesses are on differently shaped slices and don't fold, but on buffers
// they are the same 32 bytes. Upstream's transferOpflowOpt forwards a
// vector store to a later load of the same memory (the load becomes the
// stored value, here the zero constant) and deletes stores that are
// overwritten before anything reads them (here the zero store itself). The
// tile then starts its sums from zero in registers and writes the output
// once, as pie_conv_px_dw does.
//
//===----------------------------------------------------------------------===//

#include "EsPie/EsPiePasses.h"

#include "mlir/Dialect/Vector/Transforms/VectorTransforms.h"
#include "mlir/IR/PatternMatch.h"

// Generates impl::EsPieForwardStoresBase and createEsPieForwardStores()
// from the declaration in EsPiePasses.td.
namespace mlir::esppie {
#define GEN_PASS_DEF_ESPIEFORWARDSTORES
#include "EsPie/EsPiePasses.h.inc"
} // namespace mlir::esppie

using namespace mlir;

namespace {
struct EsPieForwardStores
    : esppie::impl::EsPieForwardStoresBase<EsPieForwardStores> {
  /// Runs once per function.
  void runOnOperation() override {
    IRRewriter rewriter(&getContext());
    vector::transferOpflowOpt(rewriter, getOperation());
  }
};
} // namespace
