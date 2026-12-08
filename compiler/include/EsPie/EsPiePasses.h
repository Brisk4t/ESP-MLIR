//===- EsPiePasses.h - esppie passes ----------------------------*- C++ -*-===//
//
// Include this to create or register the esppie passes and the full
// pipeline. The passes are declared in EsPiePasses.td and implemented in
// lib/Transforms/.
//
//===----------------------------------------------------------------------===//

#ifndef ESPPIE_ESPPIEPASSES_H
#define ESPPIE_ESPPIEPASSES_H

#include "EsPie/EsPieDialect.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"

namespace mlir::esppie {

// Declares a create<PassName>() factory per pass, e.g.
// createEsPieVectorize(), for building a pipeline in C++.
#define GEN_PASS_DECL
#include "EsPie/EsPiePasses.h.inc"

// Declares registerPasses(), which makes every pass available as a
// command-line flag (e.g. -esppie-vectorize) in tools like ee-opt.
#define GEN_PASS_REGISTRATION
#include "EsPie/EsPiePasses.h.inc"

/// Adds the whole pipeline, from linalg kernels to esppie IR with physical
/// registers, to `passManager`:
///
///   esppie-vectorize           tile, decompose convolutions, vectorize
///   (upstream cleanups)        hoist loop-invariant loads/stores, fold
///   one-shot-bufferize         tensors -> buffers, in place
///   esppie-forward-stores      drop each tile's zero store and reload
///   esppie-lower-vector        vector/scalar ops -> esppie
///   esppie-assign-registers    virtual -> physical registers
void buildPipeline(OpPassManager &passManager);

/// The first half of buildPipeline(): everything up to and including
/// esppie-forward-stores, which leaves vector code on buffers. Its output is
/// what esppie-lower-vector takes, and what the host check runs against the
/// C reference.
void buildVectorPipeline(OpPassManager &passManager);

/// Registers buildPipeline() as `-esppie-pipeline` for ee-opt.
void registerPipeline();

/// Registers the dialects and interface implementations the pipeline's
/// upstream passes need at run time (tiling, bufferization and subset
/// hoisting all work through interfaces that dialects only promise and
/// that are implemented in separate libraries). Call it on the registry the
/// MLIRContext is created from.
void registerPipelineDependencies(DialectRegistry &registry);

} // namespace mlir::esppie

#endif // ESPPIE_ESPPIEPASSES_H
