//===- EsPiePasses.td - esppie passes ----------------------*- tablegen -*-===//
//
// Declarations of the esppie passes. TableGen generates each pass's base
// class, create function and registration (EsPiePasses.h.inc); the
// implementations are in lib/Transforms/.
//
// Pass<"flag", "Op">: the flag is the pass's name on the command line
// (ee-opt -esppie-vectorize), and the op is what it runs on.
//
// The full pipeline, which also runs upstream passes between these, is
// built by buildPipeline() in EsPiePasses.h.
//
//===----------------------------------------------------------------------===//

#ifndef ESPPIE_PASSES_TD
#define ESPPIE_PASSES_TD

include "mlir/Pass/PassBase.td"

def EsPieVectorize : Pass<"esppie-vectorize", "func::FuncOp"> {
  let summary = "Tile linalg kernels to PIE-width chunks and vectorize them";
  let description = [{
    Rewrites each linalg op into loops over fixed-size tiles, with each tile
    computed by `vector` dialect ops on 128-bit-sized vectors, for
    esppie-lower-vector to map onto PIE instructions. Uses upstream tiling,
    convolution decomposition and vectorization; this pass only chooses the
    tile sizes. Runs on tensors, before bufferization.
  }];
  // Ops the pass creates: tile loops (scf), index arithmetic (affine,
  // arith), slices (tensor) and vector ops.
  let dependentDialects = [
    "::mlir::affine::AffineDialect",
    "::mlir::arith::ArithDialect",
    "::mlir::scf::SCFDialect",
    "::mlir::tensor::TensorDialect",
    "::mlir::vector::VectorDialect",
  ];
}

def EsPieForwardStores : Pass<"esppie-forward-stores", "func::FuncOp"> {
  let summary = "Forward vector stores to loads of the same memory";
  let description = [{
    On buffers, replaces a vector.transfer_read of memory that a
    vector.transfer_write just stored with the stored value, and deletes
    stores that are overwritten before being read. Runs after
    bufferization.
  }];
}

def EsPieLowerVector : Pass<"esppie-lower-vector", "ModuleOp"> {
  let summary = "Lower vector and scalar ops to esppie instructions";
  let description = [{
    Rebuilds each kernel function (the vector code on buffers that the
    first half of the pipeline leaves) in esppie, with every register left
    unassigned for esppie-assign-registers:
      - memref arguments become pointers (`!esppie.ar`)
      - index arithmetic is never computed: every address is an affine
        function of the loop counters, so each access stream (one per
        buffer and access pattern) keeps one pointer, moved by the
        post-increment loads and stores
      - vector.transfer_read/transfer_write of f32 rows -> ee.ldf.128 /
        ee.stf.128, four floats at a time, loaded right before use
      - vector.fma -> madd.s per lane
      - zero vectors -> movi 0 + wfr
      - scf.for with constant bounds -> loopnez (innermost) or bnez_loop
  }];
  let dependentDialects = ["::mlir::esppie::EsPieDialect"];
}

def EsPieAssignRegisters : Pass<"esppie-assign-registers", "ModuleOp"> {
  let summary = "Give every esppie value a physical register";
  let description = [{
    Rewrites each value's type from an unassigned register (`!esppie.fr`)
    to a physical one (`!esppie.fr<f3>`), walking each function once in
    order and reusing a register as soon as its value is dead. Arguments
    arrive in a2..a7 (windowed ABI); a0 and a1 are never assigned.

    Values that must share a register get one: an instruction that
    updates an operand in place (madd.s, the post-increment loads and
    stores), and each iter_arg's initial value, body argument, yielded
    value and result. Where the IR doesn't allow that (the old value is
    still used later, say), an address register gets an `esppie.mov`
    copy; other registers are an error, as is running out of registers
    (there is no spilling).
  }];
  // The esppie.mov copies it inserts.
  let dependentDialects = ["::mlir::esppie::EsPieDialect"];
}

#endif // ESPPIE_PASSES_TD
