//===- main.cpp - ee-kernelgen --------------------------------------------===//
//
// Builds the kernels as linalg IR with the builders in lib/Kernels, runs the
// esppie pipeline, and writes the result:
//
//   kernel builder -> linalg -> tiled vector code -> buffers -> esppie
//                  -> register assignment -> .S
//
// (see buildPipeline() in lib/Transforms/Pipeline.cpp for the passes)
//
// The SiLU and the sigmoid gate are built in esppie directly, their
// instructions already in the order they run (lib/Kernels/Silu.cpp), so
// they join the module after the pipeline and only have registers
// assigned. They aren't in --emit=linalg or --emit=vector, which have no
// esppie code.
//
//   ee-kernelgen                   print the IR after the pipeline
//   ee-kernelgen --emit=vector     print the vector code, before esppie
//   ee-kernelgen --emit=asm -o f.S write assembly
//   ee-kernelgen --emit=header -o f.h  write the C declarations for it
//
// This is the production path: the IR lives only in memory. To test one
// stage on its own from a .mlir file, use ee-opt (passes) or ee-translate
// (assembly printer) instead.
//
//===----------------------------------------------------------------------===//

#include "EsPie/EsPieAsmEmitter.h"
#include "EsPie/EsPieDialect.h"
#include "EsPie/EsPieHeaderEmitter.h"
#include "EsPie/EsPiePasses.h"
#include "EsPie/Kernels.h"

#include "mlir/IR/AsmState.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/FileUtilities.h"

#include "llvm/Support/CommandLine.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/ToolOutputFile.h"

using namespace mlir;

namespace {
/// What the tool writes.
enum class EmitKind { Linalg, Vector, Mlir, Asm, Header };
} // namespace

// Command-line options, parsed by LLVM's cl library in main().

/// Output path; "-" means stdout.
static llvm::cl::opt<std::string>
    outputFilename("o", llvm::cl::desc("Output file"),
                   llvm::cl::value_desc("filename"), llvm::cl::init("-"));

/// --emit=linalg prints the builders' IR before any pass, which can then be
/// fed to ee-opt; --emit=vector stops before esppie-lower-vector, leaving
/// vector code on buffers, which upstream passes can lower for the host;
/// --emit=mlir (default) prints the IR after the pipeline; --emit=asm runs
/// the assembly printer at the end; --emit=header prints the C header
/// declaring the kernels the assembly defines (from the builders' IR, which
/// still has every buffer's shape).
static llvm::cl::opt<EmitKind> emitKind(
    "emit", llvm::cl::desc("What to write"), llvm::cl::init(EmitKind::Mlir),
    llvm::cl::values(
        clEnumValN(EmitKind::Linalg, "linalg", "IR from the kernel builders"),
        clEnumValN(EmitKind::Vector, "vector", "vector code on buffers, before esppie"),
        clEnumValN(EmitKind::Mlir, "mlir", "IR after the pipeline"),
        clEnumValN(EmitKind::Asm, "asm", "ESP32-S3 assembly (.S)"),
        clEnumValN(EmitKind::Header, "header", "C header declaring the kernels (.h)")));

/// Builds the kernels written in esppie (see the file comment) in a module
/// of their own, assigns their registers, and moves them to the end of
/// `module`.
static LogicalResult appendEsPieKernels(MLIRContext &context, ModuleOp module, Location loc) {
  OwningOpRef<ModuleOp> esppieModule = ModuleOp::create(loc);
  OpBuilder builder(&context);
  builder.setInsertionPointToEnd(esppieModule->getBody());
  esppie::kernels::buildSilu(builder, loc);
  esppie::kernels::buildSigmoidGate(builder, loc);
  if (failed(verify(*esppieModule)))
    return failure();

  PassManager passManager(&context);
  if (failed(applyPassManagerCLOptions(passManager)))
    return failure();
  passManager.addPass(esppie::createEsPieAssignRegisters());
  if (failed(passManager.run(*esppieModule)))
    return failure();

  for (Operation &op : llvm::make_early_inc_range(*esppieModule->getBody()))
    op.moveBefore(module.getBody(), module.getBody()->end());
  return success();
}

int main(int argc, char **argv) {
  // Initialize LLVM
  llvm::InitLLVM initLLVM(argc, argv);

  // MLIR's standard debugging flags, as in ee-opt: --mlir-print-ir-after-all
  // and friends (pass manager), and IR printing options.
  registerPassManagerCLOptions();
  registerAsmPrinterCLOptions();
  registerMLIRContextCLOptions();
  llvm::cl::ParseCommandLineOptions(argc, argv, "ee kernel generator\n");

  // Register Dialects
  DialectRegistry registry;
  esppie::kernels::registerKernelDialects(registry);
  esppie::registerPipelineDependencies(registry);
  MLIRContext context(registry);
  
  //Load all dialects
  context.loadAllAvailableDialects();

  // Every op carries a source location for diagnostics. There is no source
  // file here, so tag everything with the tool's name.
  OpBuilder builder(&context);
  Location loc = NameLoc::get(builder.getStringAttr("ee-kernelgen"));

  // The top-level container: one module holding a func.func per kernel.
  // OwningOpRef deletes the module when it goes out of scope.
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);

  // Ops are created wherever the builder's insertion point is; put each
  // kernel's function at the end of the module body.
  builder.setInsertionPointToEnd(module->getBody());

  // The kernels to generate. The benchmarker's cases run these shapes
  // (benchmarker/main/cases/shapes.h), so change them together.

  // Two depthwise 3x3 stride-2 convs, the second fed by the first's output.
  esppie::kernels::buildDepthwiseConv3x3(
      builder, loc, {/*outputRows=*/17, /*inputWidth=*/40, /*channels=*/128});
  esppie::kernels::buildDepthwiseConv3x3(
      builder, loc, {/*outputRows=*/8, /*inputWidth=*/20, /*channels=*/128});
  // A 9-tap depthwise conv over 25 frames of 512 channels.
  esppie::kernels::buildDepthwiseConv9(builder, loc, {/*frames=*/25, /*channels=*/512});
  // The int8 matmul's dots for 512-wide inputs (4 groups): a full block is
  // 16 rows (block_rows in pie_quant.c).
  esppie::kernels::buildQ8BlockDots(builder, loc, {/*rows=*/16, /*groups=*/4});

  // Builders don't check that what they built is well formed, so verify
  // before running passes on it.
  if (failed(verify(*module)))
    return 1;

  // --emit=linalg and --emit=header stop before the pipeline.
  if (emitKind != EmitKind::Linalg && emitKind != EmitKind::Header) {
    PassManager passManager(&context);

    // Apply the --mlir-print-ir-* and timing flags, if given.
    if (failed(applyPassManagerCLOptions(passManager)))
      return 1;
      
    if (emitKind == EmitKind::Vector) {
      esppie::buildVectorPipeline(passManager);
    }
    else {
      esppie::buildPipeline(passManager);
    }
    if (failed(passManager.run(*module)))
      return 1;
    if (emitKind != EmitKind::Vector && failed(appendEsPieKernels(context, *module, loc)))
      return 1;
  }

  // The header declares the esppie kernels too, as built.
  if (emitKind == EmitKind::Header) {
    builder.setInsertionPointToEnd(module->getBody());
    esppie::kernels::buildSilu(builder, loc);
    esppie::kernels::buildSigmoidGate(builder, loc);
  }

  std::string errorMessage;
  auto output = openOutputFile(outputFilename, &errorMessage);
  if (!output) {
    llvm::errs() << errorMessage << "\n";
    return 1;
  }

  if (emitKind == EmitKind::Asm) {
    if (failed(esppie::emitAssembly(*module, output->os())))
      return 1;
  }
  else if (emitKind == EmitKind::Header) {
    if (failed(esppie::emitHeader(*module, output->os())))
      return 1;
  }
  else {
    module->print(output->os());
  }
  // ToolOutputFile deletes the file on destruction unless told to keep it,
  // so a failed run never leaves a half-written .S behind.
  output->keep();
  return 0;
}
