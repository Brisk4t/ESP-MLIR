//===- Vectorize.cpp - linalg -> tiled vector code ------------------------===//
//
// The target-independent half of the lowering: turns each linalg kernel
// into loops over fixed-size tiles, with each tile's arithmetic done by
// `vector` ops. Everything here is upstream MLIR (tiling through
// TilingInterface, convolution decomposition, the linalg vectorizer); this
// file only decides the tile sizes, which is where PIE's shape comes in.
//
// For linalg.depthwise_conv_2d_nhwc_hwc, in three steps:
//
//   1. Tile the parallel loops to one output pixel x 8 channels, and pull
//      the zero fill of the output into the tile, so each tile starts its
//      sums from zero. Then tile the tap rows to one at a time.
//   2. A tile now has a 1-row window, so upstream rewrites it as a 1-D
//      depthwise convolution (linalg.depthwise_conv_1d_nwc_wc), the form
//      the vectorizer handles.
//   3. Vectorize the 1-D convolution and the fill into vector.transfer_read
//      / vector.fma / vector.transfer_write on vector<...x8xf32>.
//   4. Drop the size-1 leading dimensions the tiles leave on every vector
//      (vector<1x1x8xf32> -> vector<8xf32>), so all of a tile's reads and
//      writes of the output have the same shape and later folds can match
//      them up.
//
// The resulting loop nest has the same shape as the hand-written
// pie_conv_px_dw: per pixel, 8 channels at a time, tap row by tap row.
//
// linalg.depthwise_conv_1d_nwc_wc (ref_dwconv9) goes the same way, minus
// step 2: tiled to one output frame x 8 channels, then one tap at a time.
//
//===----------------------------------------------------------------------===//

#include "EsPie/EsPiePasses.h"

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/Transforms/VectorRewritePatterns.h"
#include "mlir/Interfaces/TilingInterface.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

// The pass is declared in EsPiePasses.td. Defining GEN_PASS_DEF_<NAME>
// before including the generated file emits impl::EsPieVectorizeBase (the
// pass's name, command-line flag, summary and dependent dialects) and the
// createEsPieVectorize() factory. This file only supplies runOnOperation().
namespace mlir::esppie {
#define GEN_PASS_DEF_ESPIEVECTORIZE
#include "EsPie/EsPiePasses.h.inc"
} // namespace mlir::esppie

using namespace mlir;

namespace {
// Tile sizes for linalg.depthwise_conv_2d_nhwc_hwc, one per loop of the op:
//   (batch, output row, output column, channel, tap row, tap column)
// The first four loops are parallel, the last two sum over the taps. A size
// of 0 leaves that loop whole inside the tile.

/// One output pixel, 8 channels: 8 float sums, which the S3 keeps in
/// f0..f7 and loads as two ee.ldf.128 (4 floats each) per tap.
/// TODO: try other channel counts and more pixels per tile.
constexpr int64_t kParallelTileSizes[] = {1, 1, 1, 8, 0, 0};

/// One tap row at a time, all of its columns. Leaves a window one row tall,
/// which is what the 2-D -> 1-D decomposition needs.
constexpr int64_t kTapRowTileSizes[] = {0, 0, 0, 0, 1, 0};

// Tile sizes for linalg.depthwise_conv_1d_nwc_wc (ref_dwconv9), one per loop:
//   (batch, output frame, channel, tap)

/// One output frame, 8 channels, as for the 2-D convolution.
constexpr int64_t kConv1DParallelTileSizes[] = {1, 1, 8, 0};

/// One tap at a time. All 9 in one loop body would be 36 loads and 72
/// madd.s, past the 256 bytes a loopnez body can span; one tap is 4 loads
/// and 8 madd.s, and also covers the edge frames' 5 .. 8 taps without a
/// partial tile.
constexpr int64_t kConv1DTapTileSizes[] = {0, 0, 0, 1};

// Tile sizes for the int8 block dots' linalg.contract (Q8BlockDots.cpp),
// one per loop:
//   (row, group, j)

/// One row x one group: one 128-term dot, which the S3 sums in ACCX. j stays
/// whole in the tile, so each tile is a single vector<128xi8> dot that the
/// lowering splits into 8 ee.vmulas.s8.accx of 16 lanes, as the hand-written
/// pie_q8_block_dots does.
constexpr int64_t kDotParallelTileSizes[] = {1, 1, 0};

/// No reduction tiling: j is already whole in each tile.
constexpr int64_t kDotReductionTileSizes[] = {0, 0, 0};

/// The two tilings for one op: its parallel loops, then its reduction
/// loops (a convolution's taps, a dot's j).
struct ConvolutionTileSizes {
  ArrayRef<int64_t> parallel;
  ArrayRef<int64_t> taps;
};

/// The tile sizes for `op`, if it is an op this pass tiles.
std::optional<ConvolutionTileSizes> tileSizesFor(Operation *op) {
  if (isa<linalg::DepthwiseConv2DNhwcHwcOp>(op)) {
    return ConvolutionTileSizes{kParallelTileSizes, kTapRowTileSizes};
  }
  if (isa<linalg::DepthwiseConv1DNwcWcOp>(op)) {
    return ConvolutionTileSizes{kConv1DParallelTileSizes, kConv1DTapTileSizes};
  }
  if (isa<linalg::ContractOp>(op)) {
    return ConvolutionTileSizes{kDotParallelTileSizes, kDotReductionTileSizes};
  }
  return std::nullopt;
}

/// Step 1 for one convolution: the parallel tiling with the fill fused in,
/// then the tap tiling of the tiled convolution inside it.
LogicalResult tileConvolution(
    RewriterBase &rewriter, linalg::LinalgOp conv, const ConvolutionTileSizes &tileSizes
) {
  MLIRContext *context = conv.getContext();
  rewriter.setInsertionPoint(conv);

  // Parallel loops. tileConsumerAndFuseProducers also moves the ops that
  // produce the tile's operands into the loop, here the linalg.fill that
  // zeroes the output, so the fill is done per tile instead of over the
  // whole output up front.
  scf::SCFTileAndFuseOptions fuseOptions;
  fuseOptions.setTilingOptions(
      scf::SCFTilingOptions().setTileSizes(getAsIndexOpFoldResult(context, tileSizes.parallel))
  );

  FailureOr<scf::SCFTileAndFuseResult> parallelTiles = scf::tileConsumerAndFuseProducersUsingSCF(
      rewriter, cast<TilingInterface>(conv.getOperation()), fuseOptions
  );

  if (failed(parallelTiles)) {
    return conv.emitError("could not tile the parallel loops");
  }

  for (OpResult result : conv->getResults()) {
    rewriter.replaceAllUsesWith(result, parallelTiles->replacements.lookup(result));
  }

  rewriter.eraseOp(conv);

  // Nothing more to tile when the reduction stays whole in the tile.
  if (llvm::all_of(tileSizes.taps, [](int64_t size) { return size == 0; })) {
    return success();
  }

  // Tap rows, on the per-tile convolution (always the first op in the
  // list). This is a reduction, so it stays a separate step: fusing the
  // fill into this loop would zero the sums again on every tap row.
  auto tiledConv = cast<TilingInterface>(parallelTiles->tiledAndFusedOps.front());
  rewriter.setInsertionPoint(tiledConv);
  scf::SCFTilingOptions tapRowOptions;
  tapRowOptions.setTileSizes(getAsIndexOpFoldResult(context, tileSizes.taps));
  
  FailureOr<scf::SCFTilingResult> tapRowTiles =
      scf::tileUsingSCF(rewriter, tiledConv, tapRowOptions);

  if (failed(tapRowTiles)) {
    return tiledConv.emitError("could not tile the tap rows");
  }

  rewriter.replaceOp(tiledConv, tapRowTiles->replacements);
  return success();
}

struct EsPieVectorize : esppie::impl::EsPieVectorizeBase<EsPieVectorize> {
  /// Runs once per function.
  void runOnOperation() override {
    func::FuncOp function = getOperation();
    MLIRContext *context = &getContext();
    IRRewriter rewriter(context);

    // Step 1: tile. Collect first, since tiling replaces the ops.
    SmallVector<std::pair<linalg::LinalgOp, ConvolutionTileSizes>> convolutions;
    function.walk([&](linalg::LinalgOp op) {
      if (std::optional<ConvolutionTileSizes> tileSizes = tileSizesFor(op)) {
        convolutions.push_back({op, *tileSizes});
      }
    });

    for (auto [conv, tileSizes] : convolutions) {
      if (failed(tileConvolution(rewriter, conv, tileSizes))) {
        return signalPassFailure();
      }
    }

    // Step 2: rewrite each tile's 2-D convolution, now one row tall, as a
    // 1-D convolution.
    RewritePatternSet decomposition(context);
    linalg::populateDecomposeConvolutionPatterns(decomposition);
    if (failed(applyPatternsGreedily(function, std::move(decomposition)))) {
      return signalPassFailure();
    }

    // Step 3: vectorize every linalg op that is left. Shapes are all static
    // by now, so the vectorizer picks vector sizes from them. Any op it
    // can't handle (say, a 2-D convolution that wasn't decomposed) is an
    // error: a scalar fallback would silently be slow.
    SmallVector<linalg::LinalgOp> linalgOps;
    function.walk([&](linalg::LinalgOp op) { linalgOps.push_back(op); });

    for (linalg::LinalgOp op : linalgOps) {
      rewriter.setInsertionPoint(op);
      FailureOr<linalg::VectorizationResult> vectorized = linalg::vectorize(rewriter, op);
      
      if (failed(vectorized)) {
        op.emitError("could not vectorize this op");
        return signalPassFailure();
      }

      rewriter.replaceOp(op, vectorized->replacements);
    }

    // Step 4: vector<1x...x1xNxf32> -> vector<Nxf32>. The tile's unit
    // dimensions (batch, row, column) come from different ops in different
    // positions: the fill writes vector<1x1x1x8xf32>, while the 1-D conv
    // reads and writes vector<1x1x8xf32>. With them dropped, the zero write
    // and the conv's first read of the same 8 floats match, and canonicalize
    // folds the read into the zero constant.
    RewritePatternSet unitDims(context);
    vector::populateCastAwayVectorLeadingOneDimPatterns(unitDims);
    vector::populateVectorTransferDropUnitDimsPatterns(unitDims);

    if (failed(applyPatternsGreedily(function, std::move(unitDims)))) {
      return signalPassFailure();
    }
  }
};
} // namespace
