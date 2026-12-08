# The esppie passes and the pipeline that runs them with upstream passes.
add_mlir_library(MLIREsPieTransforms
  AssignRegisters.cpp
  ForwardStores.cpp
  LowerVector.cpp
  Pipeline.cpp
  Vectorize.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/EsPie

  # Generate EsPiePasses.h.inc before compiling.
  DEPENDS
  MLIREsPiePassesIncGen

  LINK_LIBS PUBLIC
  MLIREsPie
  # Dialects the passes create or see.
  MLIRAffineDialect
  MLIRArithDialect
  MLIRBufferizationDialect
  MLIRFuncDialect
  MLIRLinalgDialect
  MLIRMemRefDialect
  MLIRSCFDialect
  MLIRTensorDialect
  MLIRUBDialect
  MLIRVectorDialect
  # Upstream transformations and the interface implementations they use:
  # tiling (SCF, Linalg), conv decomposition and vectorization (Linalg),
  # bufferization (each dialect's Transforms), view folding (MemRef),
  # canonicalize / cse / subset hoisting (MLIRTransforms).
  MLIRArithBufferizableOpInterfaceImpl
  MLIRArithTransforms
  MLIRArithValueBoundsOpInterfaceImpl
  MLIRBufferizationBufferizableOpInterfaceImpl
  MLIRBufferizationTransforms
  MLIRLinalgTransforms
  MLIRMemRefTransforms
  MLIRSCFBufferizableOpInterfaceImpl
  MLIRSCFTransforms
  MLIRTensorBufferizableOpInterfaceImpl
  MLIRTensorTransforms
  MLIRVectorBufferizableOpInterfaceImpl
  MLIRVectorTransforms
  MLIRTilingInterface
  MLIRPass
  MLIRTransforms
  MLIRTransformUtils
  )
