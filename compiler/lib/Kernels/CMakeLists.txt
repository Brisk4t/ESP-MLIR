# Kernel builders. Links the dialects whose ops the builders create; keep
# this list in step with registerKernelDialects() in the sources.
add_mlir_library(MLIREsPieKernels
  DepthwiseConv9.cpp
  Q8BlockDots.cpp
  Silu.cpp
  DepthwiseConv3x3.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/EsPie

  LINK_LIBS PUBLIC
  MLIREsPie
  MLIRArithDialect
  MLIRFuncDialect
  MLIRLinalgDialect
  MLIRTensorDialect
  MLIRIR
  )
