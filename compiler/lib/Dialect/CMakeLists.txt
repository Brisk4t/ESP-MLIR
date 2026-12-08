# The esppie dialect. add_mlir_dialect_library also records the library in
# MLIR's global list of dialect libraries.
add_mlir_dialect_library(MLIREsPie
  EsPieDialect.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/EsPie

  # Generate the TableGen .inc files before compiling.
  DEPENDS
  MLIREsPieOpsIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  )
