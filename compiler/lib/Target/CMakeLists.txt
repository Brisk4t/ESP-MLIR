# The assembly printer, and the C header for the kernels it prints.
add_mlir_library(MLIREsPieTarget
  EsPieAsmEmitter.cpp
  EsPieHeaderEmitter.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/EsPie

  LINK_LIBS PUBLIC
  MLIREsPie
  MLIRFuncDialect
  MLIRDestinationStyleOpInterface  # the header follows the kernels' destinations
  MLIRTranslateLib     # translation registration for ee-translate
  )
