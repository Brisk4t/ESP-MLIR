# ee-opt links the passes (and through them, the dialects its inputs may
# contain), the kernel builders' dialect list, and MLIROptLib for the
# standard opt driver.
add_llvm_executable(ee-opt ee-opt.cpp)
llvm_update_compile_flags(ee-opt)
target_link_libraries(ee-opt PRIVATE
  MLIREsPie
  MLIREsPieKernels
  MLIREsPieTransforms
  MLIROptLib
  MLIRTransforms       # canonicalize and cse
  )
# Warns if the tool links both the monolithic libLLVM and individual LLVM
# libraries, which would load the same symbols twice.
mlir_check_all_link_libraries(ee-opt)
