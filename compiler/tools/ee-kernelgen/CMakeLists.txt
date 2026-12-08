# The kernel generator links every stage of the pipeline.
add_llvm_executable(ee-kernelgen main.cpp)
llvm_update_compile_flags(ee-kernelgen)
target_link_libraries(ee-kernelgen PRIVATE
  MLIREsPie
  MLIREsPieKernels
  MLIREsPieTransforms
  MLIREsPieTarget
  MLIRPass
  MLIRIR
  MLIRSupport
  )
# Warns if the tool links both the monolithic libLLVM and individual LLVM
# libraries, which would load the same symbols twice.
mlir_check_all_link_libraries(ee-kernelgen)
