# ee-translate links the assembly printer, the IR parser, and
# MLIRTranslateLib for the standard translate driver.
add_llvm_executable(ee-translate ee-translate.cpp)
llvm_update_compile_flags(ee-translate)
target_link_libraries(ee-translate PRIVATE
  MLIREsPieTarget
  MLIRIR
  MLIRParser
  MLIRTranslateLib
  MLIRSupport
  )
# Warns if the tool links both the monolithic libLLVM and individual LLVM
# libraries, which would load the same symbols twice.
mlir_check_all_link_libraries(ee-translate)
