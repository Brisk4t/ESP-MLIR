# Command-line tools; binaries go to build/bin/.
#   ee-kernelgen  production: builds the kernels and runs the whole pipeline
#   ee-opt        testing: runs passes on a .mlir file
#   ee-translate  testing: prints a .mlir file as assembly
add_subdirectory(ee-opt)
add_subdirectory(ee-translate)
add_subdirectory(ee-kernelgen)
