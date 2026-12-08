# One static library per pipeline stage, so each tool links only the stages
# it uses:
#   Dialect     esppie dialect                  (every tool)
#   Kernels     kernel builders -> linalg IR     (ee-kernelgen)
#   Transforms  passes                           (ee-opt, ee-kernelgen)
#   Target      assembly printer                 (ee-translate, ee-kernelgen)
add_subdirectory(Dialect)
add_subdirectory(Kernels)
add_subdirectory(Transforms)
add_subdirectory(Target)
