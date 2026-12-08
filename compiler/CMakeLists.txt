# ee compiler: generates the ESP32-S3 PIE (ee.*) kernels as .S files.
# Out-of-tree MLIR project; see README.md for how to configure it.
cmake_minimum_required(VERSION 3.20.0)
project(ee-compiler LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 17 CACHE STRING "C++ standard to conform to")
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(MLIR REQUIRED CONFIG)
message(STATUS "Using MLIRConfig.cmake in: ${MLIR_DIR}")
message(STATUS "Using LLVMConfig.cmake in: ${LLVM_DIR}")

# The MLIR C++ API changes often, so the project builds against one pinned
# LLVM commit (LLVM_COMMIT). Warn rather than fail on a mismatch, so an
# upgrade can be tried before the pin is moved.
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/LLVM_COMMIT" EE_PINNED_LLVM_COMMIT LIMIT_COUNT 1)
if(LLVM_BUILD_MAIN_SRC_DIR AND EXISTS "${LLVM_BUILD_MAIN_SRC_DIR}/../.git")
  execute_process(COMMAND git -C "${LLVM_BUILD_MAIN_SRC_DIR}" rev-parse HEAD
                  OUTPUT_VARIABLE EE_FOUND_LLVM_COMMIT
                  OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  if(EE_FOUND_LLVM_COMMIT AND NOT EE_FOUND_LLVM_COMMIT STREQUAL EE_PINNED_LLVM_COMMIT)
    message(WARNING "LLVM is at ${EE_FOUND_LLVM_COMMIT}, but LLVM_COMMIT pins "
                    "${EE_PINNED_LLVM_COMMIT}. Expect API breakage.")
  endif()
endif()

set(LLVM_RUNTIME_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/bin)
set(LLVM_LIBRARY_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/lib)
set(MLIR_BINARY_DIR ${CMAKE_BINARY_DIR})

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")

# LLVM_DEFINITIONS is a space-separated string; split it before
# HandleLLVMOptions overwrites it.
separate_arguments(LLVM_DEFINITIONS_LIST NATIVE_COMMAND ${LLVM_DEFINITIONS})
add_definitions(${LLVM_DEFINITIONS_LIST})

include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)

# lit and FileCheck come from the LLVM build tree.
if(NOT LLVM_EXTERNAL_LIT AND EXISTS "${LLVM_TOOLS_BINARY_DIR}/llvm-lit")
  set(LLVM_EXTERNAL_LIT "${LLVM_TOOLS_BINARY_DIR}/llvm-lit")
endif()
set(LLVM_LIT_ARGS "-sv" CACHE STRING "Default options for lit")

set(EE_SOURCE_DIR ${PROJECT_SOURCE_DIR})
set(EE_BINARY_DIR ${PROJECT_BINARY_DIR})

include_directories(${LLVM_INCLUDE_DIRS})
include_directories(${MLIR_INCLUDE_DIRS})
include_directories(${EE_SOURCE_DIR}/include)
include_directories(${EE_BINARY_DIR}/include)
link_directories(${LLVM_BUILD_LIBRARY_DIR})

add_subdirectory(include)
add_subdirectory(lib)
add_subdirectory(tools)
add_subdirectory(test)
