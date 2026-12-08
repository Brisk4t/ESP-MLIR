# -*- Python -*-
# lit configuration for the ee compiler tests. Each test file states its own
# commands in `// RUN:` lines, usually a tool piped into FileCheck, which
# compares the output against the file's `// CHECK:` lines.

import os
import shutil

import lit.formats
from lit.llvm import llvm_config

config.name = "EE"
# Run the RUN: lines as shell commands.
config.test_format = lit.formats.ShTest()
# Files treated as tests: .mlir inputs and .test files that don't have one.
config.suffixes = [".mlir", ".test"]

config.test_source_root = os.path.dirname(__file__)
config.test_exec_root = os.path.join(config.ee_obj_root, "test")

llvm_config.with_system_environment(["HOME", "INCLUDE", "LIB", "TMP", "TEMP"])
# Standard substitutions such as %s (this test file) and %t (a temp path).
llvm_config.use_default_substitutions()

# Files in the test directory that are not tests.
config.excludes = ["Inputs", "CMakeLists.txt", "lit.cfg.py", "lit.site.cfg.py"]

# Make the tools in RUN: lines resolve to this build's binaries (and LLVM's
# FileCheck), not whatever happens to be on PATH.
tool_dirs = [os.path.join(config.ee_obj_root, "bin"), config.llvm_tools_dir]
llvm_config.with_environment("PATH", config.llvm_tools_dir, append_path=True)
# mlir-opt, mlir-translate and llc are upstream's, from the LLVM build; the
# tests use them to lower generated kernels to host code.
llvm_config.add_tool_substitutions(
    ["ee-opt", "ee-translate", "ee-kernelgen", "mlir-opt", "mlir-translate", "llc"],
    tool_dirs,
)

# The repository root, for tests that build the C reference kernels
# (benchmarker/main/kernels/).
config.substitutions.append(
    ("%repo_root", os.path.dirname(os.path.dirname(config.test_source_root)))
)

# A host C compiler, for tests that run generated kernels against the C
# reference. Without one, those tests are reported as UNSUPPORTED.
host_cc = shutil.which("clang") or shutil.which("cc")
if host_cc:
    config.available_features.add("host-cc")
    config.substitutions.append(("%host_cc", host_cc))
