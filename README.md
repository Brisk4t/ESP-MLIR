# ESP-MLIR

An MLIR compiler that generates ESP32-S3 vector (PIE, `ee.*`) kernels. Its
output is two files:

- `ee_kernels.S`: the kernels, as assembly the ESP-IDF toolchain accepts
- `ee_kernels.h`: their C declarations, with each buffer's shape

Add both to any ESP-IDF project. That project doesn't need MLIR or anything
else from this repository.

```text
compiler/      the MLIR compiler: kernel builders → passes → .S and .h
benchmarker/   ESP-IDF firmware that checks and times the kernels on a board
```

The compiler runs on its own. The benchmarker is there to measure its output
against plain C and hand-written PIE assembly.

## Generate the kernels

You need CMake, Ninja, a C++17 compiler, and LLVM with MLIR built at the
commit in `compiler/LLVM_COMMIT`:

```sh
git clone https://github.com/llvm/llvm-project ~/llvm-project
git -C ~/llvm-project checkout $(cat compiler/LLVM_COMMIT)
cmake -G Ninja -S ~/llvm-project/llvm -B ~/llvm-project/build \
  -DLLVM_ENABLE_PROJECTS=mlir -DLLVM_TARGETS_TO_BUILD=Native \
  -DCMAKE_BUILD_TYPE=Release -DLLVM_ENABLE_ASSERTIONS=ON
ninja -C ~/llvm-project/build
```

Then, from this repository's root:

```sh
cmake -G Ninja -S compiler -B compiler/build \
  -DMLIR_DIR=$HOME/llvm-project/build/lib/cmake/mlir \
  -DCMAKE_BUILD_TYPE=Release
ninja -C compiler/build check-ee        # build, and run the tests

compiler/build/bin/ee-kernelgen --emit=asm    -o ee_kernels.S
compiler/build/bin/ee-kernelgen --emit=header -o ee_kernels.h
```

## The kernels

| kernel | computes |
|---|---|
| `ee_dwconv3x3_s2_o17_w40_c128` | depthwise 3x3 conv, stride 2: float `[35][40][128]` → `[17][20][128]` |
| `ee_dwconv3x3_s2_o8_w20_c128` | the same: `[17][20][128]` → `[8][10][128]` |
| `ee_dwconv9_t25_c512` | 9-tap depthwise conv along time, float `[25][512]` |
| `ee_q8_block_dots_r16_g4` | 128-term int8 dot products, 16 rows × 4 groups |
| `ee_silu` | `x *= sigmoid(x)` in place, any length |
| `ee_sigmoid_gate` | `output *= sigmoid(gate)` in place, any length |

The first four are fixed to the shape in their name. To generate other
shapes, change the list in `compiler/tools/ee-kernelgen/main.cpp`;
[compiler/README.md](compiler/README.md) covers that and adding a new kernel.

## Use them in a project

Add the `.S` to your component's `SRCS`, include the header, and call:

```c
#include "ee_kernels.h"

static float data[256];

ee_silu(data, 256);
```

- Buffers are dense and row-major. All except `ee_silu`'s and
  `ee_sigmoid_gate`'s must be 16-byte aligned: the vector loads and stores
  ignore an address's low 4 bits, so a misaligned buffer gives wrong results,
  not a crash.
- Each kernel runs on the calling core and is placed in IRAM.
- The header has no `extern "C"`, so wrap the `#include` in one from C++.

## Measure them on a board

See [benchmarker/README.md](benchmarker/README.md).

## License

Apache 2.0, see [LICENSE](LICENSE). The C reference kernels in
`benchmarker/main/kernels/` are modified from Apache 2.0 code by Andris
Gauracs.
