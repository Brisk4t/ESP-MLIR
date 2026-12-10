<div align="center">

<h1>
ESP-MLIR
<br>
<sub>An MLIR compiler that generates ESP32-S3 vector PIE kernels.


![MLIRESP](images/MLIRESP.png)



</div>

<div align="center">

<a href="https://www.espressif.com/"><img src="https://img.shields.io/badge/Espressif-E7352C.svg?style=for-the-badge&amp;logo=espressif&amp;logoColor=white&amp;logoSize=auto" alt="Espressif"></a> <a href="https://llvm.org/"><img src="https://img.shields.io/badge/LLVM-262D3A.svg?style=for-the-badge&amp;logo=llvm&amp;logoColor=white&amp;logoSize=auto" alt="LLVM"></a> <a href="https://mlir.llvm.org/"><img src="https://img.shields.io/badge/MLIR-1B466C.svg?style=for-the-badge&amp;logoSize=auto" alt="MLIR"></a> <img src="https://img.shields.io/badge/c++-%2300599C.svg?style=for-the-badge&logo=c%2B%2B&logoColor=white&logoSize=auto" alt="C++"/>  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3776AB.svg?style=for-the-badge&amp;logo=python&amp;logoColor=ffdd54&amp;logoSize=auto" alt="Python"></a>

The ESP32-S3 has vector SIMD instructions for DSP / ML workloads but they are not exposed through the vendor API. The only option to use them is to either write custom assembly or use ESP-DL, the high-level wrapper around it. Even then not all operators are supported through these.

**ESP-MLIR** aims to bridge the gap between the vendor-specific assembly instructions and higher level code (just MLIR dialects right now) by emitting .S and .h files that can be imported into programs with bespoke kernel op requirements. 

</div>


# Results (Preliminary)

Against hand written kernels the MLIR-generated assembly handily beats every operator that can take advantage of the ESP32-S3's vector instructions.

**ESP-MLIR shows a mean improvement of ~3.5x as benchmarked with `/benchmarker`**

More optimized MLIR kernels might fare better, however I'm leaning toward adding Torch-MLIR support so that kernels themselves don't need to be written in MLIR dialects.

![Speedup](images/SpeedUp.png)

## Getting Started

The compiler can output two files:

- `ee_kernels.S`: the kernels, as assembly the ESP-IDF toolchain accepts
- `ee_kernels.h`: their C declarations, with each buffer's shape

```text
compiler/      the MLIR compiler: kernel builders → passes → .S and .h
benchmarker/   ESP-IDF firmware that checks and times the kernels on a board
```

To start benchmarking things, you will need an ESP32-S3, preferably an **N16R8** (16MB QSPI flash and 8MB PSRAM) if you also plan on running a small STT transformer model on it. 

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

compiler/build/bin/ee-kernelgen --emit=asm    -o benchmarker/main/mlir/ee_kernels.S
compiler/build/bin/ee-kernelgen --emit=header -o benchmarker/main/mlir/ee_kernels.h
```

## Benchmarker

A quick benchmarker utility under `/benchmarker` times and displays the ops for a visual comparison reference.

![Benchmarker](/images/Benchmarker.png)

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


See [benchmarker/README.md](benchmarker/README.md).

## License

Apache 2.0, see [LICENSE](LICENSE). The C reference kernels in
`benchmarker/main/kernels/` are modified from Apache 2.0 code by Andris
Gauracs.


## Contributing

ESP-MLIR is an extremely early prototype that I made just to learn more about LLVM and MLIR alongside my university compiler design course. I am NOT an expert. 

Any contributions are welcome and if your PRs are well annotated they might even help me learn! 