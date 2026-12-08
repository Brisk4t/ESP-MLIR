# ee compiler

Generates ESP32-S3 PIE (`ee.*`) kernels as a `.S` file and a C header:

```text
kernel builder (C++)      named linalg ops at fixed sizes          lib/Kernels/
  → tile + vectorize      upstream tiling and vectorization        esppie-vectorize
  → buffers               upstream one-shot-bufferize, cleanups    lib/Transforms/Pipeline.cpp
  → esppie                vector / scalar ops → PIE instructions   esppie-lower-vector
  → registers             virtual → physical registers             esppie-assign-registers
  → .S                    assembly printer                         esppie-to-asm
```

The whole pipeline runs for four kernels: two 3x3 stride-2 depthwise convs
(`ref_conv3x3_s2`), a 9-tap depthwise conv (`ref_dwconv9`), and an int8
matmul's inner loop (`ref_q8_block_dots`: one frame's 128-term
int8 dots against a block of decoded weight rows, in `ee.vmulas.s8.accx`).
`ee-kernelgen --emit=asm` writes assembly the ESP-IDF assembler accepts, and
`--emit=header` the C declarations for it.

Two more, the SiLU and the sigmoid gate (`ee_silu`, `ee_sigmoid_gate`,
`lib/Kernels/Silu.cpp`), are built in esppie directly rather than linalg:
their time goes to waiting on the scalar FPU's exp and divide, so the
builder writes the instructions in its own order, one element's divide
interleaved with the next one's exp, and only register assignment runs
after it. They give the C reference's results bit for bit, checked on the
host by running their assembly (`test/ee-kernelgen/silu-matches-reference.test`).

Up to "buffers", the output is bit-identical to the C reference in
`../benchmarker/main/kernels`, checked on the host by
`test/ee-kernelgen/dwconv3x3-matches-reference.test`,
`dwconv9-matches-reference.test` and `q8-block-dots-matches-reference.test`
(for the dots, exactly equal to the integer sums). The PIE half, from "esppie" on, is checked
by its own tests, but only the board can run the assembly: `../benchmarker`
times it and compares its outputs with the C (its `mlir` rows).

## Layout

```text
include/EsPie/      TableGen dialect, op and pass definitions; headers
lib/Dialect/        esppie dialect
lib/Kernels/        kernel builders: each kernel as named linalg ops, built with op builders
lib/Transforms/     the passes, and Pipeline.cpp, which orders them with the upstream ones
lib/Target/         esppie-to-asm assembly printer, and the C header printer
tools/ee-kernelgen  calls the kernel builders, runs the pipeline, writes .S (and .h)
tools/ee-opt        runs passes, or the whole pipeline, on .mlir files
tools/ee-translate  esppie IR → .S
test/               lit and FileCheck tests
```

## Build

The project builds against the LLVM commit pinned in `LLVM_COMMIT`. LLVM
must be built with `-DLLVM_ENABLE_PROJECTS=mlir`. From the repository root:

```sh
cmake -G Ninja -S compiler -B compiler/build \
  -DMLIR_DIR=$HOME/llvm-project/build/lib/cmake/mlir \
  -DCMAKE_BUILD_TYPE=Release
ninja -C compiler/build check-ee
```

## Looking at each stage

```sh
ee-kernelgen --emit=linalg                  # the builders' IR, before any pass
ee-kernelgen --emit=vector                  # vector code on buffers, before esppie
ee-kernelgen                                # after the pipeline
ee-kernelgen --emit=asm -o kernels.S        # the ESP32-S3 assembly
ee-kernelgen --emit=header -o kernels.h     # C declarations of the kernels in it
ee-kernelgen --mlir-print-ir-after-all      # after every pass
ee-kernelgen --emit=linalg | ee-opt -esppie-vectorize   # one pass at a time
ee-kernelgen --emit=linalg | ee-opt -esppie-pipeline    # the whole pipeline
```

## Adding a kernel

For another shape of an existing kernel, add a line to the list in
`tools/ee-kernelgen/main.cpp`. For a new one:

1. Write a builder in `lib/Kernels/`: named linalg ops at a fixed size and
   layout. Declare it in `include/EsPie/Kernels.h` and call it from
   `ee-kernelgen`.
2. If the linalg op is new, give it tile sizes in `Vectorize.cpp`, and check
   the result with `ee-kernelgen --emit=vector`.
3. Check that against plain C on the host, as
   `test/ee-kernelgen/dwconv9-matches-reference.test` does.
4. Add any instructions it needs to `EsPieOps.td`, and print them in
   `EsPieAsmEmitter.cpp`.
5. Lower its vector ops in `LowerVector.cpp`.
6. Generate the assembly, then check and time it on a board with
   `../benchmarker`.

## Status

| Stage | File | State |
|---|---|---|
| Kernel builders | `lib/Kernels/DepthwiseConv3x3.cpp`, `DepthwiseConv9.cpp`, `Q8BlockDots.cpp` | 3x3 stride-2 depthwise conv (`linalg.depthwise_conv_2d_nhwc_hwc`), interior chunks of an image; 9-tap depthwise conv over a 25-frame sequence (`linalg.depthwise_conv_1d_nwc_wc`); int8 block dots for a full block of 16 rows × 4 groups (`linalg.contract`, i8 × i8 → i32); `Silu.cpp` writes esppie itself (see above) |
| Tile + vectorize | `lib/Transforms/Vectorize.cpp` | Done: 1 output pixel or frame × 8 channels per tile, one tap row (3x3) or tap (dwconv9) per loop iteration; for the dots, 1 row × 1 group per tile, its 128-term dot whole |
| Buffers + cleanups | `lib/Transforms/Pipeline.cpp`, `ForwardStores.cpp` | Done: in place, no allocations or copies; sums stay in registers per pixel |
| esppie dialect | `include/EsPie/EsPieDialect.td`, `EsPieOps.td`, `lib/Dialect/EsPieDialect.cpp` | Register types (a, f, q, and the special registers); the ops these kernels need: `ee.ldf.128` / `ee.stf.128` (`.ip`, `.xp`), `madd.s`, `wfr`, `movi`, `mov`, `add`, `addi`, `slli`, `l32i`, `s32i`, and the loops `loopnez` / `bnez_loop`; and the PIE instruction set from the TRM, of which the dots use `ee.vld.128`, `ee.vmulas.s8.accx` (plain and `.ld.ip` / `.ld.xp`), `ee.zero.accx` and `rur.accx_0`; and the scalar float instructions the sigmoid kernels use (`lsi` / `ssi`, `mul.s`, `add.s`, `sub.s`, `const.s`, `trunc.s`, `float.s`, `movgez.s`, `mov.s`, `neg.s`, the divide's `div0.s` … `divn.s`), with `and` and `min` |
| vector → esppie | `lib/Transforms/LowerVector.cpp` | Done for these kernels: one pointer per access stream, moved by post-increments; each 4-float quarter loaded right before its `madd.s`; an int8 dot software pipelined 16 lanes at a time as in `pie_q8_block_dots`, its sum stored with `s32i`; innermost loop → `loopnez`, outer loops → `bnez_loop`. Needs loops from 0 with constant bounds, f32 or i8 rows in whole 16-byte accesses (or single i32 results), static strides, constants that fit `movi` + `slli` |
| Register assignment | `lib/Transforms/AssignRegisters.cpp` | Done: one pass in program order; tied operands and loop-carried values share a register, with copies (`esppie.mov`, `mv.qr`, `mov.s`) where needed; a loop-carried value written in place takes its register from the op that started its chain. No spilling: running out is an error |
| Assembly printer | `lib/Target/EsPieAsmEmitter.cpp` | Done: one instruction per op, a label per loop; fails on any op it can't print or any unassigned register |
| C header | `lib/Target/EsPieHeaderEmitter.cpp` | Done: one declaration per kernel, from the builders' IR (`--emit=header`); `float`, `int8_t` and `int32_t` buffers, or the C types an esppie-built kernel's arguments carry |
