/* shapes.h - the shapes the cases run at.
 *
 * The generated kernels are fixed to the shapes ee-kernelgen's main.cpp asks
 * for, so a case with an MLIR kernel must keep matching it. The comments
 * below say which ones those are.
 */
#ifndef SHAPES_H
#define SHAPES_H

/* sequences: [FRAMES][WIDTH] activations (ee_dwconv9_t25_c512) */
#define FRAMES         25
#define WIDTH          512

/* attention: 8 query heads sharing 2 key / value heads */
#define HEADS          8
#define KV_HEADS       2
#define QK_DIM         48
#define V_DIM          64
#define CACHE_POSITION 8        /* the new token's position, for attn_cached */

/* 3x3 stride-2 convs: a 200 x 80 one-channel image fanned out to 128
 * channels, then two depthwise stages, each halving rows and columns */
#define CHANNELS       128
#define IMAGE_ROWS     200
#define IMAGE_COLUMNS  80
#define STAGE1_ROWS    100
#define STAGE1_COLUMNS 40
#define STAGE2_ROWS    50
#define STAGE2_COLUMNS 20
#define STAGE3_COLUMNS 10

/* The cases run one chunk from the middle of the image, so no tap row is
 * missing: stage 1 makes rows [29, 64), stage 2 rows [15, 32) from them
 * (ee_dwconv3x3_s2_o17_w40_c128), stage 3 rows [8, 16) from those
 * (ee_dwconv3x3_s2_o8_w20_c128). */
#define CHUNK1_FIRST   29
#define CHUNK1_ROWS    35
#define CHUNK2_FIRST   15
#define CHUNK2_ROWS    17
#define CHUNK3_FIRST   8
#define CHUNK3_ROWS    8

#endif /* SHAPES_H */
