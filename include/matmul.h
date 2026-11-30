#ifndef MATMUL_H
#define MATMUL_H

#ifndef MATMUL_TILE_SIZE
#define MATMUL_TILE_SIZE 64
#endif

/*
All matrices are size x size, 32-bit floats, row-major.
Every function overwrites C with A x B.
*/

// Sequential baseline, i-k-j order, no SIMD.
void matmul_seq(float *A, float *B, float *C, int size);

// Handwritten ARM64 NEON assembly + cache tiling + 4x4 register block.
void matmul_simd_tiled(float *A, float *B, float *C, int size);

// Larger-kernel experiment: like matmul_simd_tiled, with an 8x8 block of C
// in 16 registers. Tiles are rounded down to a multiple of 8.
void matmul_simd_tiled_8x8(float *A, float *B, float *C, int size);

/*
For the speedup breakdown (make ablation). Each version leaves out some of
the optimizations in matmul_simd_tiled, so the times show what each one adds.
*/

// NEON only: the i-k-j loop of matmul_seq, 4 columns per instruction.
// C is loaded and stored around every multiply-add. No register reuse, no tiling.
void matmul_simd_vector_only(float *A, float *B, float *C, int size);

// NEON + 4x4 register block, without cache tiling.
void matmul_simd_reuse(float *A, float *B, float *C, int size);

#endif
