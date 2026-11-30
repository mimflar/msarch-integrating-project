#include <limits.h>
#include "matmul.h"

#if MATMUL_TILE_SIZE <= 0 || MATMUL_TILE_SIZE % 4 != 0 || MATMUL_TILE_SIZE > INT_MAX
#error "The NEON tile size must be a positive multiple of 4 that fits in an int."
#endif

/*
4x4 register-blocked assembly micro-kernel. Adds A[row..row+3][k_begin..k_end-1]
x B[k_begin..k_end-1][col..col+3] to the 4x4 block of C at (row, col).
Needs k_end > k_begin.
*/
static inline __attribute__((always_inline))
void kernel_4x4(float *A, float *B, float *C, int size, int row, int col, int k_begin, int k_end)
{
    // pointers for a 4x4 block of C
    float *c_ptr0 = &C[(row + 0) * size + col];
    float *c_ptr1 = &C[(row + 1) * size + col];
    float *c_ptr2 = &C[(row + 2) * size + col];
    float *c_ptr3 = &C[(row + 3) * size + col];

    // pointers for 4 rows of A
    float *a_ptr0 = &A[(row + 0) * size + k_begin];
    float *a_ptr1 = &A[(row + 1) * size + k_begin];
    float *a_ptr2 = &A[(row + 2) * size + k_begin];
    float *a_ptr3 = &A[(row + 3) * size + k_begin];

    // pointer for 1 row of B
    float *b_ptr = &B[k_begin * size + col];

    long k_iters = k_end - k_begin;
    long b_stride = size * sizeof(float); // bytes to jump down one row in B

    __asm__ volatile (
        // load the 4x4 block of C into accumulators v16-v19
        "ld1 {v16.4s}, [%[c0]] \n"
        "ld1 {v17.4s}, [%[c1]] \n"
        "ld1 {v18.4s}, [%[c2]] \n"
        "ld1 {v19.4s}, [%[c3]] \n"

        "1: \n" // inner loop start (register reuse)

        // load 4 elements of B into v0, then move pointer down one row
        "ld1 {v0.4s}, [%[b]] \n"
        "add %[b], %[b], %[b_stride] \n"

        // load 1 scalar of A, broadcast to 4 lanes, increment pointer by 4 bytes
        "ld1r {v1.4s}, [%[a0]], #4 \n"
        "ld1r {v2.4s}, [%[a1]], #4 \n"
        "ld1r {v3.4s}, [%[a2]], #4 \n"
        "ld1r {v4.4s}, [%[a3]], #4 \n"

        // multipl-add (accum into C registers)
        "fmla v16.4s, v0.4s, v1.4s \n"
        "fmla v17.4s, v0.4s, v2.4s \n"
        "fmla v18.4s, v0.4s, v3.4s \n"
        "fmla v19.4s, v0.4s, v4.4s \n"

        // decrement tile counter, branch if not zero
        "subs %[iters], %[iters], #1 \n"
        "b.ne 1b \n"

        // store accumulated 4x4 C block back to memory
        "st1 {v16.4s}, [%[c0]] \n"
        "st1 {v17.4s}, [%[c1]] \n"
        "st1 {v18.4s}, [%[c2]] \n"
        "st1 {v19.4s}, [%[c3]] \n"

        // inputs & outputs
        : [a0] "+r" (a_ptr0), [a1] "+r" (a_ptr1), [a2] "+r" (a_ptr2), [a3] "+r" (a_ptr3),
          [b] "+r" (b_ptr), [iters] "+r" (k_iters)
        : [c0] "r" (c_ptr0), [c1] "r" (c_ptr1), [c2] "r" (c_ptr2), [c3] "r" (c_ptr3),
          [b_stride] "r" (b_stride)
        : "v0", "v1", "v2", "v3", "v4", "v16", "v17", "v18", "v19", "memory", "cc"
    );
}

/*
8x8 micro-kernel for the larger-kernel experiment. The 8x8 block of C stays
in v16-v31, two registers per row. Each loaded element of B is used 8 times
instead of 4, and the 16 independent fmla chains are enough to hide the
4-cycle fmla latency. Needs k_end > k_begin.
*/
static inline __attribute__((always_inline))
void kernel_8x8(float *A, float *B, float *C, int size, int row, int col, int k_begin, int k_end)
{
    // pointers for 8 rows of A
    float *a_ptr0 = &A[(row + 0) * size + k_begin];
    float *a_ptr1 = &A[(row + 1) * size + k_begin];
    float *a_ptr2 = &A[(row + 2) * size + k_begin];
    float *a_ptr3 = &A[(row + 3) * size + k_begin];
    float *a_ptr4 = &A[(row + 4) * size + k_begin];
    float *a_ptr5 = &A[(row + 5) * size + k_begin];
    float *a_ptr6 = &A[(row + 6) * size + k_begin];
    float *a_ptr7 = &A[(row + 7) * size + k_begin];

    // pointer for 8 elements of one row of B, and the top-left of the 8x8 block of C
    float *b_ptr = &B[k_begin * size + col];
    float *c_ptr = &C[row * size + col];
    float *c_row; // walks down the 8 rows of the C block

    long k_iters = k_end - k_begin;
    long stride = size * sizeof(float); // bytes to jump down one row

    __asm__ volatile (
        // load the 8x8 block of C into accumulators v16-v31, two registers per row
        "mov %[c_row], %[c] \n"
        "ld1 {v16.4s, v17.4s}, [%[c_row]], %[stride] \n"
        "ld1 {v18.4s, v19.4s}, [%[c_row]], %[stride] \n"
        "ld1 {v20.4s, v21.4s}, [%[c_row]], %[stride] \n"
        "ld1 {v22.4s, v23.4s}, [%[c_row]], %[stride] \n"
        "ld1 {v24.4s, v25.4s}, [%[c_row]], %[stride] \n"
        "ld1 {v26.4s, v27.4s}, [%[c_row]], %[stride] \n"
        "ld1 {v28.4s, v29.4s}, [%[c_row]], %[stride] \n"
        "ld1 {v30.4s, v31.4s}, [%[c_row]], %[stride] \n"

        "1: \n"
        // load 8 elements of B into v0-v1, then move the pointer down one row
        "ld1 {v0.4s, v1.4s}, [%[b]], %[stride] \n"

        // rows 0-3: broadcast one element of A per row, multiply-add into 2 registers each
        "ld1r {v2.4s}, [%[a0]], #4 \n"
        "ld1r {v3.4s}, [%[a1]], #4 \n"
        "ld1r {v4.4s}, [%[a2]], #4 \n"
        "ld1r {v5.4s}, [%[a3]], #4 \n"
        "fmla v16.4s, v0.4s, v2.4s \n"
        "fmla v17.4s, v1.4s, v2.4s \n"
        "fmla v18.4s, v0.4s, v3.4s \n"
        "fmla v19.4s, v1.4s, v3.4s \n"
        "fmla v20.4s, v0.4s, v4.4s \n"
        "fmla v21.4s, v1.4s, v4.4s \n"
        "fmla v22.4s, v0.4s, v5.4s \n"
        "fmla v23.4s, v1.4s, v5.4s \n"

        // rows 4-7 (v2 and v3 are reused; the core renames them)
        "ld1r {v6.4s}, [%[a4]], #4 \n"
        "ld1r {v7.4s}, [%[a5]], #4 \n"
        "ld1r {v2.4s}, [%[a6]], #4 \n"
        "ld1r {v3.4s}, [%[a7]], #4 \n"
        "fmla v24.4s, v0.4s, v6.4s \n"
        "fmla v25.4s, v1.4s, v6.4s \n"
        "fmla v26.4s, v0.4s, v7.4s \n"
        "fmla v27.4s, v1.4s, v7.4s \n"
        "fmla v28.4s, v0.4s, v2.4s \n"
        "fmla v29.4s, v1.4s, v2.4s \n"
        "fmla v30.4s, v0.4s, v3.4s \n"
        "fmla v31.4s, v1.4s, v3.4s \n"

        // decrement the counter, branch if not zero
        "subs %[iters], %[iters], #1 \n"
        "b.ne 1b \n"

        // store the 8x8 block of C back to memory
        "mov %[c_row], %[c] \n"
        "st1 {v16.4s, v17.4s}, [%[c_row]], %[stride] \n"
        "st1 {v18.4s, v19.4s}, [%[c_row]], %[stride] \n"
        "st1 {v20.4s, v21.4s}, [%[c_row]], %[stride] \n"
        "st1 {v22.4s, v23.4s}, [%[c_row]], %[stride] \n"
        "st1 {v24.4s, v25.4s}, [%[c_row]], %[stride] \n"
        "st1 {v26.4s, v27.4s}, [%[c_row]], %[stride] \n"
        "st1 {v28.4s, v29.4s}, [%[c_row]], %[stride] \n"
        "st1 {v30.4s, v31.4s}, [%[c_row]], %[stride] \n"

        : [a0] "+r" (a_ptr0), [a1] "+r" (a_ptr1), [a2] "+r" (a_ptr2), [a3] "+r" (a_ptr3),
          [a4] "+r" (a_ptr4), [a5] "+r" (a_ptr5), [a6] "+r" (a_ptr6), [a7] "+r" (a_ptr7),
          [b] "+r" (b_ptr), [iters] "+r" (k_iters), [c_row] "=&r" (c_row)
        : [c] "r" (c_ptr), [stride] "r" (stride)
        : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "memory", "cc"
    );
}

/*
Rows [row_begin, row_end) of C, columns up to the last multiple of 4: one row
at a time, 4 columns per NEON instruction, in the i-k-j order of matmul_seq.
C is loaded and stored around every multiply-add.
*/
static void simd_rows(float *A, float *B, float *C, int size, int row_begin, int row_end)
{
    long col_iters = size / 4; // groups of 4 columns
    if (col_iters == 0)
        return;

    for (int row = row_begin; row < row_end; row++) {
        for (int inner = 0; inner < size; inner++) {
            float *a_ptr = &A[row * size + inner];
            float *b_ptr = &B[inner * size]; // row "inner" of B
            float *c_ptr = &C[row * size];   // row "row" of C
            long iters = col_iters;

            __asm__ volatile (
                // load 1 scalar of A, broadcast to 4 lanes
                "ld1r {v1.4s}, [%[a]] \n"

                "1: \n"
                // load 4 elements of B and 4 of C, then move B on by 16 bytes
                "ld1 {v0.4s}, [%[b]], #16 \n"
                "ld1 {v16.4s}, [%[c]] \n"

                "fmla v16.4s, v0.4s, v1.4s \n"

                // store C straight back (no register reuse), then move C on by 16 bytes
                "st1 {v16.4s}, [%[c]], #16 \n"

                "subs %[iters], %[iters], #1 \n"
                "b.ne 1b \n"

                : [b] "+r" (b_ptr), [c] "+r" (c_ptr), [iters] "+r" (iters)
                : [a] "r" (a_ptr)
                : "v0", "v1", "v16", "memory", "cc"
            );
        }
    }
}

/*
The last size % 4 columns of C (at most 3), for every row. Each element is a
dot product over the whole k range, in the same order as matmul_seq. The up to
3 sums are independent, so their multiply-adds overlap, and the loop is long
instead of the 1-3 iterations a row-by-row cleanup would give.
*/
static void scalar_last_columns(float *A, float *B, float *C, int size)
{
    int first = (size / 4) * 4;
    int width = size - first; // 0 to 3 columns
    if (width == 0)
        return;

    for (int row = 0; row < size; row++) {
        float sum0 = 0, sum1 = 0, sum2 = 0;
        float *b = &B[first]; // the first leftover column, starting at row 0 of B
        for (int inner = 0; inner < size; inner++, b += size) {
            float a_value = A[row * size + inner];
            sum0 += a_value * b[0];
            if (width > 1)
                sum1 += a_value * b[1];
            if (width > 2)
                sum2 += a_value * b[2];
        }
        C[row * size + first] = sum0;
        if (width > 1)
            C[row * size + first + 1] = sum1;
        if (width > 2)
            C[row * size + first + 2] = sum2;
    }
}

/*
handwritten arm64 neon + cache tiling implementation, shared by
matmul_simd_tiled and matmul_simd_reuse. tile_size must be a positive
multiple of 4. A tile at least as big as the matrix turns tiling off.
*/
static inline __attribute__((always_inline))
void matmul_simd_blocked(float *A, float *B, float *C, int size, int tile_size)
{
    int size4 = (size / 4) * 4; // largest multiple of 4

    // init C to zero
    for (int i = 0; i < size * size; i++) C[i] = 0;

    // cache tiling - outer loops traverse matrices in blocks
    for (int rb = 0; rb < size4; rb += tile_size) {
        int r_end = (rb + tile_size < size4) ? rb + tile_size : size4;

        for (int cb = 0; cb < size4; cb += tile_size) {
            int c_end = (cb + tile_size < size4) ? cb + tile_size : size4;

            for (int ib = 0; ib < size; ib += tile_size) {
                int i_end = (ib + tile_size < size) ? ib + tile_size : size;

                // 4x4 register-blocked assembly micro-kernel
                for (int row = rb; row < r_end; row += 4)
                    for (int col = cb; col < c_end; col += 4)
                        kernel_4x4(A, B, C, size, row, col, ib, i_end);
            }
        }
    }

    // leftovers: the last size % 4 rows with NEON, then the last size % 4 columns
    simd_rows(A, B, C, size, size4, size);
    scalar_last_columns(A, B, C, size);
}

void matmul_simd_tiled(float *A, float *B, float *C, int size)
{
    matmul_simd_blocked(A, B, C, size, MATMUL_TILE_SIZE);
}

/*
Same 4x4 register-blocked kernel, but the whole matrix is one tile:
each 4x4 block of C runs the full k loop, with no cache tiling.
*/
void matmul_simd_reuse(float *A, float *B, float *C, int size)
{
    matmul_simd_blocked(A, B, C, size, (size / 4) * 4 + 4);
}

/*
NEON without register reuse or tiling: the i-k-j loop of matmul_seq, 4 columns
per instruction. Like the sequential version, it loads and stores C around
every multiply-add.
*/
void matmul_simd_vector_only(float *A, float *B, float *C, int size)
{
    // init C to zero
    for (int i = 0; i < size * size; i++) C[i] = 0;

    simd_rows(A, B, C, size, 0, size);
    scalar_last_columns(A, B, C, size);
}

/*
Larger-kernel experiment: the tiling of matmul_simd_tiled around the 8x8
kernel. Tiles are rounded down to a multiple of 8 so they hold whole blocks.
*/
void matmul_simd_tiled_8x8(float *A, float *B, float *C, int size)
{
    int tile_size = MATMUL_TILE_SIZE >= 8 ? MATMUL_TILE_SIZE / 8 * 8 : 8;
    int size8 = (size / 8) * 8; // largest multiple of 8
    int size4 = (size / 4) * 4; // largest multiple of 4

    // init C to zero
    for (int i = 0; i < size * size; i++) C[i] = 0;

    for (int rb = 0; rb < size8; rb += tile_size) {
        int r_end = (rb + tile_size < size8) ? rb + tile_size : size8;

        for (int cb = 0; cb < size8; cb += tile_size) {
            int c_end = (cb + tile_size < size8) ? cb + tile_size : size8;

            for (int ib = 0; ib < size; ib += tile_size) {
                int i_end = (ib + tile_size < size) ? ib + tile_size : size;

                for (int row = rb; row < r_end; row += 8)
                    for (int col = cb; col < c_end; col += 8)
                        kernel_8x8(A, B, C, size, row, col, ib, i_end);
            }
        }
    }

    // when size % 8 is 4 to 7, a 4-column strip is left next to the 8x8 blocks
    if (size8 < size4)
        for (int row = 0; row < size8; row += 4)
            kernel_4x4(A, B, C, size, row, size8, 0, size);

    // leftovers: the last rows with NEON, then the last size % 4 columns
    simd_rows(A, B, C, size, size8, size);
    scalar_last_columns(A, B, C, size);
}
