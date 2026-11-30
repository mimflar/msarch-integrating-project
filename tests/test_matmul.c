/*
Correctness tests (make test).
1. A 2x2 example checked by hand.
2. The relative tolerance accepts rounding-sized differences and rejects
   bigger ones and NaN.
3. Every NEON version vs sequential on small and odd sizes, so the assembly
   kernels and the scalar leftover code all run.
*/
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "matmul.h"
#include "utils.h"

// The full NEON version, the two versions from the speedup breakdown, and the 8x8 experiment.
static const struct {
    const char *name;
    matmul_fn matmul;
} simd_versions[] = {
    {"tiled", matmul_simd_tiled},
    {"reuse", matmul_simd_reuse},
    {"vector only", matmul_simd_vector_only},
    {"tiled 8x8", matmul_simd_tiled_8x8},
};
static const int num_versions = sizeof(simd_versions) / sizeof(simd_versions[0]);

/*
Small example that we can check by hand

[1 2]   [5 6]   [19 22]
[3 4] x [7 8] = [43 50]
*/
int test_small()
{
    float A[4] = {1, 2, 3, 4};
    float B[4] = {5, 6, 7, 8};
    float result[4] = {19, 22, 43, 50};
    float C[4];

    matmul_seq(A, B, C, 2);
    for (int i = 0; i < 4; i++) {
        if (C[i] != result[i]) {
            printf("seq test failed at C[%d]: got %f, want %f\n", i, C[i], result[i]);
            return 0;
        }
    }

    for (int v = 0; v < num_versions; v++) {
        simd_versions[v].matmul(A, B, C, 2);
        for (int i = 0; i < 4; i++) {
            if (C[i] != result[i]) {
                printf("simd (%s) test failed at C[%d]: got %f, want %f\n",
                       simd_versions[v].name, i, C[i], result[i]);
                return 0;
            }
        }
    }
    printf("Small test passed\n");
    return 1;
}

/*
The limit is RELATIVE_TOLERANCE times the largest value in the reference,
which is 100 here.
*/
int test_tolerance()
{
    float expected[4] = {100, -50, 0.5f, 25};
    float actual[4];
    float limit = RELATIVE_TOLERANCE * 100;

    memcpy(actual, expected, sizeof(expected));
    actual[2] += limit / 2;
    if (!(relative_error(expected, actual, 2, NULL) <= RELATIVE_TOLERANCE)) {
        printf("tolerance test failed: a difference of half the limit was rejected\n");
        return 0;
    }

    actual[2] = expected[2] + 10 * limit;
    if (relative_error(expected, actual, 2, NULL) <= RELATIVE_TOLERANCE) {
        printf("tolerance test failed: a difference of 10 times the limit was accepted\n");
        return 0;
    }

    actual[2] = NAN;
    if (relative_error(expected, actual, 2, NULL) <= RELATIVE_TOLERANCE) {
        printf("tolerance test failed: NaN was accepted\n");
        return 0;
    }

    printf("Tolerance test passed\n");
    return 1;
}

/*
Sizes 4 and up have full 4x4 blocks, so the assembly runs.
Odd sizes (5, 7, 67, ...) also run the scalar leftover code.
65 and 129 cross the 64 tile size.
12, 68 and 255 leave a 4-column strip next to the 8x8 blocks.
*/
int test_sizes()
{
    int sizes[] = {1, 3, 4, 5, 7, 8, 11, 12, 16, 31, 32, 33, 63, 64, 65, 67, 68, 128, 129, 255, 256, 257};
    int num_sizes = sizeof(sizes) / sizeof(sizes[0]);

    for (int s = 0; s < num_sizes; s++) {
        int size = sizes[s];
        float *A = new_matrix(size);
        float *B = new_matrix(size);
        float *C_seq = new_matrix(size);
        float *C_simd = new_matrix(size);

        if (!A || !B || !C_seq || !C_simd) {
            printf("allocation failed at size %d\n", size);
            free(A);
            free(B);
            free(C_seq);
            free(C_simd);
            return 0;
        }

        srand(67);
        fill_random(A, size * size);
        fill_random(B, size * size);
        matmul_seq(A, B, C_seq, size);

        int ok = 1;
        for (int v = 0; ok && v < num_versions; v++) {
            simd_versions[v].matmul(A, B, C_simd, size);
            ok = verify_correctness(C_seq, C_simd, size);
            if (!ok)
                printf("size %d failed (%s)\n", size, simd_versions[v].name);
        }

        free(A);
        free(B);
        free(C_seq);
        free(C_simd);

        if (!ok)
            return 0;
    }
    printf("Size tests passed (%d sizes, %d NEON versions)\n", num_sizes, num_versions);
    return 1;
}

int main()
{
    printf("Testing NEON tile size: %d\n", (int)MATMUL_TILE_SIZE);
    if (!test_small() || !test_tolerance() || !test_sizes())
        return 1;
    printf("All tests passed\n");
    return 0;
}
