/*
Benchmark: sequential, tiled SIMD, the 8x8-kernel experiment, and Apple
Accelerate across matrix sizes.
Correctness tests are in tests/test_matmul.c (make test).
The speedup breakdown is in src/ablation.c (make ablation).

Usage: bench [--csv FILE] [size ...]
*/
#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdlib.h>
#include "matmul.h"
#include "utils.h"

static void matmul_accelerate(float *A, float *B, float *C, int size)
{
    // beta = 0 tells SGEMM to overwrite C with A x B.
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                size, size, size, 1.0f, A, size, B, size, 0.0f, C, size);
}

int main(int argc, char **argv)
{
    /*
    67 and 255 need leftover handling; 68 and 256 are the next multiples of 4.
    1000 and 1100 are near 1024, but their row lengths are not powers of two.
    2048 and 4096 are too big for the caches.
    */
    int default_sizes[] = {64, 67, 68, 128, 255, 256, 512, 1000, 1024, 1100, 2048, 4096};
    options opts;
    if (!read_options(argc, argv, default_sizes, sizeof(default_sizes) / sizeof(default_sizes[0]), &opts))
        return 1;

    FILE *csv = NULL;
    if (opts.csv_path && !(csv = open_csv(opts.csv_path)))
        return 1;

    // Sequential comes first: its result is the reference for the others.
    const struct {
        const char *label;
        matmul_fn matmul;
    } versions[] = {
        {"Sequential", matmul_seq},
        {"SIMD + Tile", matmul_simd_tiled},
        {"SIMD 8x8", matmul_simd_tiled_8x8},
        {"Accelerate", matmul_accelerate},
    };
    int num_versions = sizeof(versions) / sizeof(versions[0]);

    puts("Average wall-clock time per multiplication");
    printf("NEON tile size: %d\n", (int)MATMUL_TILE_SIZE);
    printf("Each time averages 5 samples (3 from 2048 up) of at least %.0f ms each.\n",
           MIN_SAMPLE_SECONDS * 1000);

    int status = 0;
    for (int s = 0; s < opts.num_sizes && status == 0; s++) {
        int size = opts.sizes[s];
        int samples = samples_for_size(size);

        float *A = new_matrix(size);
        float *B = new_matrix(size);
        float *C_seq = new_matrix(size);
        float *C = new_matrix(size);

        if (!A || !B || !C_seq || !C) {
            fprintf(stderr, "Matrix allocation failed at size %d\n", size);
            status = 1;
        } else {
            srand(67);
            fill_random(A, size * size);
            fill_random(B, size * size);
            double gflops_base = 2.0 * size * size * size / 1e9;

            // printed before the work starts, since the largest sizes take minutes
            printf("-----------------------------------------\n");
            printf("Matrix Size : %d x %d\n", size, size);
            fflush(stdout);

            double times[sizeof(versions) / sizeof(versions[0])];
            for (int v = 0; v < num_versions && status == 0; v++) {
                float *result = (v == 0) ? C_seq : C;
                versions[v].matmul(A, B, result, size); // warm-up run
                if (v > 0 && !verify_correctness(C_seq, result, size)) {
                    fprintf(stderr, "%s correctness check failed at size %d\n", versions[v].label, size);
                    status = 1;
                    break;
                }
                times[v] = average_time(versions[v].matmul, A, B, result, size, samples);
                printf("%-11s : %.6f s (%.2f GFLOPS)\n", versions[v].label, times[v], gflops_base / times[v]);
                fflush(stdout);
                write_csv_row(csv, versions[v].label, size, MATMUL_TILE_SIZE, times[v]);
            }
            if (status == 0)
                printf("Speedup     : %.2fx\n", times[0] / times[1]); // SIMD + Tile vs sequential
        }

        free(A);
        free(B);
        free(C_seq);
        free(C);
    }

    if (status == 0)
        printf("-----------------------------------------\n");
    if (csv)
        fclose(csv);
    return status;
}
