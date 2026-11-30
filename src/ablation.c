/*
Speedup breakdown (make ablation). Starts from the sequential version and adds
one optimization at a time, to show how much of the speedup each one gives:
  SIMD only         NEON, 4 columns per instruction, in the same i-k-j order as
                    the sequential version. C is loaded and stored around every
                    multiply-add (matmul_simd_vector_only).
  + Register reuse  a 4x4 block of C stays in registers for the whole k loop,
                    without cache tiling (matmul_simd_reuse).
  + Cache tiling    the full version (matmul_simd_tiled).

Usage: ablation [--csv FILE] [size ...]
*/
#include <stdio.h>
#include <stdlib.h>
#include "matmul.h"
#include "utils.h"

int main(int argc, char **argv)
{
    // the same sizes as the benchmark in src/main.c
    int default_sizes[] = {64, 67, 68, 128, 255, 256, 512, 1000, 1024, 1100, 2048, 4096};
    options opts;
    if (!read_options(argc, argv, default_sizes, sizeof(default_sizes) / sizeof(default_sizes[0]), &opts))
        return 1;

    FILE *csv = NULL;
    if (opts.csv_path && !(csv = open_csv(opts.csv_path)))
        return 1;

    const struct {
        const char *label;
        matmul_fn matmul;
    } steps[] = {
        {"SIMD only", matmul_simd_vector_only},
        {"+ Register reuse", matmul_simd_reuse},
        {"+ Cache tiling", matmul_simd_tiled},
    };
    int num_steps = sizeof(steps) / sizeof(steps[0]);

    puts("Speedup breakdown: average wall-clock time per multiplication");
    printf("NEON tile size: %d\n", (int)MATMUL_TILE_SIZE);
    printf("Each time averages 5 samples (3 from 2048 up) of at least %.0f ms each.\n",
           MIN_SAMPLE_SECONDS * 1000);
    puts("Each factor is the speedup over the line above it.");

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
            printf("---------------------------------------------------\n");
            printf("%-16s : %d x %d\n", "Matrix Size", size, size);
            fflush(stdout);

            matmul_seq(A, B, C_seq, size); // warm-up run, and the reference result
            double seq_time = average_time(matmul_seq, A, B, C_seq, size, samples);
            printf("%-16s : %.6f s (%.2f GFLOPS)\n", "Sequential", seq_time, gflops_base / seq_time);
            fflush(stdout);
            write_csv_row(csv, "Sequential", size, MATMUL_TILE_SIZE, seq_time);

            double previous_time = seq_time;
            for (int step = 0; step < num_steps; step++) {
                steps[step].matmul(A, B, C, size); // warm-up run
                if (!verify_correctness(C_seq, C, size)) {
                    fprintf(stderr, "%s correctness check failed at size %d\n", steps[step].label, size);
                    status = 1;
                    break;
                }
                double step_time = average_time(steps[step].matmul, A, B, C, size, samples);
                printf("%-16s : %.6f s (%.2f GFLOPS)  %.2fx\n",
                       steps[step].label, step_time, gflops_base / step_time, previous_time / step_time);
                fflush(stdout);
                write_csv_row(csv, steps[step].label, size, MATMUL_TILE_SIZE, step_time);
                previous_time = step_time;
            }
            if (status == 0)
                printf("%-16s : %.2fx\n", "Total speedup", seq_time / previous_time);
        }

        free(A);
        free(B);
        free(C_seq);
        free(C);
    }

    if (status == 0)
        printf("---------------------------------------------------\n");
    if (csv)
        fclose(csv);
    return status;
}
