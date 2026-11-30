#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "utils.h"

// space for one size x size matrix.
float *new_matrix(int size)
{
    return malloc(sizeof(float) * size * size);
}

// random values between -1 and 1.
void fill_random(float *matrix, int count)
{
    for (int i = 0; i < count; i++)
        matrix[i] = (float)((double)rand() / RAND_MAX * 2.0 - 1.0);
}

/*
Errors are measured against the largest |C_seq|, not against each element.
Rounding errors grow with the size of the products being added, so an element
that happens to be close to zero can be off by much more than its own size.
*/
double relative_error(float *C_seq, float *C_actual, int size, long *worst)
{
    long count = (long)size * size;
    double scale = 0;
    for (long i = 0; i < count; i++)
        scale = fmax(scale, fabs(C_seq[i]));
    if (scale == 0)
        scale = 1; // all-zero reference: compare absolute differences

    double max_error = 0;
    long max_index = 0;
    for (long i = 0; i < count; i++) {
        double error = fabs((double)C_actual[i] - C_seq[i]) / scale;
        if (!(error <= max_error)) { // larger, or NaN
            max_error = error;
            max_index = i;
            if (isnan(error))
                break;
        }
    }
    if (worst)
        *worst = max_index;
    return max_error;
}

int verify_correctness(float *C_seq, float *C_actual, int size)
{
    long worst;
    double error = relative_error(C_seq, C_actual, size, &worst);
    if (error <= RELATIVE_TOLERANCE) // false for NaN
        return 1;
    printf("Mismatch at row %ld, col %ld: Seq=%f, Actual=%f (relative error %.2e, limit %.0e)\n",
           worst / size, worst % size, C_seq[worst], C_actual[worst], error, RELATIVE_TOLERANCE);
    return 0;
}

int samples_for_size(int size)
{
    return size >= 2048 ? 3 : 5;
}

/*
Wall-clock seconds for `calls` multiplications in a row, from CLOCK_MONOTONIC_RAW,
which ticks every 42 ns on Apple Silicon. On macOS, CLOCK_MONOTONIC and clock()
only tick once per microsecond.
*/
static double time_calls(matmul_fn matmul, float *A, float *B, float *C, int size, long calls)
{
    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC_RAW, &start);
    for (long call = 0; call < calls; call++)
        matmul(A, B, C, size);
    clock_gettime(CLOCK_MONOTONIC_RAW, &end);
    return (double)(end.tv_sec - start.tv_sec) + (double)(end.tv_nsec - start.tv_nsec) * 1e-9;
}

/*
A sample repeats the multiplication until it lasts at least MIN_SAMPLE_SECONDS,
so a 64 x 64 multiplication is timed over hundreds of calls instead of one.
The shorter tries made while finding the number of calls are not counted.
*/
double average_time(matmul_fn matmul, float *A, float *B, float *C, int size, int samples)
{
    long calls = 1;
    double sample = time_calls(matmul, A, B, C, size, calls);
    while (sample < MIN_SAMPLE_SECONDS) {
        // aim a little past the minimum, and at least double the calls on each try
        long needed = sample > 0 ? (long)(calls * MIN_SAMPLE_SECONDS * 1.2 / sample) + 1 : 10 * calls;
        calls = needed > 2 * calls ? needed : 2 * calls;
        sample = time_calls(matmul, A, B, C, size, calls);
    }

    double total = sample / calls;
    for (int i = 1; i < samples; i++)
        total += time_calls(matmul, A, B, C, size, calls) / calls;
    return total / samples;
}

int read_options(int argc, char **argv, const int *default_sizes, int num_defaults, options *opts)
{
    opts->num_sizes = 0;
    opts->csv_path = NULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--csv") == 0 && i + 1 < argc) {
            opts->csv_path = argv[++i];
            continue;
        }
        char *end;
        errno = 0;
        long size = strtol(argv[i], &end, 10);
        if (errno != 0 || end == argv[i] || *end != '\0' || size < 1 || size > MAX_MATRIX_SIZE
            || opts->num_sizes == MAX_SIZES) {
            fprintf(stderr, "usage: %s [--csv FILE] [size ...]\n", argv[0]);
            fprintf(stderr, "Give up to %d sizes, each a whole number from 1 to %d.\n", MAX_SIZES, MAX_MATRIX_SIZE);
            return 0;
        }
        opts->sizes[opts->num_sizes++] = (int)size;
    }

    if (opts->num_sizes == 0) {
        opts->num_sizes = num_defaults < MAX_SIZES ? num_defaults : MAX_SIZES;
        for (int i = 0; i < opts->num_sizes; i++)
            opts->sizes[i] = default_sizes[i];
    }
    return 1;
}

FILE *open_csv(const char *path)
{
    FILE *csv = fopen(path, "w");
    if (!csv) {
        fprintf(stderr, "Cannot write %s: %s\n", path, strerror(errno));
        return NULL;
    }
    fprintf(csv, "implementation,size,tile,seconds,gflops\n");
    return csv;
}

void write_csv_row(FILE *csv, const char *implementation, int size, int tile, double seconds)
{
    if (!csv)
        return;
    fprintf(csv, "%s,%d,%d,%.9f,%.3f\n", implementation, size, tile, seconds,
            2.0 * size * size * size / seconds / 1e9);
    fflush(csv); // keep finished rows if a long run is stopped
}
