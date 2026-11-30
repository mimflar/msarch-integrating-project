#ifndef UTILS_H
#define UTILS_H

#include <stdio.h>

/*
A result passes if no element differs from the sequential result by more
than RELATIVE_TOLERANCE times the largest magnitude in the sequential result.
Adding the same products in a different order changes the result by about
3e-6 of that magnitude at 2048 x 2048, so 1e-4 leaves a wide margin.
*/
#define RELATIVE_TOLERANCE 1e-4

// Each timed sample repeats the multiplication until it lasts at least this long.
#define MIN_SAMPLE_SECONDS 0.02

// Most sizes accepted on the command line, and the largest size (size * size must fit in an int).
#define MAX_SIZES 32
#define MAX_MATRIX_SIZE 46340

// The signature shared by all the multiplication functions.
typedef void (*matmul_fn)(float *A, float *B, float *C, int size);

// What the benchmark programs read from the command line: [--csv FILE] [size ...]
typedef struct {
    int sizes[MAX_SIZES];
    int num_sizes;
    const char *csv_path; // NULL when there is no --csv
} options;

// Space for one size x size matrix.
float *new_matrix(int size);

// Random values between -1 and 1.
void fill_random(float *matrix, int count);

// Largest |C_actual - C_seq| divided by the largest |C_seq|, or NaN if C_actual
// has a NaN. If worst is not NULL, it gets the index of that element.
double relative_error(float *C_seq, float *C_actual, int size, long *worst);

// Returns 1 if relative_error is within RELATIVE_TOLERANCE, else prints the worst element and returns 0.
int verify_correctness(float *C_seq, float *C_actual, int size);

// Timed samples per measurement: 5, or 3 for sizes of 2048 and up, where one
// multiplication can take many seconds.
int samples_for_size(int size);

// Average wall-clock seconds per multiplication over the given number of samples.
double average_time(matmul_fn matmul, float *A, float *B, float *C, int size, int samples);

// Fills opts from the command line, using default_sizes when no sizes are given.
// Returns 1, or 0 after printing how to use the program.
int read_options(int argc, char **argv, const int *default_sizes, int num_defaults, options *opts);

// Creates the CSV file and writes its header. Returns NULL, after printing why, if it cannot.
FILE *open_csv(const char *path);

// Adds one result to the CSV file. Does nothing if csv is NULL.
void write_csv_row(FILE *csv, const char *implementation, int size, int tile, double seconds);

#endif
