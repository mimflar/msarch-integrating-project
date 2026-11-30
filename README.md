# SIMD-Accelerated Matrix Multiplication for Neural-Network Workloads

CSC612M Integrating Project · Group 7

We multiply two square matrices (`C = A × B`) of single-precision floats and compare three implementations.

1. **Sequential.** Plain C loops in `i-k-j` order. The build disables compiler auto-vectorization for this baseline.
2. **SIMD + Tile.** Handwritten ARM64 NEON assembly updates four values per vector instruction. It processes the matrices in cache tiles and keeps a `4 × 4` block of `C` in registers during accumulation. Leftover rows also use NEON, and the last one to three columns use scalar dot products.
3. **Apple Accelerate.** Apple's `cblas_sgemm` provides a library performance reference for the same multiplication.

The benchmark also times **SIMD 8x8**, an experiment with a larger micro-kernel. It uses the same tiling, but keeps an `8 × 8` block of `C` in 16 NEON registers. For the speedup breakdown, two partial NEON versions leave out register reuse and cache tiling, so each optimization can be measured on its own.

## What you need

- A Mac with Apple Silicon (M1 or newer) and macOS 13.3 or newer
- Xcode Command Line Tools. To install them, run:

  ```bash
  xcode-select --install
  ```

## How to run

Run these commands from the project folder.

```bash
make           # build everything into build/
make test      # run the hand-checked case and compare every NEON version with sequential C
make run       # run the benchmark
make ablation  # split the NEON speedup into vectorization, register reuse and tiling
make charts    # draw charts and tables from the results into build/charts/
```

The benchmark checks every version against the sequential result before timing. A result passes if no element differs from the sequential result by more than `1e-4` times the largest value in the sequential result. In practice the NEON results are identical to the sequential ones, because they add the products in the same order.

Each time is the average of five samples, or three for sizes of `2048` and up, after one warm-up run. A sample repeats the multiplication until it lasts at least 20 ms, so small sizes are timed over many calls instead of one. Samples are timed with `CLOCK_MONOTONIC_RAW`, which ticks every 42 ns on Apple Silicon. On macOS, `clock()` and `CLOCK_MONOTONIC` only tick once per microsecond. The `Speedup` line compares SIMD + Tile with sequential C. The timings below are for `1024 × 1024` with the default tile size. They were recorded on a MacBook Air (M1, 2020), plugged in, with Low Power Mode off. Low Power Mode runs the CPU at about 1.95 GHz instead of 3.2 GHz, which makes every time about 1.6 times longer.

```text
Average wall-clock time per multiplication
NEON tile size: 64
Each time averages 5 samples (3 from 2048 up) of at least 20 ms each.
-----------------------------------------
Matrix Size : 1024 x 1024
Sequential  : 0.355022 s (6.05 GFLOPS)
SIMD + Tile : 0.081336 s (26.40 GFLOPS)
SIMD 8x8    : 0.035780 s (60.02 GFLOPS)
Accelerate  : 0.001788 s (1200.86 GFLOPS)
Speedup     : 4.36x
-----------------------------------------
```

The benchmark uses matrix sizes `64`, `67`, `68`, `128`, `255`, `256`, `512`, `1000`, `1024`, `1100`, `2048`, and `4096`. Sizes `68` and `256` sit next to `67` and `255`, which have leftover rows and columns. Sizes `1000` and `1100` sit on either side of `1024` but do not have a power-of-two row length. On the MacBook Air above, a full `make run` takes about 2.5 minutes and `make ablation` about 4.5 minutes, mostly for the sequential version at `4096 × 4096`. To run other sizes, list them in `SIZES`:

```bash
make run SIZES="1000 1024 1100"
```

`make run` also writes its results to `build/bench.csv`, and `make ablation` to `build/ablation.csv`, for `make charts`.

## Speedup breakdown

`make ablation` adds the NEON optimizations one at a time, so you can see how much of the speedup each one gives. Each factor is the speedup over the line above it, and the factors multiply to the total speedup.

| Line | Function | What it adds |
|---|---|---|
| `SIMD only` | `matmul_simd_vector_only` | NEON in the same `i-k-j` order as the sequential loop, four columns per instruction. `C` is loaded and stored around every multiply-add. |
| `+ Register reuse` | `matmul_simd_reuse` | A `4 × 4` block of `C` stays in registers for the whole `k` loop. There is no cache tiling. |
| `+ Cache tiling` | `matmul_simd_tiled` | The full version, which also splits the matrices into cache tiles. |

Each version is checked against the sequential result before it is timed. In this example from the same machine, register reuse without tiling is slower than vectorization alone at `2048 × 2048`, and tiling recovers the loss:

```text
Matrix Size      : 2048 x 2048
Sequential       : 2.877763 s (5.97 GFLOPS)
SIMD only        : 0.878465 s (19.56 GFLOPS)  3.28x
+ Register reuse : 1.510712 s (11.37 GFLOPS)  0.58x
+ Cache tiling   : 0.735150 s (23.37 GFLOPS)  2.05x
Total speedup    : 3.91x
```

## Reproduce the tile-size sweep

`make run` uses a default NEON tile size of `64 × 64`. Use `TILE` to select another positive multiple of four. Each override builds into its own directory under `build/`.

```bash
for tile in 32 64 128 256; do
  make run TILE="$tile" || break
done
make charts
```

Each run writes `build/tile-<size>/bench.csv`, and `make charts` draws the `SIMD + Tile` throughput of every tile relative to tile `64`. Each run includes the `2048` and `4096` sizes, so the sweep takes about ten minutes. Use `make test TILE=32` to run the correctness tests at tile size `32`, or substitute another tile size. `make ablation TILE=32` runs the speedup breakdown with that tile size.

In the sweep recorded with the wall-clock timer, tile `32` was the fastest at every size up to `1100`, by 2% to 18% over tile `64`. It was 8% slower than tile `64` at `2048` and 15% slower at `4096`, where tiles of `64` and up were the fastest. The default stays at `64`, because cache tiling matters most for matrices that do not fit in the caches.

[`results.txt`](results.txt) records the full wall-clock results from both the MacBook Air (M1) baseline and the MacBook Pro (M3 Pro) comparison, along with the earlier `clock()` sweep.

## Charts

`make charts` reads the CSV files and writes these charts to `build/charts/`, each as SVG and PNG:

| Chart | Shows | From |
|---|---|---|
| `gflops` | Throughput of Sequential, SIMD + Tile and SIMD 8x8 by matrix size | `make run` |
| `gflops_with_accelerate` | The same with Apple Accelerate, on a log scale | `make run` |
| `speedup_breakdown` | The speedup from vectorization, register reuse and cache tiling | `make ablation` |
| `tile_sweep` | SIMD + Tile throughput of each tile size, relative to tile `64` | `make run TILE=...` |

It also writes `summary.md` with the same numbers as tables. The script, [`scripts/charts.py`](scripts/charts.py), needs only `python3`, which comes with the Xcode Command Line Tools.

## Project structure

```
include/
  matmul.h          declarations of the multiply functions
  utils.h           declarations of the helper functions and the relative tolerance
src/
  matmul_seq.c      sequential version (i-k-j loops)
  matmul_simd.c     NEON assembly + cache tiling (4x4 and 8x8), and the two partial versions
  utils.c           new_matrix, fill_random, verify_correctness, average_time
  main.c            benchmark with the Apple Accelerate reference
  ablation.c        speedup breakdown (make ablation)
tests/
  test_matmul.c     correctness tests
scripts/
  charts.py         charts and tables from the CSV results (make charts)
Makefile            build commands
```

## Progress

| Task | Status |
|---|---|
| Sequential multiplication with a hand-checked test and timing | Done |
| ARM64 NEON assembly version | Done |
| Cache blocking and register reuse | Done |
| Check that SIMD output matches sequential output | Done |
| Benchmarks across matrix sizes | Done |
| Handle matrix sizes that are not multiples of 4 or the tile size | Done |
| Benchmark against Apple Accelerate reference | Done |
| Compare NEON tile sizes 32, 64, 128, and 256 | Done |
| Benchmark matrix sizes larger than 1024 × 1024 | Done |
| Relative tolerance in the correctness check | Done |
| Wall-clock timer with sub-microsecond resolution | Done |
| Compare 67 with 68, 255 with 256, and 1024 with 1000 and 1100 | Done |
| Measure how much of the speedup comes from vectorization, register reuse and tiling | Done |
| Time small sizes over samples of at least 20 ms | Done |
| Take three samples instead of five for sizes of 2048 and up | Done |
| Choose the matrix sizes on the command line | Done |
| Handle leftover rows with NEON and leftover columns with dot products | Done |
| Repeat the tile sweep with the wall-clock timer | Done |
| CSV output and charts | Done |
| Try an 8 × 8 micro-kernel | Done |
