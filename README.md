# SIMD-Accelerated Matrix Multiplication for Neural-Network Workloads

**CSC612M Integrating Project · Group 7**

- **Source Code:** [`src/`](src/) · [`include/`](include/) · [`tests/`](tests/) · [`scripts/`](scripts/) · [`Makefile`](Makefile)
- **Full Benchmark Logs:** [`results.txt`](results.txt)
- **Short Video Presentation:** [Watch the Short Video Presentation](https://youtu.be/gsumx6U064k)

> Sections below are ordered in reverse chronological order: **Final Report (Milestone 3)** → **Mid-Project Update (Milestone 2)** → **Project Proposal (Milestone 1)**.

---

# Milestone 3: Final Report

## 1. Overview & Quick Start

We multiply two square single-precision floating-point matrices (`C = A × B`) on a single CPU core and compare four implementations plus two ablation variants:

1. **Sequential (`src/matmul_seq.c`):** Plain C loops in `i-k-j` order, compiled with `-fno-vectorize -fno-slp-vectorize` so the compiler cannot auto-vectorize the baseline.
2. **SIMD + Tile (`src/matmul_simd.c`):** Handwritten ARM64 NEON assembly computing four floats per `fmla` instruction, combined with cache blocking (`64 × 64` default tile) and `4 × 4` register blocking (`v16–v19`). Leftover rows use NEON and the last 1–3 columns use unrolled scalar dot products.
3. **SIMD 8x8 (`src/matmul_simd.c`):** Larger micro-kernel experiment that keeps an `8 × 8` block of `C` in 16 NEON registers (`v16–v31`) to hide `fmla` latency.
4. **Apple Accelerate (`src/main.c`):** Apple's `cblas_sgemm` reference, which can leverage multithreading and the AMX matrix coprocessor as a practical upper bound.
5. **Ablation Variants (`src/ablation.c`):** `SIMD only` (vectorized `i-k-j` with no register reuse or tiling) and `+ Register reuse` (`4 × 4` register blocking without cache tiling) to isolate each optimization's contribution.

### Requirements
- Mac with Apple Silicon (M1 or newer) and macOS 13.3 or newer
- Xcode Command Line Tools (`xcode-select --install`)

### Build & Run
```bash
make           # build bench, ablation, and test_matmul into build/
make test      # run hand-checked 2x2 test, tolerance unit tests, and 22-size sweep across all 4 NEON versions
make run       # run full benchmark (64 to 4096) and export build/bench.csv
make ablation  # run speedup breakdown and export build/ablation.csv
make charts    # generate SVG/PNG charts and summary.md into build/charts/
make compare   # cross-device charts and tables from results/<mac>/ into results/comparison/
```

Optional overrides:
```bash
# Run specific matrix sizes
make run SIZES="64 67 68 1000 1024 1100"

# Reproduce the tile-size sweep (each tile builds into build/tile-<size>/)
for tile in 32 64 128 256; do
  make run TILE="$tile" || break
done
make charts
```

### Repository Structure
```text
include/
  matmul.h          declarations for sequential, 4x4/8x8 NEON, and ablation kernels
  utils.h           allocation, RNG, relative tolerance, wall-clock timing, CLI & CSV helpers
src/
  matmul_seq.c      sequential baseline (i-k-j loops)
  matmul_simd.c     handwritten ARM64 NEON assembly (4x4, 8x8, and ablation variants)
  utils.c           verify_correctness, CLOCK_MONOTONIC_RAW adaptive timer, CSV writer
  main.c            main benchmark harness with Apple Accelerate reference
  ablation.c        step-by-step speedup breakdown harness (make ablation)
tests/
  test_matmul.c     hand-checked 2x2 test, tolerance/NaN unit tests, 22-size verification sweep
scripts/
  charts.py         standard-library Python script generating SVG/PNG charts and tables
  compare.py        cross-device comparison charts and tables from results/
results/            archived CSVs and charts for each Mac, plus the cross-device comparison
Makefile            build, test, benchmark, ablation, and chart targets
results.txt         complete logged benchmark outputs (M1, M3 Pro, and M4)
```

---

## 2. Execution Screenshots

Taken on the MacBook Pro (M3 Pro) during shorter runs, so the numbers differ slightly from the tables in Section 5.

### Correctness Test Suite (`make test`)
![make test output](images/make_test.jpg)

### Benchmark Run (`make run`)
![make run output](images/make_run.jpg)

### Speedup Breakdown (`make ablation`)
![make ablation output](images/make_ablation.jpg)

---

## 3. Design Methodology

- **Honest Sequential Baseline:** `matmul_seq` uses the cache-friendly `i-k-j` loop order so the baseline is not artificially crippled by strided column access, while `-fno-vectorize -fno-slp-vectorize` guarantees zero compiler auto-vectorization.
- **Cache Blocking (Tiling):** Outer loops in `matmul_simd_blocked` partition `A`, `B`, and `C` into `MATMUL_TILE_SIZE × MATMUL_TILE_SIZE` sub-blocks (default `64`, validated at compile time as a positive multiple of `4`) so reused tiles remain resident in L1/L2 cache.
- **Register Reuse & Handwritten NEON Assembly:**
  - `kernel_4x4` loads a `4 × 4` sub-block of `C` into `v16–v19` once before the inner `k` loop, streams 4 elements of `B` via `ld1`, broadcasts 4 scalars of `A` via `ld1r`, accumulates with four `fmla` instructions, and writes `C` back once after the tile completes.
  - `kernel_8x8` expands the accumulator block to `8 × 8` across `v16–v31` (all caller-saved registers, avoiding stack spills), reusing each loaded `B` vector 8 times and exposing 16 independent `fmla` chains to saturate the execution pipelines and hide the ~4-cycle `fmla` latency.
- **Boundary Handling:** Rather than falling back to a slow scalar loop for all leftover elements, leftover bottom rows (`size % 4` or `size % 8`) are computed with NEON (`simd_rows`), leftover 4-column strips in the `8 × 8` kernel invoke `kernel_4x4`, and only the final 1–3 columns use unrolled scalar dot products (`scalar_last_columns`).
- **Controlled Ablation:** `matmul_simd_vector_only` and `matmul_simd_reuse` share the same memory layout and verification path so vectorization, register reuse, and cache tiling can be measured independently.

---

## 4. Testing & Benchmarking Methodology

### Correctness Validation
- **Hand-Checked Case:** A `2 × 2` matrix multiplication verified against exact expected values for `matmul_seq` and all four NEON implementations.
- **Relative Tolerance & `NaN` Rejection:** `verify_correctness` computes $\max |C_{\text{actual}} - C_{\text{seq}}| / \max |C_{\text{seq}}|$ and enforces a `1e-4` limit (explicitly rejecting `NaN` values), verified by dedicated unit tests in `test_tolerance()`. In practice, our NEON outputs match the sequential baseline **bit-for-bit**, because `k` is accumulated strictly in ascending order and Apple Clang contracts the scalar `+= a * b` into single-rounding `fmadd` matching NEON `fmla`.
- **Boundary Sweep:** `make test` checks 22 matrix sizes (`1, 3, 4, 5, 7, 8, 11, 12, 16, 31, 32, 33, 63, 64, 65, 67, 68, 128, 129, 255, 256, 257`) across all four NEON versions, exercising sub-vector sizes, non-multiples of 4 and 8, and crossings of every tested tile size (`32, 64, 128, 256`). Both `make run` and `make ablation` also re-verify correctness at every matrix size before timing.

### Performance Measurement
- **Timer:** `clock_gettime(CLOCK_MONOTONIC_RAW)` measures wall-clock time with 42 ns resolution on Apple Silicon, replacing `clock()` and `CLOCK_MONOTONIC`, which only tick once per microsecond on macOS (see takeaway 6).
- **Adaptive Sampling:** Each timed sample repeats the multiplication until at least `20 ms` elapse, eliminating timer noise on small matrices (`64 × 64`, `67 × 67`). Each reported value averages **5 samples** (`3` for `2048` and `4096`) after one warm-up run.
- **Diagnostic Matrix Sizes:** `64, 67, 68, 128, 255, 256, 512, 1000, 1024, 1100, 2048, 4096`, pairing `67`/`68` and `255`/`256` to isolate boundary overhead, `1000`/`1024`/`1100` to expose power-of-two cache conflicts, and `2048`/`4096` to stress main-memory bandwidth.

### Test Environments
All three machines were tested plugged in with Low Power Mode turned off.

| Property | Machine 1 (Primary Baseline) | Machine 2 (Hardware Scaling Comparison) | Machine 3 (Newer MacBook Air Comparison) |
|---|---|---|---|
| **Device** | MacBook Air (M1, 2020) | MacBook Pro (M3 Pro) | MacBook Air (M4) |
| **Memory** | 8 GB unified memory | 18 GB unified memory | 16 GB unified memory |
| **OS** | macOS 15.2 (build 24C101) | macOS 27.2.1 (build 26B131) | macOS 27.2.1 (build 26B131) |
| **Cooling** | Fanless | Fan | Fanless |
| **Compiler** | Apple clang 16.0.0 | Apple clang 21.0.0 | Apple clang 21.0.0 |
| **Flags** | `-O2 -Wall -fno-vectorize -fno-slp-vectorize` | `-O2 -Wall -fno-vectorize -fno-slp-vectorize` | `-O2 -Wall -fno-vectorize -fno-slp-vectorize` |

---

## 5. Final Results & Hardware Comparison

All results use the default tile size `64` unless noted. The CSVs and charts for each Mac are in [`results/`](results/), and the full logs are in [`results.txt`](results.txt).

### Cross-Device Comparison

| Metric (GFLOPS unless noted) | MacBook Air (M1) | MacBook Pro (M3 Pro) | MacBook Air (M4) |
|---|---:|---:|---:|
| Sequential, median over the 12 sizes | 5.9 | 11.5 | 12.0 |
| SIMD + Tile (4×4), best (matrix size) | 33.8 (68) | 47.3 (68) | 47.9 (68) |
| SIMD + Tile (4×4), 4096 × 4096 | 24.6 | 27.3 | 26.9 |
| SIMD 8×8, best (matrix size) | 64.3 (256) | 80.1 (1000) | 80.7 (512) |
| SIMD 8×8, 4096 × 4096 | 45.7 | 50.8 | 52.4 |
| Accelerate, best (matrix size) | 1311.9 (512) | 1685.1 (1100) | 2039.5 (1000) |
| 4×4 speedup over sequential, range (median) | 4.01–6.32x (5.50x) | 2.38–4.25x (3.86x) | 2.45–4.06x (3.72x) |
| 8×8 speedup over sequential, range (median) | 6.62–12.23x (10.10x) | 4.39–7.15x (6.40x) | 3.98–7.11x (6.31x) |

**Same code, different Macs.** Each version's throughput relative to another Mac, as the geometric mean of the per-size GFLOPS ratios over all 12 sizes, and at `4096 × 4096` alone:

| Version | M3 Pro vs M1 | M4 vs M1 | M4 vs M3 Pro | M3 Pro vs M1 at 4096 | M4 vs M1 at 4096 |
|---|---:|---:|---:|---:|---:|
| Sequential | 1.95x | 2.03x | 1.04x | 1.89x | 1.81x |
| SIMD + Tile (4×4) | 1.35x | 1.37x | 1.02x | 1.11x | 1.09x |
| SIMD 8×8 | 1.24x | 1.25x | 1.01x | 1.11x | 1.15x |
| Accelerate | 1.13x | 1.54x | 1.37x | 1.75x | 1.86x |

![How much faster the newer Macs ran the same code](results/comparison/relative_speed.png)
![SIMD + Tile throughput on each Mac](results/comparison/simd_tile.png)

- **The newer Macs doubled the sequential baseline but not our NEON kernels.** The M3 Pro and M4 ran the scalar sequential loop about `2×` as fast as the M1, but the `4 × 4` kernel only `1.35–1.37×` and the `8 × 8` kernel `1.24–1.25×` as fast. Every version got faster, yet the speedup over sequential shrank: the `4 × 4` kernel's median speedup fell from `5.50×` (M1) to `3.86×` (M3 Pro) and `3.72×` (M4).
- **The M3 Pro and M4 ran our code at the same speed.** For the sequential, `4 × 4`, and `8 × 8` versions, the two were within `4%` of each other on average, even though the M4 is a fanless MacBook Air and the M3 Pro a MacBook Pro with a fan. Only Accelerate was clearly faster on the M4 (`1.37×` on average).
- **The newer Macs' lead shrinks once the matrices leave the caches.** From `64` to `1100`, the `4 × 4` kernel typically ran `1.4×` as fast on the M3 Pro and M4 as on the M1, but at `4096 × 4096` (64 MB per matrix, more than any cache on these chips) only `1.11×` and `1.09×` as fast. Accelerate, by contrast, ran `1.75–1.86×` as fast on the newer Macs at that size, which points to how our kernels access memory rather than to the chips themselves (see Limitations).
- **The same weak spots appear on every Mac,** so they come from our kernels rather than from one chip: the `1024 × 1024` dip, slower odd sizes, and the collapse of untiled register reuse at `4096 × 4096` (see takeaways 1, 2, and 5).

The charts and tables above are generated by `make compare` into [`results/comparison/`](results/comparison/).

### Throughput by Mac (GFLOPS)

#### MacBook Air (M1)
| Matrix Size | Sequential | SIMD + Tile (4×4) | SIMD 8×8 | Accelerate | Speedup (4×4 vs Seq) |
|---|---:|---:|---:|---:|---:|
| 64 × 64 | 5.9 | 32.5 | 63.5 | 729.9 | 5.48x |
| 67 × 67 | 5.8 | 24.6 | 38.4 | 342.9 | 4.23x |
| 68 × 68 | 6.0 | 33.8 | 54.3 | 384.8 | 5.65x |
| 128 × 128 | 5.2 | 33.1 | 64.1 | 1082.1 | 6.32x |
| 255 × 255 | 5.7 | 31.4 | 52.0 | 1068.3 | 5.55x |
| 256 × 256 | 5.6 | 33.0 | 64.3 | 1246.0 | 5.85x |
| 512 × 512 | 5.9 | 30.0 | 60.7 | 1311.9 | 5.08x |
| 1000 × 1000 | 6.1 | 33.6 | 63.4 | 1279.7 | 5.55x |
| 1024 × 1024 | 6.0 | 26.4 | 60.0 | 1200.9 | 4.36x |
| 1100 × 1100 | 6.1 | 33.5 | 62.7 | 1223.9 | 5.53x |
| 2048 × 2048 | 6.0 | 23.9 | 51.2 | 928.1 | 4.01x |
| 4096 × 4096 | 6.1 | 24.6 | 45.7 | 829.5 | 4.05x |

#### MacBook Pro (M3 Pro)
| Matrix Size | Sequential | SIMD + Tile (4×4) | SIMD 8×8 | Accelerate | Speedup (4×4 vs Seq) |
|---|---:|---:|---:|---:|---:|
| 64 × 64 | 11.0 | 46.5 | 73.1 | 353.9 | 4.23x |
| 67 × 67 | 12.0 | 36.7 | 52.8 | 335.1 | 3.06x |
| 68 × 68 | 12.1 | 47.3 | 69.0 | 362.9 | 3.92x |
| 128 × 128 | 12.0 | 45.6 | 74.0 | 932.6 | 3.81x |
| 255 × 255 | 10.8 | 43.4 | 67.9 | 1350.2 | 4.03x |
| 256 × 256 | 10.7 | 45.4 | 76.5 | 1320.7 | 4.25x |
| 512 × 512 | 11.3 | 41.9 | 77.3 | 1590.0 | 3.72x |
| 1000 × 1000 | 11.5 | 46.6 | 80.1 | 1663.6 | 4.04x |
| 1024 × 1024 | 11.5 | 33.1 | 74.7 | 1543.4 | 2.89x |
| 1100 × 1100 | 11.5 | 46.3 | 78.7 | 1685.1 | 4.01x |
| 2048 × 2048 | 11.5 | 29.0 | 64.1 | 1530.8 | 2.52x |
| 4096 × 4096 | 11.5 | 27.3 | 50.8 | 1450.1 | 2.38x |

#### MacBook Air (M4)
| Matrix Size | Sequential | SIMD + Tile (4×4) | SIMD 8×8 | Accelerate | Speedup (4×4 vs Seq) |
|---|---:|---:|---:|---:|---:|
| 64 × 64 | 11.3 | 45.8 | 77.5 | 1022.4 | 4.05x |
| 67 × 67 | 12.3 | 36.2 | 48.8 | 589.6 | 2.95x |
| 68 × 68 | 12.6 | 47.9 | 62.0 | 602.9 | 3.79x |
| 128 × 128 | 12.7 | 46.2 | 79.2 | 1569.7 | 3.65x |
| 255 × 255 | 11.3 | 43.9 | 66.7 | 1626.1 | 3.89x |
| 256 × 256 | 11.4 | 46.1 | 80.7 | 1771.1 | 4.06x |
| 512 × 512 | 11.9 | 42.0 | 80.7 | 1768.8 | 3.54x |
| 1000 × 1000 | 12.3 | 47.1 | 78.6 | 2039.5 | 3.84x |
| 1024 × 1024 | 11.9 | 35.7 | 79.7 | 1508.8 | 3.00x |
| 1100 × 1100 | 12.1 | 47.2 | 77.0 | 2032.4 | 3.91x |
| 2048 × 2048 | 12.1 | 32.7 | 69.1 | 1705.6 | 2.71x |
| 4096 × 4096 | 11.0 | 26.9 | 52.4 | 1542.1 | 2.45x |

### Speedup Breakdown (Ablation)
Each factor is the incremental speedup over the previous stage; the three multiply to the total speedup. Each cell lists the **M1 / M3 Pro / M4** factors. Vectorization is the factor that differs most between Macs (a median `3.62×` on the M1 vs. `2.35×` and `2.28×` on the M3 Pro and M4): in these runs the newer Macs ran the sequential starting point about `1.9×` as fast as the M1, but the SIMD-only step only `1.25×` as fast.

| Size | Vectorization | Register Reuse | Cache Tiling | Total |
|---|---:|---:|---:|---:|
| 64 | 3.33 / 2.40 / 3.85† | 1.66 / 1.76 / 1.79 | 1.01 / 1.00 / 1.00 | 5.60 / 4.23 / 6.92† |
| 67 | 2.61 / 1.79 / 1.40 | 1.72 / 1.63 / 2.08 | 0.97 / 1.00 / 1.01 | 4.38 / 2.92 / 2.93 |
| 68 | 3.65 / 2.05 / 2.04 | 1.55 / 1.82 / 1.82 | 0.99 / 1.01 / 1.01 | 5.58 / 3.75 / 3.77 |
| 128 | 3.98 / 2.19 / 2.24 | 1.30 / 1.45 / 1.39 | 1.13 / 1.16 / 1.18 | 5.87 / 3.66 / 3.69 |
| 255 | 3.62 / 2.10 / 2.09 | 1.27 / 1.54 / 1.46 | 1.23 / 1.19 / 1.27 | 5.63 / 3.83 / 3.87 |
| 256 | 4.21 / 2.65 / 2.63 | 1.11 / 1.23 / 1.18 | 1.28 / 1.26 / 1.31 | 6.01 / 4.11 / 4.07 |
| 512 | 3.53 / 2.32 / 2.35 | 1.23 / 1.31 / 1.25 | 1.15 / 1.15 / 0.76† | 5.00 / 3.50 / 2.23† |
| 1000 | 3.61 / 2.34 / 2.37 | 1.12 / 1.27 / 1.14 | 1.35 / 1.28 / 1.42 | 5.43 / 3.83 / 3.82 |
| 1024 | 3.63 / 2.35 / 2.32 | 1.15 / 1.24 / 1.11 | 1.01 / 0.93 / 0.92 | 4.20 / 2.69 / 2.38 |
| 1100 | 3.67 / 2.36 / 2.31 | 1.11 / 1.26 / 1.14 | 1.36 / 1.29 / 1.41 | 5.53 / 3.83 / 3.69 |
| 2048 | 3.28 / 2.47 / 2.26 | 0.58 / 0.99 / 0.68 | 2.05 / 1.00 / 1.76 | 3.91 / 2.44 / 2.70 |
| 4096 | 3.40 / 2.51 / 2.07 | 0.30 / 0.25 / 0.30 | 4.09 / 3.75 / 4.11 | 4.18 / 2.35 / 2.57 |

† Likely M4 measurement glitches, to be rerun. At `64 × 64`, the sequential step ran at `6.7` GFLOPS instead of the `11.3` GFLOPS measured by `make run`, which inflates the vectorization and total factors. At `512 × 512`, the tiled step ran at `25.8` GFLOPS instead of `42.0`, so tiling looks harmful only in this run.

### Tile-Size Sweep (SIMD + Tile)
Fastest of tiles `32`, `64`, `128`, and `256` at each size (`make run TILE=<size>`), with its GFLOPS:

| Matrix Size | MacBook Air (M1) | MacBook Pro (M3 Pro) | MacBook Air (M4) |
|---|---|---|---|
| 64 × 64 | 32 (36.2) | 32 (44.4) | 64 (46.4) |
| 67 × 67 to 1100 × 1100 (9 sizes) | 32 | 32 | 32 |
| 2048 × 2048 | 256 (25.1) | 256 (31.5) | 32 (30.6) |
| 4096 × 4096 | 64 (25.3) | 256 (30.0) | 128 (27.5) |

- **Tile `32` won in cache on every Mac:** it was fastest at every size from `67` to `1100` on all three Macs, by a median `8%` over tile `64` on the M1 and `3%` on the M3 Pro.
- **Past the caches, a bigger tile won, but which one depended on the Mac**, and tile `32` was the slowest of the four at `4096 × 4096` on every Mac (`21.5`, `23.4`, and `23.4` GFLOPS vs. `25.3`, `27.1`, and `26.6` for tile `64`).
- **The M4 sweep is less reliable.** In the M4 Air's sweep runs, even the sequential code, which does not depend on the tile size, ran a median `6–18%` slower than in its main run, and tile `64` came out a median `11%` below the main run at identical settings. The M4 was running slower during the sweep, so tile `32`'s larger lead there (up to `44%`) is likely inflated.
- **Default Choice:** Tile `64` remains the default. On the M1 and M3 Pro it was never more than `15%` behind the fastest tile, while tile `32` fell `15–22%` behind at `4096 × 4096` on all three Macs. Full per-tile tables are in [`results.txt`](results.txt).

### Charts per Mac
The charts below are from the M3 Pro. The same charts for the other Macs are in [`results/m1-air/charts/`](results/m1-air/charts/) and [`results/m4-air/charts/`](results/m4-air/charts/).

![Throughput by Matrix Size](results/m3-pro/charts/gflops.png)
![Throughput Including Apple Accelerate](results/m3-pro/charts/gflops_with_accelerate.png)
![Speedup Breakdown](results/m3-pro/charts/speedup_breakdown.png)
![Tile Size Sweep](results/m3-pro/charts/tile_sweep.png)

---

## 6. AHA Moments & Key Takeaways

1. **Register reuse without cache tiling actively hurts performance on large matrices, on every Mac.** At `4096 × 4096`, holding a `4 × 4` block of `C` in registers across the entire `k` loop without tiling causes severe strided cache thrashing in `B`, dropping performance to **0.30×** (M1), **0.25×** (M3 Pro), and **0.30×** (M4) relative to naive vectorization. Adding cache tiling immediately recovers **4.09×**, **3.75×**, and **4.11×**.
2. **Power-of-two row strides trigger cache set-associativity conflicts on all three chips.** With the `4 × 4` kernel, `1024 × 1024` ran `21%` (M1), `29%` (M3 Pro), and `24%` (M4) below the average of its non-power-of-two neighbors `1000` and `1100` (`26.4` vs. `33.6`/`33.5` GFLOPS on M1; `33.1` vs. `46.6`/`46.3` on M3 Pro; `35.7` vs. `47.1`/`47.2` on M4). The speedup breakdown points to tiling: it added `1.28–1.42×` at `1000` and `1100` on every Mac but only `0.92–1.01×` at `1024`, where the rows of a tile compete for the same cache sets. The `8 × 8` kernel, which loads half as many bytes per `fmla`, barely dipped (`−5%`, `−6%`, and `+2%`).
3. **Micro-kernel width (latency hiding) beats raw vector width.** With only four accumulator registers, the `4 × 4` kernel is bottlenecked by `fmla` dependency latency. Expanding to `8 × 8` (16 accumulators) made it a median `1.91×` (M1), `1.69×` (M3 Pro), and `1.70×` (M4) faster, reaching **64.3 GFLOPS** on M1 (~63% of its theoretical single-core NEON peak of `102.4` GFLOPS at `3.2 GHz`), **80.1 GFLOPS** on M3 Pro, and **80.7 GFLOPS** on M4.
4. **Newer chips sped up the sequential baseline far more than our NEON kernels.** Averaged over the 12 sizes (geometric mean), the M3 Pro and M4 ran the sequential code `1.95×` and `2.03×` as fast as the M1, but the `4 × 4` kernel only `1.35×` and `1.37×`, and the `8 × 8` kernel `1.24×` and `1.25×`. Consequently, raw speed rose on the newer Macs while the `4 × 4` speedup over sequential tightened from `4.01×–6.32×` (M1) to `2.38×–4.25×` (M3 Pro) and `2.45×–4.06×` (M4). The M3 Pro and M4 builds also used a newer compiler (Apple clang 21 vs. 16), and we only measured the M1's clock speed, so we cannot say how much of the sequential gain comes from the compiler, the clock, or the core design. Between the two newer chips, our code ran at the same speed (within `4%`), and only Accelerate was faster on the M4 (`1.37×`).
5. **Vectorizing boundary cleanup dramatically improves odd sizes.** Replacing the original scalar-only edge cleanup with NEON row cleanup (`simd_rows`) and unrolled column dot products (`scalar_last_columns`) lifted `67 × 67` on M1 from `~11` to `24.6` GFLOPS and `255 × 255` from `23` to `31.4` GFLOPS. The remaining cost is the same on every Mac: with the `4 × 4` kernel, `67 × 67` reached `73–78%` of the `68 × 68` throughput and `255 × 255` reached `95–96%` of `256 × 256`, as the leftover rows and columns become a smaller share of the work.
6. **Measurement methodology matters as much as the kernel.** On macOS, `clock()`, like `CLOCK_MONOTONIC`, only ticks once per microsecond, so calls that take a few microseconds, such as Accelerate at `64 × 64`, were mostly rounding error. `clock()` measures CPU time rather than wall time, but on the M1 the two matched, because even Accelerate ran on one thread (checked at `1024` and `2048`). Switching to `CLOCK_MONOTONIC_RAW` (42 ns ticks) with samples of at least `20 ms` made repeat runs of `make run` on the M1 differ by a median of only `0.6%`. We also observed that macOS Low Power Mode throttles M1 P-cores from `3.2 GHz` to `~1.95 GHz`, slowing every benchmark by `~1.6×`. A machine can also slow down between runs: in the M4 Air's tile sweep, even the sequential code, which does not depend on the tile size, ran a median `6–18%` slower than in its main run. Comparing an unchanged kernel across runs is a cheap way to catch this.

### Limitations & Future Work
- **Square matrices only:** Functions assume $M = K = N$; extending to arbitrary $M \times K \times N$ shapes is straightforward future work.
- **No BLIS-style data packing:** Omitting tile packing leaves the `1024 × 1024` power-of-two conflict dip unmitigated, and likely explains why our kernels gained only `9–15%` from the newer Macs at `4096 × 4096` while Accelerate gained `75–86%`.
- **Single-core NEON scope:** By design, our kernels run single-threaded on NEON and do not use multithreading, Apple's AMX coprocessor, or GPU/Metal threadgroup shared memory, which explains why Apple Accelerate reaches `1311.9` GFLOPS (M1), `1685.1` GFLOPS (M3 Pro), and `2039.5` GFLOPS (M4), a median `19–22×` faster than our `8 × 8` kernel.
- **Cross-device differences beyond the chip:** The M1 used macOS 15 and Apple clang 16, while the M3 Pro and M4 used macOS 27 and clang 21, and we only measured the M1's clock speed. The M4 Air's tile sweep and two of its ablation rows (marked † above) should be rerun with cool-down breaks between runs.

---

# Milestone 2: Mid-Project Update

## Milestone Cross-Check (Week 10)

| Promised in Proposal | Status |
|---|---|
| Sequential implementation (`i-k-j`, no auto-vectorization) | **Done** |
| Handwritten ARM64 NEON assembly, cache blocking (`64 × 64`), `4 × 4` register reuse | **Done** |
| Scalar handling of leftover rows/cols | **Done** |
| Correctness: SIMD = sequential (including non-multiples of 4) | **Done** |
| Preliminary execution times and speedup | **Done** |

## Preliminary Results (Week 10 · MacBook Air M1, `clock()` Timer)

| Matrix Size | Sequential (s) | SIMD + Tile (s) | Seq. GFLOPS | SIMD GFLOPS | Speedup |
|---|---:|---:|---:|---:|---:|
| 64 × 64 | 0.000140 | 0.000029 | 3.73 | 18.20 | 4.88x |
| 67 × 67 | 0.000229 | 0.000078 | 2.62 | 7.71 | 2.94x |
| 128 × 128 | 0.001275 | 0.000216 | 3.29 | 19.38 | 5.89x |
| 255 × 255 | 0.009697 | 0.002287 | 3.42 | 14.50 | 4.24x |
| 512 × 512 | 0.083465 | 0.016011 | 3.22 | 16.77 | 5.21x |
| 1024 × 1024 | 0.615835 | 0.132882 | 3.49 | 16.16 | 4.63x |

**Week 10 Observations & Remaining Work Identified:** Preliminary tests passed all 14 sizes (`1` to `129`) with an absolute `1e-3` tolerance and achieved `2.94x–5.89x` speedups, while identifying six remaining Milestone 3 tasks: Apple Accelerate integration, tile-size tuning, `2048`/`4096` stress testing, relative tolerance checking, monotonic wall-clock timing, and an ablation study explaining speedups above `4x`, all of which were completed in Milestone 3 above.

---

# Milestone 1: Project Proposal

## Abstract
Matrix multiplication is a core computational primitive across neural-network workloads, including our group's research directions in **protein language models**, **depression deterioration monitoring and forecasting**, and **deep Q-networks**. Rather than building three separate ML systems, this project implements and evaluates single-core sequential C (`i-k-j`) against handwritten ARM64 NEON SIMD assembly with cache blocking and register reuse on Apple Silicon. Each 128-bit NEON register holds four 32-bit floats, giving a theoretical vectorization speedup of `4×`, with Apple Accelerate (`cblas_sgemm`) serving as an upper-bound library reference.

## Proposed Platform & Scope
- **Inputs:** Two dense $N \times N$ row-major `float` matrices with fixed-seed random values in `[-1, 1]`, tested across cache-resident, out-of-cache, and non-multiple-of-4 dimensions.
- **Target Platform:** Apple Silicon (ARM64), macOS, Clang/LLVM, handwritten ARM64 NEON assembly, Git/GitHub.
- **Metrics:** Execution time, $\text{Speedup} = T_{\text{seq}} / T_{\text{SIMD}}$, and $\text{GFLOPS} = 2N^3 / (t \times 10^9)$.
- **Milestones:**
  - **Milestone 1 (Week 6):** Revised proposal, algorithm design, evaluation plan, initial GitHub repo.
  - **Milestone 2 (Week 10):** Sequential baseline, handwritten NEON + tiling + register reuse + boundary cleanup, correctness tests, preliminary benchmarks.
  - **Milestone 3 (Week 13):** Full benchmark sweep, Accelerate reference, tile tuning, performance analysis, limitations, and final demonstration.

## References
- Alaejos, G., et al. (2024). Automatic generation of ARM NEON micro-kernels for matrix multiplication. *The Journal of Supercomputing*, 80(10), 13873–13899.
- Apple Inc. (n.d.). *Accelerate*. Apple Developer Documentation.
- Arm Limited. (2024). *Arm Architecture Reference Manual for A-profile architecture (DDI 0487)*.
- Ferruz, N., Schmidt, S., & Höcker, B. (2022). ProtGPT2 is a deep unsupervised language model for protein design. *Nature Communications*, 13(1), 4348.
- Goto, K., & van de Geijn, R. A. (2008). Anatomy of high-performance matrix multiplication. *ACM Transactions on Mathematical Software*, 34(3), 1–25.
- Hübner, P., Hu, A., Peng, I., & Markidis, S. (2025). Apple vs. Oranges: Evaluating the Apple Silicon M-Series SoCs for HPC Performance and Efficiency. *arXiv:2502.05317*.
- Van Zee, F. G., & van de Geijn, R. A. (2015). BLIS: A Framework for Rapidly Instantiating BLAS Functionality. *ACM Transactions on Mathematical Software*, 41(3), 1–33.