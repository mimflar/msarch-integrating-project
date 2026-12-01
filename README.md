# SIMD-Accelerated Matrix Multiplication for Neural-Network Workloads

**CSC612M Integrating Project · Group 7**

- **Source Code:** [`src/`](src/) · [`include/`](include/) · [`tests/`](tests/) · [`scripts/`](scripts/) · [`Makefile`](Makefile)
- **Full Benchmark Logs:** [`results.txt`](results.txt)
- **Short Video Presentation:** [Watch the Short Video Presentation](./Short%20Final%20Presentation.mp4)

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
results/            archived CSVs and generated charts
Makefile            build, test, benchmark, ablation, and chart targets
results.txt         complete logged benchmark outputs (M1, M3 Pro, and M4)
```

---

## 2. Execution Screenshots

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
- **Timer:** `clock_gettime(CLOCK_MONOTONIC_RAW)` (42 ns resolution on Apple Silicon) replaces `clock()` and `CLOCK_MONOTONIC` (1 µs resolution on macOS), measuring true wall-clock time so multithreaded/AMX Accelerate timings are not distorted.
- **Adaptive Sampling:** Each timed sample repeats the multiplication until at least `20 ms` elapse, eliminating timer noise on small matrices (`64 × 64`, `67 × 67`). Each reported value averages **5 samples** (`3` for `2048` and `4096`) after one warm-up run.
- **Diagnostic Matrix Sizes:** `64, 67, 68, 128, 255, 256, 512, 1000, 1024, 1100, 2048, 4096`, pairing `67`/`68` and `255`/`256` to isolate boundary overhead, `1000`/`1024`/`1100` to expose power-of-two cache conflicts, and `2048`/`4096` to stress main-memory bandwidth.

### Test Environments
All three machines were tested plugged in with Low Power Mode turned off.

| Property | Machine 1 (Primary Baseline) | Machine 2 (Hardware Scaling Comparison) | Machine 3 (Newer MacBook Air Comparison) |
|---|---|---| --- |
| **Device** | MacBook Air (M1, 2020) | MacBook Pro (M3 Pro) | MacBook Air (M4) |
| **Memory** | 8 GB unified memory | 18 GB unified memory | 16 GB unified memory |
| **OS** | macOS 15.2 (build 24C101) | macOS 27.2.1 (build 26B131) | macOS 27.2.1 (build 26B131) |
| **Compiler** | Apple clang 16.0.0 | Apple clang 21.0.0 | Apple clang 21.0.0 |
| **Flags** | `-O2 -Wall -fno-vectorize -fno-slp-vectorize` | `-O2 -Wall -fno-vectorize -fno-slp-vectorize` | `-O2 -Wall -fno-vectorize -fno-slp-vectorize` |

---

## 5. Final Results & Hardware Comparison

### Throughput in GFLOPS (Default Tile Size = 64)

#### MacBook Air (M1)
| Matrix Size | Sequential | SIMD + Tile (4×4) | SIMD 8×8 | Accelerate | Speedup (4×4 vs Seq) |
|---|---:|---:|---:|---:|---:|
| 64 × 64 | 5.93 | 32.47 | 63.53 | 729.87 | 5.48x |
| 67 × 67 | 5.80 | 24.56 | 38.40 | 342.92 | 4.23x |
| 68 × 68 | 5.98 | 33.79 | 54.26 | 384.84 | 5.65x |
| 128 × 128 | 5.24 | 33.15 | 64.09 | 1082.13 | 6.32x |
| 255 × 255 | 5.66 | 31.39 | 52.04 | 1068.30 | 5.55x |
| 256 × 256 | 5.63 | 32.98 | 64.28 | 1246.03 | 5.85x |
| 512 × 512 | 5.91 | 30.03 | 60.68 | 1311.95 | 5.08x |
| 1000 × 1000 | 6.05 | 33.59 | 63.43 | 1279.71 | 5.55x |
| 1024 × 1024 | 6.05 | 26.40 | 60.02 | 1200.86 | 4.36x |
| 1100 × 1100 | 6.07 | 33.54 | 62.74 | 1223.91 | 5.53x |
| 2048 × 2048 | 5.96 | 23.91 | 51.24 | 928.08 | 4.01x |
| 4096 × 4096 | 6.08 | 24.64 | 45.66 | 829.46 | 4.05x |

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

### Speedup Breakdown (Ablation at Tile Size = 64)
Each factor is the incremental speedup over the previous stage; the three multiply to the total speedup.

| Size | M1 Vec | M1 Reuse | M1 Tiling | M1 Total | M3 Pro Vec | M3 Pro Reuse | M3 Pro Tiling | M3 Pro Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 3.33x | 1.66x | 1.01x | 5.60x | 2.40x | 1.76x | 1.00x | 4.23x |
| 67 | 2.61x | 1.72x | 0.97x | 4.38x | 1.79x | 1.63x | 1.00x | 2.92x |
| 68 | 3.65x | 1.55x | 0.99x | 5.58x | 2.05x | 1.82x | 1.01x | 3.75x |
| 128 | 3.98x | 1.30x | 1.13x | 5.87x | 2.19x | 1.45x | 1.16x | 3.66x |
| 255 | 3.62x | 1.27x | 1.23x | 5.63x | 2.10x | 1.54x | 1.19x | 3.83x |
| 256 | 4.21x | 1.11x | 1.28x | 6.01x | 2.65x | 1.23x | 1.26x | 4.11x |
| 512 | 3.53x | 1.23x | 1.15x | 5.00x | 2.32x | 1.31x | 1.15x | 3.50x |
| 1000 | 3.61x | 1.12x | 1.35x | 5.43x | 2.34x | 1.27x | 1.28x | 3.83x |
| 1024 | 3.63x | 1.15x | 1.01x | 4.20x | 2.35x | 1.24x | 0.93x | 2.69x |
| 1100 | 3.67x | 1.11x | 1.36x | 5.53x | 2.36x | 1.26x | 1.29x | 3.83x |
| 2048 | 3.28x | 0.58x | 2.05x | 3.91x | 2.47x | 0.99x | 1.00x | 2.44x |
| 4096 | 3.40x | 0.30x | 4.09x | 4.18x | 2.51x | 0.25x | 3.75x | 2.35x |

#### MacBook Air (M4)
| Size | Vectorization | Register Reuse | Cache Tiling | Total |
|---|---:|---:|---:|---:|
| 64 | 3.85x | 1.79x | 1.00x | 6.92x |
| 67 | 1.40x | 2.08x | 1.01x | 2.93x |
| 68 | 2.04x | 1.82x | 1.01x | 3.77x |
| 128 | 2.24x | 1.39x | 1.18x | 3.69x |
| 255 | 2.09x | 1.46x | 1.27x | 3.87x |
| 256 | 2.63x | 1.18x | 1.31x | 4.07x |
| 512 | 2.35x | 1.25x | 0.76x | 2.23x |
| 1000 | 2.37x | 1.14x | 1.42x | 3.82x |
| 1024 | 2.32x | 1.11x | 0.92x | 2.38x |
| 1100 | 2.31x | 1.14x | 1.41x | 3.69x |
| 2048 | 2.26x | 0.68x | 1.76x | 2.70x |
| 4096 | 2.07x | 0.30x | 4.11x | 2.57x |

### Tile-Size Sweep Summary (SIMD + Tile GFLOPS)
- **M1:** Tile `32` won every size up to `1100 × 1100` (peaking at `36.5` GFLOPS at `68 × 68`), but dropped `8%` behind Tile `64` at `2048 × 2048` (`21.6` vs `23.6` GFLOPS) and `15%` behind at `4096 × 4096` (`21.5` vs `25.3` GFLOPS).
- **M3 Pro:** Tile `32` likewise won every size up to `1100 × 1100` (peaking at `45.4` GFLOPS at `1100 × 1100`), while Tile `256` took the lead at `2048 × 2048` (`31.5` GFLOPS) and `4096 × 4096` (`30.0` GFLOPS).
- **M4 Air.** Tile `32` led at 10 of 12 sizes. Tile `64` led at `64 × 64` (`46.4` GFLOPS), and tile `128` led at `4096 × 4096` (`27.5` GFLOPS).
- **Default Choice:** Tile `64` remains the default as a strong middle ground when matrices exceed cache capacity. Full per-tile tables are in [`results.txt`](results.txt).

### Charts (from M3 Pro results)
![Throughput by Matrix Size](results/m3-pro/charts/gflops.png)
![Throughput Including Apple Accelerate](results/m3-pro/charts/gflops_with_accelerate.png)
![Speedup Breakdown](results/m3-pro/charts/speedup_breakdown.png)
![Tile Size Sweep](results/m3-pro/charts/tile_sweep.png)

---

## 6. AHA Moments & Key Takeaways

1. **Register reuse without cache tiling actively hurts performance on large matrices.** At `4096 × 4096`, holding a `4 × 4` block of `C` in registers across the entire `k` loop without tiling causes severe strided cache thrashing in `B`, dropping performance to **0.30×** (M1) and **0.25×** (M3 Pro) relative to naive vectorization. Adding cache tiling immediately recovers **4.09×** (M1) and **3.75×** (M3 Pro). In the M4 Air run at the same size, untiled register reuse reached **0.30×** the SIMD-only stage. Adding cache tiling sped up that stage by **4.11×** and brought total speedup over sequential C to **2.57×**.
2. **Power-of-two row strides trigger cache set-associativity conflicts.** On both chips, `1024 × 1024` suffered a steep throughput drop compared to neighboring non-power-of-two sizes `1000` and `1100` (`26.40` vs. `33.59`/`33.54` GFLOPS on M1; `33.1` vs. `46.6`/`46.3` GFLOPS on M3 Pro).
3. **Micro-kernel width (latency hiding) beats raw vector width.** With only four accumulator registers, the `4 × 4` kernel is bottlenecked by `fmla` dependency latency. Expanding to `8 × 8` (16 accumulators) nearly doubles throughput on both architectures, reaching **64.28 GFLOPS** on M1 (~63% of theoretical single-core NEON peak) and **80.1 GFLOPS** on M3 Pro.
4. **Hardware scaling changes relative speedup, not just raw GFLOPS.** Moving from M1 to M3 Pro nearly doubled the sequential baseline (`~6` → `~11.5` GFLOPS), while the latency-bound `4 × 4` kernel scaled ~1.4× (`~33` → `~46.5` GFLOPS). Consequently, raw speed rose substantially on M3 Pro, while the `4 × 4` relative speedup ratio tightened from `4.01×–6.32×` (M1) to `2.38×–4.25×` (M3 Pro). At `1024 × 1024`, the M4 Air reached `35.7` GFLOPS with the `4 × 4` kernel and a `3.00×` speedup over its own sequential baseline.
5. **Vectorizing boundary cleanup dramatically improves odd sizes.** Replacing the original scalar-only edge cleanup with NEON row cleanup (`simd_rows`) and unrolled column dot products (`scalar_last_columns`) lifted `67 × 67` on M1 from `~11` to `24.56` GFLOPS and `255 × 255` from `23` to `31.39` GFLOPS.
6. **Measurement methodology matters as much as the kernel.** On macOS, `clock()`, like `CLOCK_MONOTONIC`, only ticks once per microsecond, so calls that take a few microseconds, such as Accelerate at `64 × 64`, were mostly rounding error. `clock()` measures CPU time rather than wall time, but on the M1 the two matched, because even Accelerate ran on one thread (checked at `1024` and `2048`). Switching to `CLOCK_MONOTONIC_RAW` (42 ns ticks) with samples of at least `20 ms` made repeat runs of `make run` on the M1 differ by a median of only `0.6%`. We also observed that macOS Low Power Mode throttles M1 P-cores from `3.2 GHz` to `~1.95 GHz`, slowing every benchmark by `~1.6×`.

### Limitations & Future Work
- **Square matrices only:** Functions assume $M = K = N$; extending to arbitrary $M \times K \times N$ shapes is straightforward future work.
- **No BLIS-style data packing:** Omitting tile packing leaves the `1024 × 1024` power-of-two conflict dip unmitigated.
- **Single-core NEON scope:** By design, our kernels run single-threaded on NEON and do not use multithreading, Apple's AMX coprocessor, or GPU/Metal threadgroup shared memory, which explains why Apple Accelerate reaches `1311.95` GFLOPS (M1) and `1685.1` GFLOPS (M3 Pro).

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