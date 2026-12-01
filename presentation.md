# SIMD-accelerated matrix multiplication

**Project Presentation**

CSC612M Group 7 - Mangubat, Regala, Reyes

---

## 1. Input

**Two square matrices, A and B**, stored row by row as 32-bit floats.

- The benchmark generates values from −1 to 1 with a fixed seed.
- Every implementation gets the same A and B for a given size.

**Worked example.** We show the nonzero entries needed for the first row of a zero-padded `4 × 4` multiplication. The live benchmark uses generated inputs.

```text
A row = [1  2]       B rows = [10  20  30  40]
                              [ 1   2   3   4]
```

---

## 2. Process

**Each value in the selected row of A scales a corresponding row of B.** The contributions are added column by column.

| Contribution | Col 1 | Col 2 | Col 3 | Col 4 |
|---|---:|---:|---:|---:|
| 1 × first row of B | 10 | 20 | 30 | 40 |
| 2 × second row of B | 2 | 4 | 6 | 8 |

**Column 1** uses `1 × 10 + 2 × 1`. Each column keeps its own total.

---

## 3. Output

```text
First row of C = [12, 24, 36, 48]
```

**C = A × B.** Each row of A produces one row of C.

- **Hand check.** A separate 2 × 2 test has a known answer.
- **Benchmark check.** Optimized outputs must agree with sequential C within a relative tolerance of `1e-4`.

---

## 4. What is not working

**The tested cases pass.** The current program accepts square matrices on Apple Silicon.

- Rectangular inputs and other CPU architectures are outside its current scope.
- We measured runtime. We did not collect cache-miss counters to identify the cause of individual slowdowns.

---

## 5. Execution in sequential mode

**Loop order**

Row → contribution → column

```c
for (int row = 0; row < size; row++) {
    for (int inner = 0; inner < size; inner++) {
        float a_value = A[row * size + inner];
        for (int col = 0; col < size; col++)
            C[row * size + col] += a_value * B[inner * size + col];
    }
}
```

The loop reuses one value of A across the row and **updates one column at a time**. Compiler auto-vectorization is disabled for this baseline.

---

### Sequential result

**Worked example, first row of C** `[12, 24, 36, 48]`

Run the short benchmark once and show the **Sequential** line for size 67:

```sh
make run SIZES="67 256 512"
```

---

## 6. Execution in parallel mode

**One NEON instruction updates four columns on one core.**

```asm
ld1  {v0.4s}, [%[b]]
ld1r {v1.4s}, [%[a0]], #4
fmla v16.4s, v0.4s, v1.4s
```

- `ld1` **loads** four neighboring values from B into `v0`.
- `ld1r` **broadcasts** one value from A to all four lanes of `v1`.
- `fmla` **multiplies and accumulates** each lane’s product in `v16`.

---

### Register reuse and cache tiling

| Technique | What the code does |
|---|---|
| **Register reuse** | Four registers hold a 4 × 4 block of C. The kernel stores the totals after accumulating the current tile’s contributions. |
| **Cache tiling** | The outer C loops work on larger groups of rows, columns, and contributions so the input chunks can be reused. |
| **8 × 8 experiment** | Sixteen registers hold 64 totals. Each `fmla` still updates four lanes. |

**One tile contains many register blocks.**

---

### NEON result and correctness

**Worked example, first row of C** `[12, 24, 36, 48]`, matching sequential C.

Show **SIMD + Tile** for size 67 in the same benchmark output. Then run the correctness suite:

```sh
make test
```

All four NEON variants passed at all 22 tested sizes.

**Size 67.** Full blocks cover 64 × 64. NEON handles the bottom three rows across the first 64 columns. Scalar dot products handle the last three columns across all rows.

---

## 7. Result presentation

### Live timing

Return to the benchmark output for sizes **67, 256, and 512**. It reports timings and speedup.

- **Correctness.** The benchmark warms up each implementation, then checks each optimized output against sequential C before timing it.
- **Timing.** A wall-clock timer measures repeated calls. The reported time is per multiplication.
- **Speedup.** Sequential time ÷ tiled 4 × 4 NEON time.

**GFLOPS** reports billions of floating-point operations per second. The benchmark uses `2N³` operations for an `N × N` product.

---

### Throughput across matrix sizes

**Recorded results from Ivan’s M3 Pro hardware scaling run**, using a NEON tile size of 64.

[View throughput by matrix size](results/m3-pro/charts/gflops.png)

**Both NEON versions beat sequential C at all 12 tested sizes.** The 8 × 8 kernel also has higher throughput than the 4 × 4 kernel at all 12 sizes. Higher GFLOPS means more work per second.

---

### Implementation comparison at 1,024 × 1,024

| Implementation | Average wall-clock time | GFLOPS |
|---|---:|---:|
| Sequential C | 187.35 ms | 11.5 |
| Tiled NEON 4 × 4 | 64.93 ms | 33.1 |
| Tiled NEON 8 × 8 | 28.75 ms | 74.7 |
| Apple Accelerate | 1.39 ms | 1543.4 |

**Tiled NEON 4 × 4 was 2.89× as fast as sequential C.** Apple Accelerate is the optimized library reference.

[View the log-scale throughput graph with Apple Accelerate](results/m3-pro/charts/gflops_with_accelerate.png)

---

### Which changes affected runtime?

[View the optimization speedup breakdown](results/m3-pro/charts/speedup_breakdown.png)

At **4,096 × 4,096**, the staged benchmark shows where tiling helped:

| Implementation | Average wall-clock time |
|---|---:|
| Sequential C | 12.005 s |
| SIMD only | 4.783 s |
| SIMD + register reuse, untiled | 19.180 s |
| SIMD + register reuse + cache tiling | 5.109 s |

The untiled reuse version took longer than SIMD alone at this size. Tiling recovered most of that loss. The fully tiled version was **2.35× as fast as sequential C** in this separate run.

- [M3 Pro benchmark results and method](results.txt#L139-L199)
- [View the tile-size sweep graph](results/m3-pro/charts/tile_sweep.png)

---

### Three-Mac comparison

The **M1 Air** was the project’s primary test machine. The **M3 Pro** was used for the hardware scaling comparison, and the **M4 Air** shows how the same code ran on a newer MacBook Air. All three machines used the same 12 sizes and default tile size of 64.

Throughput is in GFLOPS. Speedup compares each Mac with its own sequential C run.

| Matrix side | Machine | Sequential | NEON 4 × 4 | NEON 8 × 8 | 4 × 4 speedup |
|---:|---|---:|---:|---:|---:|
| 1,024 | Carlos (M1 Air) | 6.05 | 26.40 | 60.02 | 4.36× |
| 1,024 | Ivan (M3 Pro) | 11.46 | 33.08 | 74.68 | 2.89× |
| 1,024 | Lance (M4 Air) | 11.92 | 35.70 | 79.68 | 3.00× |
| 4,096 | Carlos (M1 Air) | 6.08 | 24.64 | 45.66 | 4.05× |
| 4,096 | Ivan (M3 Pro) | 11.49 | 27.30 | 50.78 | 2.38× |
| 4,096 | Lance (M4 Air) | 11.00 | 26.92 | 52.43 | 2.45× |

**Speedup and throughput answer different questions.** At size 1,024, the M1 Air showed the largest 4 × 4 speedup, and the M4 Air delivered the highest 4 × 4 throughput in these runs. The M1 Air started from a lower sequential baseline.

These measurements come from three separate machines with their own software and test conditions. All three runs are recorded in the project’s benchmark log.

- [Carlos’s M1 Air results](results/m1-air/)
- [Ivan’s M3 Pro results](results/m3-pro/)
- [Lance’s M4 Air results](results/m4-air/)
