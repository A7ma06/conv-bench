# conv-bench

fp32 2D convolution in C++, taken from naive loops to a packed **AVX2/FMA GEMM** with **OpenMP**, then measured against a roofline and **OpenBLAS** on ResNet-50 layers.

## Implementations

| Variant | Method |
|---|---|
| `naive` | 6-deep loop nest, bounds check in the inner loop (reference) |
| `reordered` | Loops reordered so the inner loop runs along an output row and vectorises |
| `im2col+blocked` | Input patches unrolled into a matrix, conv becomes one cache-tiled GEMM |
| `im2col+packed_avx2` | BLIS-style GEMM: packed A/B panels + 6×16 register-tiled FMA microkernel |
| `im2col+packed_avx2_omp` | Same, each thread owns a slice of C split along the larger dimension |

### Packed GEMM

```
for jc in N step 3072          B block   -> L3
  for pc in K step 256          pack B    -> KC x NC
    for ic in M step 144        pack A    -> MC x KC  (L2)
      for jr in NC step 16      B strip   -> KC x 16  (L1)
        for ir in MC step 6     kernel: C[6x16] += A[6xKC] * B[KCx16]
```

The microkernel keeps the 6×16 C tile in **12 ymm registers**. Each `k` step does 2 loads, 6 broadcasts and 12 FMAs.

## Results

**Platform:** 2 vCPU Intel Xeon (cloud VM), GCC `-O3 -march=native`, AVX2, batch 1

| Layer | GEMM (M×N×K) | Naive | Packed 1T | Packed 2T | Speed-up |
|---|---|---:|---:|---:|---:|
| conv1 7×7 s2 | 64×12544×147 | 134.0 ms | 7.40 ms | 4.19 ms | 32× |
| res2 3×3 | 64×3136×576 | 130.2 ms | 5.85 ms | 2.95 ms | 44× |
| res3 3×3 | 128×784×1152 | 123.1 ms | 3.55 ms | 1.93 ms | 64× |
| res4 3×3 | 256×196×2304 | 119.4 ms | 2.95 ms | 1.62 ms | **74×** |
| res5 3×3 | 512×49×4608 | 119.3 ms | 3.77 ms | 1.92 ms | 62× |

<img src="results/throughput.png" width="760">

### Roofline

| Ceiling | 1 thread | 2 threads |
|---|---:|---:|
| AVX2 FMA peak (measured) | 122 GFLOP/s | 243 GFLOP/s |
| DRAM triad (measured) | 11 GB/s | 20 GB/s |

Every layer sits at 24–166 FLOP/B, right of the ridge point, so it is **compute-bound**. The gap to peak belongs to the kernel, not to memory.

<img src="results/roofline.png" width="620">

### GEMM vs OpenBLAS

Same im2col shapes, GEMM only. OpenBLAS picked its **Haswell (AVX2)** kernel on this machine, so both sides use the same ISA.

| Layer | This (1T) | % of OpenBLAS (1T) | % of OpenBLAS (2T) |
|---|---:|---:|---:|
| conv1 | 44.0 GFLOP/s | 57% | 49% |
| res2 | 54.5 GFLOP/s | 65% | 65% |
| res3 | 86.8 GFLOP/s | 91% | 97% |
| res4 | **93.2 GFLOP/s** | **94%** | 88% |
| res5 | 64.8 GFLOP/s | 82% | 100% |

- **res3/res4:** balanced shapes, the microkernel runs at 71–76% of FMA peak.
- **conv1/res2:** M = 64, so each packed B panel is reused only 64 times and packing dominates. im2col adds another 24–30%.
- **res5:** N = 49 leaves a 1-column edge tile, wasting about 1/4 of the FMAs.

<img src="results/vs_openblas.png" width="760">

## Verification

Every variant is checked against `naive` with `max|ref - out| / max|ref|`. The run fails if any error exceeds `1e-4`.

| Variant | Max relative error |
|---|---:|
| reordered, blocked | 0 |
| packed (1T / 2T) | ≤ 3.1e-6 |

The only error source is fp32 summation order.

## Build

Needs a C++17 compiler with OpenMP, CMake 3.16+ and an AVX2 CPU.

```
cmake -S . -B build
cmake --build build -j
```

## Run

```
./build/conv_bench results              # writes results/*.csv
./build/conv_bench results --quick      # fewer reps

OPENBLAS_NUM_THREADS=1 python3 scripts/openblas_baseline.py results 1
OPENBLAS_NUM_THREADS=2 python3 scripts/openblas_baseline.py results 2
python3 scripts/plot_results.py results
```

> Timings are the median of 15 runs after a warm-up (3 runs for `naive` and `reordered`). Cloud VM numbers vary by around 10% between runs.

## Layout

| Path | Contents |
|---|---|
| `include/conv.hpp` | Layer shape, FLOP/byte counts, API |
| `src/conv.cpp` | naive, reordered, im2col |
| `src/gemm.cpp` | blocked GEMM, packed AVX2 GEMM, OpenMP |
| `src/peak.cpp` | FMA peak and triad bandwidth |
| `src/main.cpp` | timing, verification, CSV output |
| `scripts/` | OpenBLAS baseline, plots |
| `results/` | CSVs, log, figures |

## Next

- Implicit GEMM: gather patches while packing B, removing the im2col copy
- 6×8 edge kernel for small N, AVX-512 kernel
- CUDA port compared against cuDNN

## License

MIT
