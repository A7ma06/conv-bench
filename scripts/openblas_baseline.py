"""Vendor-library baseline: time OpenBLAS SGEMM (through NumPy) on the exact
GEMM shapes the conv layers produce after im2col, plus the im2col copy itself.

Run with the thread count fixed *before* NumPy loads OpenBLAS:
    OPENBLAS_NUM_THREADS=1 python3 scripts/openblas_baseline.py results 1
    OPENBLAS_NUM_THREADS=2 python3 scripts/openblas_baseline.py results 2
"""
import csv
import os
import sys
import time

import numpy as np

LAYERS = [  # name, C, H, W, K, R, S, stride, pad  (must match src/main.cpp)
    ("conv1_7x7_s2", 3, 224, 224, 64, 7, 7, 2, 3),
    ("res2_3x3", 64, 56, 56, 64, 3, 3, 1, 1),
    ("res3_3x3", 128, 28, 28, 128, 3, 3, 1, 1),
    ("res4_3x3", 256, 14, 14, 256, 3, 3, 1, 1),
    ("res5_3x3", 512, 7, 7, 512, 3, 3, 1, 1),
]


def median_time(fn, reps=15):
    fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return sorted(ts)[len(ts) // 2]


def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 else "results"
    threads = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    rng = np.random.default_rng(42)
    path = os.path.join(outdir, "openblas.csv")
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["layer", "variant", "threads", "ms", "gflops"])
        for name, C, H, W, K, R, S, st, pad in LAYERS:
            P = (H + 2 * pad - R) // st + 1
            Q = (W + 2 * pad - S) // st + 1
            crs, pq = C * R * S, P * Q
            A = rng.uniform(-1, 1, (K, crs)).astype(np.float32)
            B = rng.uniform(-1, 1, (crs, pq)).astype(np.float32)
            Cm = np.empty((K, pq), dtype=np.float32)
            flops = 2.0 * K * crs * pq
            t = median_time(lambda: np.matmul(A, B, out=Cm))
            print(f"{name:13s} OpenBLAS sgemm ({threads}T): {t*1e3:7.2f} ms  {flops/t/1e9:7.2f} GFLOP/s")
            w.writerow([name, "openblas_sgemm", threads, f"{t*1e3:.4f}", f"{flops/t/1e9:.3f}"])


if __name__ == "__main__":
    main()
