#include "conv.hpp"
#include <algorithm>
#include <chrono>
#include <immintrin.h>
#include <vector>

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// 12 independent FMA chains per thread -> enough to cover latency x 2 FMA ports
double peak_gflops(int threads) {
    const long iters = 200'000'000 / 12;
    double best = 0;
    for (int rep = 0; rep < 3; rep++) {
        float sink = 0;
        double t0 = now();
#pragma omp parallel num_threads(threads) reduction(+ : sink)
        {
            __m256 acc[12], a = _mm256_set1_ps(0.999999f), b = _mm256_set1_ps(1e-7f);
            for (int i = 0; i < 12; i++) acc[i] = _mm256_set1_ps(0.001f * i);
            for (long it = 0; it < iters; it++)
                for (int i = 0; i < 12; i++) acc[i] = _mm256_fmadd_ps(acc[i], a, b);
            for (int i = 1; i < 12; i++) acc[0] = _mm256_add_ps(acc[0], acc[i]);
            sink += _mm256_cvtss_f32(acc[0]);
        }
        double dt = now() - t0;
        if (sink == 12345.0f) return -1;  // keeps the loop from being optimised out
        best = std::max(best, threads * iters * 12 * 16.0 / dt / 1e9);
    }
    return best;
}

// STREAM triad a = b + 3c on 256 MiB arrays (2 reads + 1 write counted)
double triad_gbs(int threads) {
    const size_t n = 64 << 20;
    std::vector<float> a(n), b(n, 1.0f), c(n, 2.0f);
    double best = 0;
    for (int rep = 0; rep < 5; rep++) {
        double t0 = now();
#pragma omp parallel for num_threads(threads)
        for (size_t i = 0; i < n; i++) a[i] = b[i] + 3.0f * c[i];
        best = std::max(best, 12.0 * n / (now() - t0) / 1e9);
    }
    return a[n / 2] == 7.0f ? best : -1;
}
