#include "conv.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <omp.h>
#include <random>
#include <vector>

using std::vector;

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// median of `reps` runs after one warm-up, in seconds
static double bench(const std::function<void()>& f, int reps) {
    f();
    vector<double> t;
    for (int i = 0; i < reps; i++) {
        double t0 = now();
        f();
        t.push_back(now() - t0);
    }
    std::sort(t.begin(), t.end());
    return t[reps / 2];
}

static double rel_err(const vector<float>& ref, const vector<float>& out) {
    double diff = 0, mag = 0;
    for (size_t i = 0; i < ref.size(); i++) {
        diff = std::max(diff, (double)std::fabs(ref[i] - out[i]));
        mag = std::max(mag, (double)std::fabs(ref[i]));
    }
    return diff / mag;
}

int main(int argc, char** argv) {
    std::string dir = argc > 1 ? argv[1] : "results";
    bool quick = argc > 2 && std::string(argv[2]) == "--quick";
    int slow = quick ? 1 : 3, fast = quick ? 3 : 15, T = omp_get_max_threads();

    // ResNet-50 layers, batch 1. The 3x3 ones all cost ~231 MFLOP with very different shapes
    vector<Shape> layers = {
        {"conv1_7x7_s2", 3, 224, 224, 64, 7, 7, 2, 3},
        {"res2_3x3", 64, 56, 56, 64, 3, 3, 1, 1},
        {"res3_3x3", 128, 28, 28, 128, 3, 3, 1, 1},
        {"res4_3x3", 256, 14, 14, 256, 3, 3, 1, 1},
        {"res5_3x3", 512, 7, 7, 512, 3, 3, 1, 1},
    };

    double pk1 = peak_gflops(1), pkT = peak_gflops(T), bw1 = triad_gbs(1), bwT = triad_gbs(T);
    printf("FMA peak  %.1f GFLOP/s (1T)  %.1f GFLOP/s (%dT)\n", pk1, pkT, T);
    printf("Triad BW  %.1f GB/s (1T)  %.1f GB/s (%dT)\n\n", bw1, bwT, T);
    FILE* fm = fopen((dir + "/machine.csv").c_str(), "w");
    if (!fm) { perror("results dir"); return 1; }
    fprintf(fm, "threads,peak_gflops,bandwidth_gbs\n1,%.3f,%.3f\n%d,%.3f,%.3f\n", pk1, bw1, T, pkT, bwT);
    fclose(fm);

    FILE* f = fopen((dir + "/results.csv").c_str(), "w");
    fprintf(f, "layer,variant,threads,ms,gflops,arith_intensity,max_rel_err\n");
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> U(-1, 1);
    int fails = 0;

    for (auto& s : layers) {
        int M = s.K, N = s.P() * s.Q(), K = s.C * s.R * s.S;
        vector<float> in(s.C * s.H * s.W), w(M * K), ref(M * N), out(M * N), col(K * N);
        for (auto& v : in) v = U(rng);
        for (auto& v : w) v = U(rng);
        double ai = s.flops() / s.bytes();
        printf("%s  GEMM %dx%dx%d  %.0f MFLOP  AI %.0f FLOP/B\n", s.name.c_str(), M, N, K, s.flops() / 1e6, ai);

        auto log = [&](const char* name, int threads, double sec, double err, double flops) {
            printf("  %-26s %7.2f ms  %7.2f GFLOP/s  err %.1e\n", name, sec * 1e3, flops / sec / 1e9, err);
            fprintf(f, "%s,%s,%d,%.4f,%.3f,%.2f,%.3e\n", s.name.c_str(), name, threads, sec * 1e3, flops / sec / 1e9, ai, err);
            if (err > 1e-4) { printf("  ^ FAILED\n"); fails++; }
        };
        auto run = [&](const char* name, int threads, int reps, std::function<void()> fn) {
            double sec = bench(fn, reps);
            log(name, threads, sec, rel_err(ref, out), s.flops());
        };

        log("naive", 1, bench([&] { conv_naive(s, in.data(), w.data(), ref.data()); }, slow), 0, s.flops());
        run("reordered", 1, slow, [&] { conv_reordered(s, in.data(), w.data(), out.data()); });
        run("im2col+blocked", 1, fast, [&] {
            im2col(s, in.data(), col.data());
            gemm_blocked(M, N, K, w.data(), col.data(), out.data());
        });
        run("im2col+packed_avx2", 1, fast, [&] {
            im2col(s, in.data(), col.data());
            gemm_packed(M, N, K, w.data(), col.data(), out.data());
        });
        run("im2col+packed_avx2_omp", T, fast, [&] {
            im2col(s, in.data(), col.data(), true);
            gemm_packed_omp(M, N, K, w.data(), col.data(), out.data());
        });
        // GEMM on its own, same work as the OpenBLAS baseline
        run("gemm_only_packed_avx2", 1, fast, [&] { gemm_packed(M, N, K, w.data(), col.data(), out.data()); });
        run("gemm_only_packed_avx2_omp", T, fast, [&] { gemm_packed_omp(M, N, K, w.data(), col.data(), out.data()); });
        log("im2col_only", 1, bench([&] { im2col(s, in.data(), col.data()); }, fast), 0, 0);
        printf("\n");
    }
    fclose(f);
    printf(fails ? "SOME VARIANTS FAILED\n" : "All variants match naive (rel err < 1e-4)\n");
    return fails != 0;
}
