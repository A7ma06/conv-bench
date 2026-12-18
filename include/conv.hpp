#pragma once
#include <string>

// fp32 conv2d, batch 1, NCHW. in: C*H*W, w: K*C*R*S, out: K*P*Q
struct Shape {
    std::string name;
    int C, H, W, K, R, S, stride, pad;

    int P() const { return (H + 2 * pad - R) / stride + 1; }
    int Q() const { return (W + 2 * pad - S) / stride + 1; }
    double flops() const { return 2.0 * K * C * R * S * P() * Q(); }
    double bytes() const { return 4.0 * (double(C) * H * W + double(K) * C * R * S + double(K) * P() * Q()); }
};

void conv_naive(const Shape& s, const float* in, const float* w, float* out);
void conv_reordered(const Shape& s, const float* in, const float* w, float* out);
void im2col(const Shape& s, const float* in, float* col, bool parallel = false);

// C[MxN] = A[MxK] * B[KxN], row-major
void gemm_blocked(int M, int N, int K, const float* A, const float* B, float* C);
void gemm_packed(int M, int N, int K, const float* A, const float* B, float* C);
void gemm_packed_omp(int M, int N, int K, const float* A, const float* B, float* C);

double peak_gflops(int threads);
double triad_gbs(int threads);
