#include "conv.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <omp.h>

using std::min;

// cache-tiled i-k-j loops, compiler vectorises the inner j loop
void gemm_blocked(int M, int N, int K, const float* A, const float* B, float* C) {
    const int TM = 64, TN = 256, TK = 128;
    memset(C, 0, sizeof(float) * M * N);
    for (int i0 = 0; i0 < M; i0 += TM)
        for (int k0 = 0; k0 < K; k0 += TK)
            for (int j0 = 0; j0 < N; j0 += TN)
                for (int i = i0; i < min(i0 + TM, M); i++)
                    for (int k = k0; k < min(k0 + TK, K); k++) {
                        float a = A[i * K + k];
#pragma omp simd
                        for (int j = j0; j < min(j0 + TN, N); j++) C[i * N + j] += a * B[k * N + j];
                    }
}

// ---- packed GEMM (BLIS style) ----
// loops: jc(NC) -> pc(KC) -> ic(MC) -> jr(NR) -> ir(MR) -> 6x16 microkernel
// MC*KC floats of A sit in L2, a KC*NR strip of B sits in L1
const int MR = 6, NR = 16, MC = 144, KC = 256, NC = 3072;

// A block -> panels of 6 rows, stored column by column (zero padded)
static void pack_A(int mc, int kc, const float* A, int lda, float* Ap) {
    for (int i = 0; i < mc; i += MR)
        for (int p = 0; p < kc; p++)
            for (int ii = 0; ii < MR; ii++)
                *Ap++ = i + ii < mc ? A[(i + ii) * lda + p] : 0.0f;
}

// B block -> panels of 16 columns, stored row by row (zero padded)
static void pack_B(int kc, int nc, const float* B, int ldb, float* Bp) {
    for (int j = 0; j < nc; j += NR)
        for (int p = 0; p < kc; p++, Bp += NR) {
            int n = min(NR, nc - j);
            memcpy(Bp, B + p * ldb + j, n * sizeof(float));
            memset(Bp + n, 0, (NR - n) * sizeof(float));
        }
}

// C[6x16] += A panel * B panel. 12 ymm accumulators, 2 loads + 6 broadcasts + 12 FMAs per step.
// Accumulators are named variables (not an array) so gcc keeps them in registers.
#define FMA_ROW(i, x, y) { __m256 a = _mm256_broadcast_ss(Ap + i); x = _mm256_fmadd_ps(a, b0, x); y = _mm256_fmadd_ps(a, b1, y); }
static void kernel(int kc, const float* Ap, const float* Bp, float* C, int ldc, int mr, int nr) {
    __m256 c00{}, c01{}, c10{}, c11{}, c20{}, c21{}, c30{}, c31{}, c40{}, c41{}, c50{}, c51{};
    for (int p = 0; p < kc; p++, Ap += MR, Bp += NR) {
        __m256 b0 = _mm256_load_ps(Bp), b1 = _mm256_load_ps(Bp + 8);
        FMA_ROW(0, c00, c01) FMA_ROW(1, c10, c11) FMA_ROW(2, c20, c21)
        FMA_ROW(3, c30, c31) FMA_ROW(4, c40, c41) FMA_ROW(5, c50, c51)
    }
    __m256 c[MR][2] = {{c00, c01}, {c10, c11}, {c20, c21}, {c30, c31}, {c40, c41}, {c50, c51}};
    if (mr == MR && nr == NR) {  // full tile: add straight into C
        for (int i = 0; i < MR; i++) {
            float* row = C + i * ldc;
            _mm256_storeu_ps(row, _mm256_add_ps(_mm256_loadu_ps(row), c[i][0]));
            _mm256_storeu_ps(row + 8, _mm256_add_ps(_mm256_loadu_ps(row + 8), c[i][1]));
        }
        return;
    }
    alignas(32) float tile[MR][NR];  // edge tile: only copy the valid part
    for (int i = 0; i < MR; i++) {
        _mm256_store_ps(tile[i], c[i][0]);
        _mm256_store_ps(tile[i] + 8, c[i][1]);
    }
    for (int i = 0; i < mr; i++)
        for (int j = 0; j < nr; j++) C[i * ldc + j] += tile[i][j];
}

struct Buffers {
    float* Ap = (float*)aligned_alloc(64, sizeof(float) * (MC + MR) * KC);
    float* Bp = (float*)aligned_alloc(64, sizeof(float) * (NC + NR) * KC);
    ~Buffers() { free(Ap); free(Bp); }
};

// computes columns [n0, n1) of C. ldc = N
static void gemm_range(int M, int N, int K, const float* A, const float* B, float* C, int n0, int n1) {
    static thread_local Buffers buf;
    for (int i = 0; i < M; i++) memset(C + i * N + n0, 0, sizeof(float) * (n1 - n0));
    for (int jc = n0; jc < n1; jc += NC) {
        int nc = min(NC, n1 - jc);
        for (int pc = 0; pc < K; pc += KC) {
            int kc = min(KC, K - pc);
            pack_B(kc, nc, B + pc * N + jc, N, buf.Bp);
            for (int ic = 0; ic < M; ic += MC) {
                int mc = min(MC, M - ic);
                pack_A(mc, kc, A + ic * K + pc, K, buf.Ap);
                for (int jr = 0; jr < nc; jr += NR)
                    for (int ir = 0; ir < mc; ir += MR)
                        kernel(kc, buf.Ap + ir * kc, buf.Bp + jr * kc, C + (ic + ir) * N + jc + jr, N,
                               min(MR, mc - ir), min(NR, nc - jr));
            }
        }
    }
}

void gemm_packed(int M, int N, int K, const float* A, const float* B, float* C) {
    gemm_range(M, N, K, A, B, C, 0, N);
}

// each thread owns a slice of C, split along the bigger dimension
// (late layers have N = 49, so a column split would leave a thread idle)
void gemm_packed_omp(int M, int N, int K, const float* A, const float* B, float* C) {
#pragma omp parallel
    {
        int T = omp_get_num_threads(), t = omp_get_thread_num();
        if (M > N) {
            int per = ((M + MR - 1) / MR + T - 1) / T * MR;
            int m0 = min(M, t * per), m1 = min(M, m0 + per);
            if (m0 < m1) gemm_range(m1 - m0, N, K, A + m0 * K, B, C + m0 * N, 0, N);
        } else {
            int per = ((N + NR - 1) / NR + T - 1) / T * NR;
            int n0 = min(N, t * per), n1 = min(N, n0 + per);
            if (n0 < n1) gemm_range(M, N, K, A, B, C, n0, n1);
        }
    }
}
