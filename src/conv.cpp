#include "conv.hpp"
#include <cstring>

void conv_naive(const Shape& s, const float* in, const float* w, float* out) {
    int P = s.P(), Q = s.Q();
    for (int k = 0; k < s.K; k++)
        for (int p = 0; p < P; p++)
            for (int q = 0; q < Q; q++) {
                float acc = 0;
                for (int c = 0; c < s.C; c++)
                    for (int r = 0; r < s.R; r++)
                        for (int t = 0; t < s.S; t++) {
                            int h = p * s.stride - s.pad + r, x = q * s.stride - s.pad + t;
                            if (h < 0 || h >= s.H || x < 0 || x >= s.W) continue;
                            acc += in[(c * s.H + h) * s.W + x] * w[((k * s.C + c) * s.R + r) * s.S + t];
                        }
                out[(k * P + p) * Q + q] = acc;
            }
}

// same maths, but the inner loop runs along an output row so it vectorises
void conv_reordered(const Shape& s, const float* in, const float* w, float* out) {
    int P = s.P(), Q = s.Q();
    memset(out, 0, sizeof(float) * s.K * P * Q);
    for (int k = 0; k < s.K; k++)
        for (int c = 0; c < s.C; c++)
            for (int r = 0; r < s.R; r++)
                for (int t = 0; t < s.S; t++) {
                    float wv = w[((k * s.C + c) * s.R + r) * s.S + t];
                    int q0 = 0, q1 = Q;  // range of q that stays inside the input
                    while (q0 < Q && q0 * s.stride - s.pad + t < 0) q0++;
                    while (q1 > q0 && (q1 - 1) * s.stride - s.pad + t >= s.W) q1--;
                    for (int p = 0; p < P; p++) {
                        int h = p * s.stride - s.pad + r;
                        if (h < 0 || h >= s.H) continue;
                        float* o = out + (k * P + p) * Q;
                        const float* i = in + (c * s.H + h) * s.W - s.pad + t;
                        if (s.stride == 1) {
#pragma omp simd
                            for (int q = q0; q < q1; q++) o[q] += wv * i[q];
                        } else {
                            for (int q = q0; q < q1; q++) o[q] += wv * i[q * s.stride];
                        }
                    }
                }
}

// unroll every input patch into a column -> conv becomes one GEMM
// out[K x PQ] = w[K x CRS] * col[CRS x PQ]
void im2col(const Shape& s, const float* in, float* col, bool parallel) {
    int P = s.P(), Q = s.Q();
#pragma omp parallel for if (parallel)
    for (int c = 0; c < s.C; c++)
        for (int r = 0; r < s.R; r++)
            for (int t = 0; t < s.S; t++) {
                float* dst = col + (size_t)((c * s.R + r) * s.S + t) * P * Q;
                for (int p = 0; p < P; p++)
                    for (int q = 0; q < Q; q++) {
                        int h = p * s.stride - s.pad + r, x = q * s.stride - s.pad + t;
                        bool inside = h >= 0 && h < s.H && x >= 0 && x < s.W;
                        dst[p * Q + q] = inside ? in[(c * s.H + h) * s.W + x] : 0.0f;
                    }
            }
}
