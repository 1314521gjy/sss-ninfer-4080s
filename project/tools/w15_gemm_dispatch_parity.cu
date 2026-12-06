// W15: gemm_f32 switches numerical path at 8 rows.
//
// kernels.cu:3043-3067: n <= kGemvRows (8) runs gemv_kernel<n>; n > 8 runs cublasSgemm. The
// executor calls it with n = the call's row count for the sinks (executor.cpp:2291), the K/V
// convolution taps (:2296, :2298) and the MoE router (:2588). A decode call of 1..8 rows and a
// verification call of 9..16 rows therefore take two different implementations of the same product.
// The router's logits pick the experts, so a 1-ulp difference there can change the output text.
//
// Shapes are the release's: hidden 2304, query_heads 24, kv_heads 8 (taps m = kv_heads * 4), and
// num_experts 128 (Inkling-2-Mini ... .conversion.json).
//
// Fix under test: NINFER_INK2_GEMV_CHUNK=1 makes n > 8 run the same gemv_kernel in blocks of <= 8
// rows instead of cublasSgemm. Unset (default): today's path.
//
// Method: the same weight, row j's activation identical in every call; compare each row of an
// n-row call against its own singleton, on the FP32 output. Guards: 0xFF poison, unwritten/nan,
// same-call repeat determinism, non-vacuity, positive control (one activation value perturbed).
//
// Build: build/w15/build-gemv.bat + build/w15/link-gemv.bat.

#include "models/inkling2/kernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace ninfer::models::inkling2;

namespace {

constexpr int kK = 2304; // hidden, the release's (+ the taps/router/sinks all use it)
constexpr int kN = 16;

#define CU(x)                                                                                      \
    do {                                                                                           \
        const cudaError_t e = (x);                                                                 \
        if (e != cudaSuccess) {                                                                    \
            std::printf("CUDA ERROR %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__);    \
            std::exit(2);                                                                          \
        }                                                                                          \
    } while (0)

float keyed(int row, int d) {
    unsigned x = unsigned(row) * 2654435761u + unsigned(d) * 2246822519u + 7u;
    x ^= x >> 15;
    x *= 668265263u;
    x ^= x >> 13;
    return (float(x & 0xFFFFFF) / float(0xFFFFFF)) * 2.0f - 1.0f;
}

struct Shape {
    const char* name;
    int m;
};

struct Out {
    std::vector<float> v; // [n][m]
    int unwritten = 0, nans = 0;
    float amax = 0.0f;
};

Out run(int m, int n, const float* w, const float* x, float* out) {
    CU(cudaMemset(out, 0xFF, std::size_t(kN) * m * 4));
    kernels::gemm_f32(m, n, kK, w, x, out, 0);
    CU(cudaDeviceSynchronize());
    Out r;
    r.v.resize(std::size_t(n) * m);
    CU(cudaMemcpy(r.v.data(), out, r.v.size() * 4, cudaMemcpyDeviceToHost));
    for (float f : r.v) {
        unsigned u;
        std::memcpy(&u, &f, 4);
        if (u == 0xFFFFFFFFu) { ++r.unwritten; }
        if (!std::isfinite(f)) { ++r.nans; }
        else { r.amax = std::fmax(r.amax, std::fabs(f)); }
    }
    return r;
}

int bitdiff(const float* a, const float* b, int n) {
    int d = 0;
    for (int i = 0; i < n; ++i) {
        unsigned x, y;
        std::memcpy(&x, a + i, 4);
        std::memcpy(&y, b + i, 4);
        if (x != y) { ++d; }
    }
    return d;
}

double maxrel(const float* a, const float* b, int n) {
    double w = 0.0;
    for (int i = 0; i < n; ++i) {
        const double d = std::fabs(double(a[i]) - double(b[i]));
        w = std::fmax(w, d / std::fmax(1e-30, std::fabs(double(a[i]))));
    }
    return w;
}

} // namespace

int main() {
    CU(cudaSetDevice(0));
    const char* chunk_env = std::getenv("NINFER_INK2_GEMV_CHUNK");
    const bool chunked    = chunk_env != nullptr && chunk_env[0] != '\0' && chunk_env[0] != '0';
    std::printf("NINFER_INK2_GEMV_CHUNK=%s (unset/0: cuBLAS past 8 rows; 1: gemv in blocks of 8)\n",
                chunk_env != nullptr ? chunk_env : "<unset>");
    int failures = 0;
    const Shape shapes[] = {{"sinks    (m=query_heads=24, k=2304)", 24},
                            {"taps     (m=kv_heads*kTaps=32, k=2304)", 32},
                            {"router   (m=num_experts=128, k=2304)", 128}};
    for (const auto& s : shapes) {
        const int m = s.m;
        std::vector<float> hw(std::size_t(m) * kK), hx(std::size_t(kN) * kK);
        for (int r = 0; r < m; ++r) {
            for (int d = 0; d < kK; ++d) { hw[std::size_t(r) * kK + d] = keyed(r + 1000, d) * 0.02f; }
        }
        for (int j = 0; j < kN; ++j) {
            for (int d = 0; d < kK; ++d) { hx[std::size_t(j) * kK + d] = keyed(j, d); }
        }
        float *w = nullptr, *x = nullptr, *out = nullptr;
        CU(cudaMalloc(&w, hw.size() * 4));
        CU(cudaMalloc(&x, hx.size() * 4));
        CU(cudaMalloc(&out, std::size_t(kN) * m * 4));
        CU(cudaMemcpy(w, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));

        std::vector<Out> single(kN);
        for (int j = 0; j < kN; ++j) {
            // Row j alone: copy its k values to the front of a scratch activation.
            float* x1 = nullptr;
            CU(cudaMalloc(&x1, std::size_t(kK) * 4));
            CU(cudaMemcpy(x1, x + std::size_t(j) * kK, std::size_t(kK) * 4,
                          cudaMemcpyDeviceToDevice));
            single[j] = run(m, 1, w, x1, out);
            CU(cudaFree(x1));
        }
        std::printf("\n=== %s, k=%d ===\n", s.name, kK);
        for (int n : {1, 2, 4, 8, 9, 10, 12, 16}) {
            const Out r  = run(m, n, w, x, out);
            const Out r2 = run(m, n, w, x, out);
            int differ = 0, worst = 0;
            double rel = 0.0;
            for (int j = 0; j < n; ++j) {
                const float* a = r.v.data() + std::size_t(j) * m;
                const float* b = single[j].v.data();
                const int d    = bitdiff(a, b, m);
                if (d) { ++differ; }
                worst = std::max(worst, d);
                rel   = std::fmax(rel, maxrel(a, b, m));
            }
            const bool nondet = r.v != r2.v;
            std::printf("  n %2d (%s): %2d/%2d rows differ (worst %3d/%d)  max rel %.3e  unwr %d nan %d "
                        "nondet %d amax %.3f  %s\n",
                        n, n <= 8 ? "gemv" : (chunked ? "gemv x2" : "cuBLAS"), differ, n, worst, m, rel, r.unwritten,
                        r.nans, int(nondet), r.amax,
                        differ == 0 && !nondet ? "SAME" : "*** DIFFER ***");
            if ((n <= 8 || chunked) && (differ != 0 || nondet)) { ++failures; }
            if (r.unwritten != 0 || r.nans != 0 || r.amax < 1e-6f) { ++failures; }
        }
        {
            std::vector<float> px = hx;
            px[0] += 0.001f;
            CU(cudaMemcpy(x, px.data(), px.size() * 4, cudaMemcpyHostToDevice));
            float* x1 = nullptr;
            CU(cudaMalloc(&x1, std::size_t(kK) * 4));
            CU(cudaMemcpy(x1, x, std::size_t(kK) * 4, cudaMemcpyDeviceToDevice));
            const Out p = run(m, 1, w, x1, out);
            const int d = bitdiff(p.v.data(), single[0].v.data(), m);
            std::printf("  control: one activation value +0.001 -> %d/%d words differ  %s\n", d, m,
                        d > 0 ? "OK" : "!! INSENSITIVE");
            if (d == 0) { ++failures; }
            CU(cudaFree(x1));
            CU(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        }
        CU(cudaFree(w));
        CU(cudaFree(x));
        CU(cudaFree(out));
    }
    std::printf("\nRESULT: %d guard failures / unexpected findings\n", failures);
    return failures == 0 ? 0 : 1;
}