// W12: does a dense GGUF vector product give one column the same bits whatever the column count?
//
// This is the head / dense-projection question W6 left open ("dense 向量核与 q8 head 的 >8 仍未测").
// The head is the last product before logits, so a difference here flips argmax directly.
//
// Why it might differ: ggml_bridge_vec.cuh:44-62, cooperative_loads<type>(width) returns false for
// width > 8. A Q4_K / Q6_K dense weight therefore takes the cooperative kernel at 1..8 columns and
// a different one at 9..16 -- a column-count-dependent numerical path, not just a tile width.
//
// Method: the same weight, and column j's activation identical in every call. Run columns = C for
// C in 1..16 and compare each column against its own singleton (C=1) call, on the FP32 output.
// Guards as W6: 0xFF poison, unwritten/nan, same-call repeat determinism, non-vacuity, and a
// positive control (perturb one activation byte -> must DIFFER).
//
// Build: build/w12/build-dense.bat + build/w12/link-dense.bat.

#include "ggml_bridge.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using ninfer::ops::gguf::GgmlType;
namespace gguf = ninfer::ops::gguf;

namespace {

constexpr int kK    = 2048;
constexpr int kRows = 512;
constexpr int kCols = 16;

#define CU(x)                                                                                      \
    do {                                                                                           \
        const cudaError_t e = (x);                                                                 \
        if (e != cudaSuccess) {                                                                    \
            std::printf("CUDA ERROR %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__);    \
            std::exit(2);                                                                          \
        }                                                                                          \
    } while (0)

std::uint32_t g_lcg = 0x12345678u;
std::uint32_t lcg() {
    g_lcg = g_lcg * 1664525u + 1013904223u;
    return g_lcg;
}

struct TypeInfo {
    const char* name;
    GgmlType type;
    int elems = 0, bytes = 0;
    int scale_off = 0; // the half d's offset in a block
    bool dmin     = false;
};

std::vector<TypeInfo> types() {
    std::vector<TypeInfo> v;
    const struct {
        const char* n;
        GgmlType t;
        int so;
        bool dm;
    } raw[] = {{"Q8_0", GgmlType::Q8_0, 0, false},
               {"Q6_K", GgmlType::Q6_K, -2, false},
               {"Q4_K", GgmlType::Q4_K, 0, true},
               {"Q5_K", GgmlType::Q5_K, 0, true}};
    for (const auto& r : raw) {
        TypeInfo ti;
        ti.name = r.n;
        ti.type = r.t;
        const auto shape = gguf::block_shape(r.t);
        ti.elems         = shape.elements;
        ti.bytes         = shape.bytes;
        ti.scale_off     = r.so == -2 ? shape.bytes - 2 : r.so;
        ti.dmin          = r.dm;
        v.push_back(ti);
    }
    return v;
}

std::vector<std::uint8_t> make_weights(const TypeInfo& ti) {
    const int blocks = kK / ti.elems;
    const std::size_t row_bytes = std::size_t(blocks) * ti.bytes;
    std::vector<std::uint8_t> w(row_bytes * kRows);
    const __half d = __float2half(0.004f);
    for (int r = 0; r < kRows; ++r) {
        std::uint8_t* row = w.data() + std::size_t(r) * row_bytes;
        for (int b = 0; b < blocks; ++b) {
            std::uint8_t* blk = row + std::size_t(b) * ti.bytes;
            for (int i = 0; i < ti.bytes; ++i) { blk[i] = std::uint8_t(lcg() >> 24); }
            std::memcpy(blk + ti.scale_off, &d, 2);
            if (ti.dmin) {
                const __half z = __float2half(0.0f);
                std::memcpy(blk + ti.scale_off + 2, &z, 2);
            }
        }
    }
    return w;
}

// Column j's bytes are a function of j alone, so they are identical in every call that holds it.
void fill_column(std::uint8_t* qs, __half2* ds, int j) {
    for (int i = 0; i < kK; ++i) { qs[i] = std::uint8_t((unsigned(j) * 7919u + unsigned(i) * 104729u) >> 3); }
    for (int b = 0; b < kK / 32; ++b) {
        int sum = 0;
        for (int i = 0; i < 32; ++i) { sum += int(std::int8_t(qs[b * 32 + i])); }
        ds[b] = __floats2half2_rn(0.004f + 0.001f * float((j + b) % 5), float(sum));
    }
}

std::vector<std::uint8_t> make_activation(int columns) {
    const std::size_t off = gguf::vector_activation_scales_offset(kK, columns);
    std::vector<std::uint8_t> a(gguf::vector_activation_bytes(kK, columns), 0);
    for (int j = 0; j < columns; ++j) {
        fill_column(a.data() + std::size_t(j) * kK,
                    reinterpret_cast<__half2*>(a.data() + off + std::size_t(j) * (kK / 32) * 4), j);
    }
    return a;
}

struct Out {
    std::vector<float> v; // [columns][kRows]
    int unwritten = 0, nans = 0;
    float amax = 0.0f;
};

Out run(const TypeInfo& ti, void* w, void* act, float* out, int columns, int rows) {
    CU(cudaMemset(out, 0xFF, std::size_t(columns) * kRows * 4));
    gguf::VectorOutput o;
    o.f32           = out;
    o.column_stride = kRows;
    gguf::vector_product(ti.type, w, std::size_t(kK / ti.elems) * ti.bytes, rows, kK, act, columns,
                         o, 0);
    CU(cudaDeviceSynchronize());
    Out r;
    r.v.resize(std::size_t(columns) * kRows);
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

} // namespace

int main() {
    CU(cudaSetDevice(0));
    int failures = 0;
    float* out = nullptr;
    CU(cudaMalloc(&out, std::size_t(kCols) * kRows * 4));
    // Singletons: one call per column, its own activation.
    for (const auto& ti : types()) {
        const auto host_w = make_weights(ti);
        void* w = nullptr;
        CU(cudaMalloc(&w, host_w.size()));
        CU(cudaMemcpy(w, host_w.data(), host_w.size(), cudaMemcpyHostToDevice));
        const std::size_t row_bytes = std::size_t(kK / ti.elems) * ti.bytes;

        std::vector<Out> single(kCols);
        for (int j = 0; j < kCols; ++j) {
            const auto a = make_activation(1);
            // Column j's bytes, in a one-column buffer.
            std::vector<std::uint8_t> aj = a;
            fill_column(aj.data(),
                        reinterpret_cast<__half2*>(aj.data() +
                                                   gguf::vector_activation_scales_offset(kK, 1)),
                        j);
            void* act = nullptr;
            CU(cudaMalloc(&act, aj.size()));
            CU(cudaMemcpy(act, aj.data(), aj.size(), cudaMemcpyHostToDevice));
            single[j] = run(ti, w, act, out, 1, kRows);
            CU(cudaFree(act));
        }

        std::printf("\n=== %s  (block %d elems / %d bytes, k=%d rows=%d) ===\n", ti.name, ti.elems,
                    ti.bytes, kK, kRows);
        for (int C : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16}) {
            const auto a = make_activation(C);
            void* act = nullptr;
            CU(cudaMalloc(&act, a.size()));
            CU(cudaMemcpy(act, a.data(), a.size(), cudaMemcpyHostToDevice));
            const Out r  = run(ti, w, act, out, C, kRows);
            const Out r2 = run(ti, w, act, out, C, kRows);
            int differ = 0, worst = 0;
            for (int j = 0; j < C; ++j) {
                const int d = bitdiff(r.v.data() + std::size_t(j) * kRows, single[j].v.data(), kRows);
                if (d) { ++differ; }
                worst = std::max(worst, d);
            }
            const bool nondet = r.v != r2.v;
            std::printf("  columns %2d: %2d/%2d columns differ (worst %4d/%d words)  unwr %d nan %d "
                        "nondet %d amax %.4f  %s\n",
                        C, differ, C, worst, kRows, r.unwritten, r.nans, int(nondet), r.amax,
                        differ == 0 && !nondet ? "SAME" : "*** DIFFER ***");
            if (differ != 0 || nondet || r.unwritten != 0 || r.nans != 0) { ++failures; }
            if (r.amax < 1e-6f) {
                std::printf("     !! vacuous\n");
                ++failures;
            }
            CU(cudaFree(act));
        }
        // Positive control: one activation byte perturbed, the singleton must change.
        {
            auto a = make_activation(1);
            a[0]   = std::uint8_t(a[0] + 1);
            void* act = nullptr;
            CU(cudaMalloc(&act, a.size()));
            CU(cudaMemcpy(act, a.data(), a.size(), cudaMemcpyHostToDevice));
            const Out p = run(ti, w, act, out, 1, kRows);
            const int d = bitdiff(p.v.data(), single[0].v.data(), kRows);
            std::printf("  control: one activation byte +1 -> %d/%d words differ  %s\n", d, kRows,
                        d > 0 ? "OK (probe reads real data)" : "!! PROBE INSENSITIVE");
            if (d == 0) { ++failures; }
            CU(cudaFree(act));
        }
        CU(cudaFree(w));
    }
    CU(cudaFree(out));
    std::printf("\nRESULT: %d column-count configurations DIFFER or failed a guard\n", failures);
    return failures == 0 ? 0 : 1;
}