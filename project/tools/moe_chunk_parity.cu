// W6 v2 · MoE chunk bit-parity test (compiled separately from the engine; RUN on GPU).
//
// v1 (W4) reported differences that turned out to be unusable: the per-token leg passed
// column_group=1 with columns=1 (out-of-bounds activation reads -> NaN), and the chunk
// comparisons were non-deterministic across processes (-16465.9 vs -16394.9), i.e. some
// outputs were never written and the comparison read stale device memory. v2 fixes both:
//   * every output buffer is poisoned with 0xFF (NaN) before the call; unwritten positions
//     and NaN results are counted and reported instead of being compared;
//   * the per-token leg uses column_group = per_token = top_k with columns = 1 (all of a
//     token's pairs share its one column), the only valid geometry;
//   * every chunk is run twice: the second run must be bit-identical to the first
//     (determinism gate), otherwise the row is marked NON-DETERMINISTIC;
//   * the widening question is answered by moe_rows_kernel T = 2/4/8/16 against chunk = 1
//     as production maps it (T=1 -> moe_rows1_kernel), plus an extra rows-kernel T=1 leg.
//
// Geometry mirrors production inkling2: k=2304 ((k/32)%32=8 -> moe_rows family), 64 rows per
// expert, 8 experts, 8 tokens x top_k 8 = 64 pairs. Types NVFP4 and Q8_0. Synthetic but valid
// block layouts; only bit equality matters, so no model file is needed.
//
// Build: build/w4/build-parity.bat + build/w4/build-parity-link.bat (not part of the engine).

#include "ggml_bridge.h"

// For the T=16 and direct-T=1 legs: the production dispatch stops at 8.
#include "ggml_bridge_vec.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(status));
        std::exit(2);
    }
}

#define CK(x) check((x), #x)

constexpr int kK       = 2304;
constexpr int kRows    = 64;
constexpr int kExperts = 8;
constexpr int kTokens  = 8;
constexpr int kTopK    = 8;
constexpr int kPairs   = kTokens * kTopK;

using ninfer::ops::gguf::GgmlType;

struct TypeInfo {
    const char* name;
    GgmlType type;
    int block_elems;
    int block_bytes;
    bool half_scale; // first 2 bytes of a block are a finite half scale
};

std::uint32_t g_lcg = 0x12345678u;
std::uint32_t lcg() {
    g_lcg = g_lcg * 1664525u + 1013904223u;
    return g_lcg;
}

std::vector<std::uint8_t> make_weights(const TypeInfo& ti) {
    const int blocks            = kK / ti.block_elems;
    const std::size_t row_bytes = std::size_t(blocks) * ti.block_bytes;
    // All kExperts experts: the expert table offsets by e * kRows * row_bytes, so a single
    // expert's buffer would leave experts 1..7 reading out of bounds (the W4/W6-v1 bug).
    std::vector<std::uint8_t> w(row_bytes * kRows * kExperts);
    for (int e = 0; e < kExperts; ++e)
    for (int r = 0; r < kRows; ++r) {
        std::uint8_t* row = w.data() + (std::size_t(e) * kRows + r) * row_bytes;
        for (int b = 0; b < blocks; ++b) {
            std::uint8_t* blk = row + std::size_t(b) * ti.block_bytes;
            for (int i = 0; i < ti.block_bytes; ++i) { blk[i] = std::uint8_t(lcg() >> 24); }
            if (ti.half_scale) {
                blk[0] = 0x1F; // small finite half (2^-8 * 1.9375)
                blk[1] = 0x21;
            } else {
                blk[0] = std::uint8_t(1 + (blk[0] % 24)); // small UE4M3 scale
            }
        }
    }
    return w;
}

std::vector<std::uint8_t> make_activation(int columns) {
    const std::size_t qs_bytes = std::size_t(columns) * kK;
    const std::size_t ds_off   = ninfer::ops::gguf::vector_activation_scales_offset(kK, columns);
    std::vector<std::uint8_t> a(ds_off + qs_bytes / 32 * 4, 0);
    for (std::size_t i = 0; i < qs_bytes; ++i) { a[i] = std::uint8_t(lcg() >> 24); }
    __half2* ds          = reinterpret_cast<__half2*>(a.data() + ds_off);
    const std::size_t n  = std::size_t(columns) * (kK / 32);
    for (std::size_t i = 0; i < n; ++i) {
        const float d = 0.004f + 0.001f * float(i % 5);
        ds[i]         = __floats2half2_rn(d, 0.0f);
    }
    return a;
}

struct Buffers {
    void* weights      = nullptr;
    void* expert_table = nullptr;
    void* activation   = nullptr;   // 8 columns
    void* act1         = nullptr;   // 1 column, for the per-token leg
    void* ids          = nullptr;
    void* routing_ws   = nullptr;
    void* weights_p    = nullptr;
    void* out_f32      = nullptr;
    void* out_fixed    = nullptr;
    std::size_t row_bytes = 0;
};

Buffers allocate(const TypeInfo& ti) {
    Buffers b;
    const int blocks = kK / ti.block_elems;
    b.row_bytes      = std::size_t(blocks) * ti.block_bytes;
    const auto w     = make_weights(ti);
    CK(cudaMalloc(&b.weights, w.size()));
    CK(cudaMemcpy(b.weights, w.data(), w.size(), cudaMemcpyHostToDevice));

    std::vector<const void*> table(kExperts);
    for (int e = 0; e < kExperts; ++e) {
        table[e] = static_cast<const std::uint8_t*>(b.weights) + std::size_t(e) * kRows * b.row_bytes;
    }
    CK(cudaMalloc(&b.expert_table, sizeof(void*) * kExperts));
    CK(cudaMemcpy(b.expert_table, table.data(), sizeof(void*) * kExperts, cudaMemcpyHostToDevice));

    const auto act = make_activation(kTokens);
    CK(cudaMalloc(&b.activation, act.size()));
    CK(cudaMemcpy(b.activation, act.data(), act.size(), cudaMemcpyHostToDevice));
    const auto act1 = make_activation(1);
    CK(cudaMalloc(&b.act1, act1.size()));
    CK(cudaMemcpy(b.act1, act1.data(), act1.size(), cudaMemcpyHostToDevice));

    std::vector<std::int32_t> ids(kPairs);
    for (int p = 0; p < kPairs; ++p) { ids[p] = (p < 40) ? (p % 3) : (3 + p % 5); }
    CK(cudaMalloc(&b.ids, sizeof(std::int32_t) * kPairs));
    CK(cudaMemcpy(b.ids, ids.data(), sizeof(std::int32_t) * kPairs, cudaMemcpyHostToDevice));

    const std::size_t ws = ninfer::ops::gguf::moe_routing_bytes(kExperts, kPairs);
    CK(cudaMalloc(&b.routing_ws, ws));

    std::vector<float> wgt(kPairs);
    for (int p = 0; p < kPairs; ++p) { wgt[p] = 0.05f * float(1 + p % 17) / 17.0f; }
    CK(cudaMalloc(&b.weights_p, sizeof(float) * kPairs));
    CK(cudaMemcpy(b.weights_p, wgt.data(), sizeof(float) * kPairs, cudaMemcpyHostToDevice));

    CK(cudaMalloc(&b.out_f32, sizeof(float) * kPairs * kRows));
    CK(cudaMalloc(&b.out_fixed, sizeof(unsigned long long) * kTokens * kRows));
    return b;
}

struct Result {
    std::vector<std::uint32_t> bits; // f32 bits, or for weighted: u64 pairs as 2x u32
    int unwritten = 0;               // positions still holding the 0xFF poison
    int nan_count = 0;
    std::uint64_t routing_sig = 0;   // FNV-1a over sorted[64], bounds[9], active[8], count
};

std::uint64_t routing_signature(const ninfer::ops::gguf::MoeRouting& r, int pairs, int experts) {
    std::vector<std::int32_t> h(std::size_t(pairs) + experts + 1 + experts + 1);
    CK(cudaMemcpy(h.data(), r.sorted, sizeof(std::int32_t) * pairs, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h.data() + pairs, r.bounds, sizeof(std::int32_t) * (experts + 1),
                  cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h.data() + pairs + experts + 1, r.active, sizeof(std::int32_t) * experts,
                  cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h.data() + pairs + experts + 1 + experts, r.active_count, sizeof(std::int32_t),
                  cudaMemcpyDeviceToHost));
    std::uint64_t sig = 1469598103934665603ull;
    for (std::int32_t v : h) { sig = (sig ^ std::uint32_t(v)) * 1099511628211ull; }
    return sig;
}

// Poison the output with 0xFF, then run one moe_vector_product over the 8 tokens x top_k pairs.
Result run_product(const TypeInfo& ti, Buffers& b, bool weighted, int columns, int chunk) {
    using namespace ninfer::ops::gguf;
    MoeRouting routing = moe_sort_routes(static_cast<const std::int32_t*>(b.ids), kPairs, kExperts,
                                         b.routing_ws, nullptr);
    MoeTable table{};
    table.experts   = static_cast<const void* const*>(b.expert_table);
    table.row_bytes = std::int64_t(b.row_bytes);
    table.rows      = kRows;
    table.k         = kK;
    table.aligned16 = true;

    MoeOutput out{};
    if (weighted) {
        // atomicAdd needs a zeroed target (production contract); poison cannot be used.
        CK(cudaMemset(b.out_fixed, 0, sizeof(unsigned long long) * kTokens * kRows));
        out.weighted = static_cast<unsigned long long*>(b.out_fixed);
        out.weights  = static_cast<const float*>(b.weights_p);
    } else {
        CK(cudaMemset(b.out_f32, 0xFF, sizeof(float) * kPairs * kRows));
        out.f32 = static_cast<float*>(b.out_f32);
    }
    moe_vector_product(ti.type, table, routing, kExperts, kTopK, kTopK, b.activation, columns, out,
                       chunk, nullptr);

    Result r;
    r.routing_sig = routing_signature(routing, kPairs, kExperts);
    if (weighted) {
        std::vector<unsigned long long> v(std::size_t(kTokens) * kRows);
        CK(cudaMemcpy(v.data(), b.out_fixed, v.size() * 8, cudaMemcpyDeviceToHost));
        r.bits.resize(v.size() * 2);
        std::memcpy(r.bits.data(), v.data(), v.size() * 8);
        return r;
    }
    std::vector<float> f(std::size_t(kPairs) * kRows);
    CK(cudaMemcpy(f.data(), b.out_f32, f.size() * 4, cudaMemcpyDeviceToHost));
    r.bits.resize(f.size());
    std::memcpy(r.bits.data(), f.data(), f.size() * 4);
    for (float x : f) {
        const std::uint32_t u = [&] {
            std::uint32_t t;
            std::memcpy(&t, &x, 4);
            return t;
        }();
        if (u == 0xFFFFFFFFu) { ++r.unwritten; }
        else if ((u & 0x7F800000u) == 0x7F800000u) { ++r.nan_count; }
    }
    return r;
}

// T=16 (and the unused rows-kernel T=1) launched directly: moe_vector_product's switch stops at 8.
Result run_direct(const TypeInfo& ti, Buffers& b, int T) {
    using namespace ninfer::ops::gguf;
    using detail::MoeVecArgs;
    MoeRouting routing = moe_sort_routes(static_cast<const std::int32_t*>(b.ids), kPairs, kExperts,
                                         b.routing_ws, nullptr);
    MoeVecArgs a{};
    a.first        = static_cast<const std::uint8_t* const*>(b.expert_table);
    a.row_bytes    = std::int64_t(b.row_bytes);
    a.rows         = kRows;
    a.k            = kK;
    a.bounds       = routing.bounds;
    a.sorted       = routing.sorted;
    a.active       = routing.active;
    a.active_count = routing.active_count;
    a.column_group = kTopK;
    a.per_token    = kTopK;
    a.qs           = static_cast<const std::int8_t*>(b.activation);
    a.ds = reinterpret_cast<const half2*>(static_cast<const std::uint8_t*>(b.activation) +
                                          vector_activation_scales_offset(kK, kTokens));
    CK(cudaMemset(b.out_f32, 0xFF, sizeof(float) * kPairs * kRows));
    a.out_f32 = static_cast<float*>(b.out_f32);

    const int per_block = detail::kVecWarps * detail::vec::kMoeRows;
    const int groups    = (kRows + per_block - 1) / per_block;
    const dim3 grid(groups, kExperts, 1);
    const dim3 block(detail::kVecWarps * 32, 1, 1);
    switch (ti.type) {
    case GgmlType::NVFP4:
        if (T == 16) {
            detail::vec::moe_rows_kernel<GGML_TYPE_NVFP4, 16, false, false><<<grid, block>>>(a);
        } else {
            detail::vec::moe_rows_kernel<GGML_TYPE_NVFP4, 1, false, false><<<grid, block>>>(a);
        }
        break;
    case GgmlType::Q8_0:
        if (T == 16) {
            detail::vec::moe_rows_kernel<GGML_TYPE_Q8_0, 16, false, false><<<grid, block>>>(a);
        } else {
            detail::vec::moe_rows_kernel<GGML_TYPE_Q8_0, 1, false, false><<<grid, block>>>(a);
        }
        break;
    default: std::fprintf(stderr, "direct leg: unsupported type\n"); std::exit(2);
    }
    CK(cudaGetLastError());

    Result r;
    r.routing_sig = routing_signature(routing, kPairs, kExperts);
    std::vector<float> f(std::size_t(kPairs) * kRows);
    CK(cudaMemcpy(f.data(), b.out_f32, f.size() * 4, cudaMemcpyDeviceToHost));
    r.bits.resize(f.size());
    std::memcpy(r.bits.data(), f.data(), f.size() * 4);
    for (float x : f) {
        std::uint32_t u;
        std::memcpy(&u, &x, 4);
        if (u == 0xFFFFFFFFu) { ++r.unwritten; }
        else if ((u & 0x7F800000u) == 0x7F800000u) { ++r.nan_count; }
    }
    return r;
}

// A token's own pairs through one column: column_group = per_token = top_k, columns = 1.
Result run_token_column(const TypeInfo& ti, Buffers& b, int token) {
    using namespace ninfer::ops::gguf;
    std::vector<std::int32_t> ids(kTopK);
    CK(cudaMemcpy(ids.data(), static_cast<const std::int32_t*>(b.ids) + token * kTopK,
                  sizeof(std::int32_t) * kTopK, cudaMemcpyDeviceToHost));
    void* ids1 = nullptr;
    CK(cudaMalloc(&ids1, sizeof(std::int32_t) * kTopK));
    CK(cudaMemcpy(ids1, ids.data(), sizeof(std::int32_t) * kTopK, cudaMemcpyHostToDevice));
    MoeRouting routing = moe_sort_routes(static_cast<const std::int32_t*>(ids1), kTopK, kExperts,
                                         b.routing_ws, nullptr);
    MoeTable table{};
    table.experts   = static_cast<const void* const*>(b.expert_table);
    table.row_bytes = std::int64_t(b.row_bytes);
    table.rows      = kRows;
    table.k         = kK;
    table.aligned16 = true;

    CK(cudaMemset(b.out_f32, 0xFF, sizeof(float) * kPairs * kRows));
    MoeOutput out{};
    out.f32 = static_cast<float*>(b.out_f32);
    // All top_k pairs of this token read the one column: column_group = per_token = top_k,
    // and the activation must be a ONE-column plane (a different ds offset than the 8-column one).
    // Copy THIS token's column out of the 8-column plane so both legs multiply the same numbers.
    {
        const std::size_t ds8  = ninfer::ops::gguf::vector_activation_scales_offset(kK, kTokens);
        const std::size_t ds1  = ninfer::ops::gguf::vector_activation_scales_offset(kK, 1);
        const std::size_t dsc  = std::size_t(kK / 32) * sizeof(half2);
        CK(cudaMemcpy(b.act1, static_cast<const std::uint8_t*>(b.activation) + std::size_t(token) * kK,
                      kK, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(static_cast<std::uint8_t*>(b.act1) + ds1,
                      static_cast<const std::uint8_t*>(b.activation) + ds8 + std::size_t(token) * dsc,
                      dsc, cudaMemcpyDeviceToDevice));
    }
    moe_vector_product(ti.type, table, routing, kExperts, kTopK, kTopK, b.act1, 1, out, 1, nullptr);

    Result r;
    r.routing_sig = routing_signature(routing, kTopK, kExperts);
    std::vector<float> f(std::size_t(kTopK) * kRows);
    CK(cudaMemcpy(f.data(), b.out_f32, f.size() * 4, cudaMemcpyDeviceToHost));
    r.bits.resize(f.size());
    std::memcpy(r.bits.data(), f.data(), f.size() * 4);
    for (float x : f) {
        std::uint32_t u;
        std::memcpy(&u, &x, 4);
        if (u == 0xFFFFFFFFu) { ++r.unwritten; }
        else if ((u & 0x7F800000u) == 0x7F800000u) { ++r.nan_count; }
    }
    CK(cudaFree(ids1));
    return r;
}

void dump_bits(const Result& r, const char* name) {
    char file[256];
    std::snprintf(file, sizeof(file),
                  "E:/infer-build/run/inkling-w3/logs/parity-%s.bin", name);
    FILE* f = std::fopen(file, "wb");
    if (f != nullptr) {
        std::fwrite(r.bits.data(), 4, r.bits.size(), f);
        std::fclose(f);
    }
}

int compare(const Result& ref, const Result& got, const char* type_name, const char* path,
            const char* a_tag, const char* b_tag, bool f32_words) {
    if (ref.bits.size() != got.bits.size()) {
        std::printf("SIZE MISMATCH %s/%s %s vs %s\n", type_name, path, a_tag, b_tag);
        return 1;
    }
    std::size_t first = ref.bits.size(), ndiff = 0;
    for (std::size_t i = 0; i < ref.bits.size(); ++i) {
        if (ref.bits[i] != got.bits[i]) {
            if (first == ref.bits.size()) { first = i; }
            ++ndiff;
        }
    }
    if (ndiff == 0 && ref.unwritten == 0 && got.unwritten == 0 && ref.nan_count == 0 &&
        got.nan_count == 0) {
        std::printf("BIT-IDENTICAL  %-5s %-9s %-8s vs %-8s (%zu words, routing %s)\n", type_name,
                    path, a_tag, b_tag, ref.bits.size(),
                    ref.routing_sig == got.routing_sig ? "same" : "DIFFERENT");
        return 0;
    }
    if (ndiff == 0) {
        std::printf("IDENTICAL-BUT-DIRTY %-5s %-9s %-8s vs %-8s unwritten %d/%d nan %d/%d\n",
                    type_name, path, a_tag, b_tag, ref.unwritten, got.unwritten, ref.nan_count,
                    got.nan_count);
        return 1;
    }
    char extra[160] = {0};
    if (f32_words && first < ref.bits.size()) {
        float fa = 0.0f, fb = 0.0f;
        std::memcpy(&fa, &ref.bits[first], 4);
        std::memcpy(&fb, &got.bits[first], 4);
        const std::size_t word = first;
        std::snprintf(extra, sizeof(extra),
                      " word %zu (pair %zu row %zu): %.9g [%08x] vs %.9g [%08x]", word, word / kRows,
                      word % kRows, fa, ref.bits[first], fb, got.bits[first]);
    }
    std::printf("DIFFERENT      %-5s %-9s %-8s vs %-8s %zu/%zu words;%s (unwritten %d/%d, nan %d/%d, "
                "routing %s)\n",
                type_name, path, a_tag, b_tag, ndiff, ref.bits.size(), extra, ref.unwritten,
                got.unwritten, ref.nan_count, got.nan_count,
                ref.routing_sig == got.routing_sig ? "same" : "DIFFERENT");
    return 1;
}

int run_type(const TypeInfo& ti) {
    int failures = 0;
    Buffers b = allocate(ti);

    for (const bool weighted : {false, true}) {
        const char* path = weighted ? "weighted" : "store";
        std::printf("-- %s / %s --\n", ti.name, path);
        const Result ref1 = run_product(ti, b, weighted, kTokens, 1);
        const Result ref1b = run_product(ti, b, weighted, kTokens, 1);
        {
            char n[128];
            std::snprintf(n, sizeof(n), "%s-%s-c1a", ti.name, path); dump_bits(ref1, n);
            std::snprintf(n, sizeof(n), "%s-%s-c1b", ti.name, path); dump_bits(ref1b, n);
        }
        failures += compare(ref1, ref1b, ti.name, path, "chunk1", "chunk1'", !weighted);

        for (const int chunk : {2, 4, 8}) {
            const Result got  = run_product(ti, b, weighted, kTokens, chunk);
            {
                char n[128];
                std::snprintf(n, sizeof(n), "%s-%s-c%d", ti.name, path, chunk); dump_bits(got, n);
            }
            const Result got2 = run_product(ti, b, weighted, kTokens, chunk);
            failures += compare(got, got2, ti.name, path, "det", "det'", !weighted);
            char tag[16];
            std::snprintf(tag, sizeof(tag), "chunk%d", chunk);
            failures += compare(ref1, got, ti.name, path, "chunk1", tag, !weighted);
        }
        if (!weighted) {
            const Result r1 = run_direct(ti, b, 1);
            {
                char n[128];
                std::snprintf(n, sizeof(n), "%s-%s-rowsT1", ti.name, path); dump_bits(r1, n);
            }
            failures += compare(r1, ref1, ti.name, path, "rowsT1", "chunk1", true);
            const Result r16  = run_direct(ti, b, 16);
            {
                char n[128];
                std::snprintf(n, sizeof(n), "%s-%s-T16", ti.name, path); dump_bits(r16, n);
            }
            const Result r16b = run_direct(ti, b, 16);
            failures += compare(r16, r16b, ti.name, path, "T16", "T16'", true);
            failures += compare(ref1, r16, ti.name, path, "chunk1", "T16", true);
        }

        if (!weighted) {
            const Result eight = run_product(ti, b, weighted, kTokens, 8);
            bool ok = true;
            for (int t = 0; t < kTokens; ++t) {
                const Result one = run_token_column(ti, b, t);
                Result slice;
                slice.bits.assign(eight.bits.begin() + std::ptrdiff_t(t) * kTopK * kRows,
                                  eight.bits.begin() + std::ptrdiff_t(t + 1) * kTopK * kRows);
                if (slice.bits != one.bits || one.unwritten || one.nan_count) { ok = false; }
                char tag[16];
                std::snprintf(tag, sizeof(tag), "tok%d", t);
                failures += compare(one, slice, ti.name, "per-token", tag, tag, true);
            }
            if (ok) {
                std::printf("BIT-IDENTICAL  %-5s per-token 8x(columns=1) vs 1x(columns=8)\n",
                            ti.name);
            }
        }
    }
    for (void** p : {&b.weights, &b.expert_table, &b.activation, &b.act1, &b.ids, &b.routing_ws,
                     &b.weights_p, &b.out_f32, &b.out_fixed}) {
        if (*p != nullptr) { CK(cudaFree(*p)); }
    }
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    int dev = 0;
    CK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("device: %s | sm %d.%d | %d SMs\n", prop.name, prop.major, prop.minor,
                prop.multiProcessorCount);

    const bool only_nvfp4 = argc > 1 && std::string(argv[1]) == "nvfp4";
    const bool only_q8    = argc > 1 && std::string(argv[1]) == "q8_0";
    int failures          = 0;
    if (!only_q8) {
        failures += run_type({"NVFP4", GgmlType::NVFP4, 64, 36, false});
    }
    if (!only_nvfp4) {
        failures += run_type({"Q8_0", GgmlType::Q8_0, 32, 34, true});
    }
    std::printf(failures == 0 ? "RESULT: all comparisons bit-identical\n"
                              : "RESULT: %d comparison(s) differ\n",
                failures);
    return failures == 0 ? 0 : 1;
}