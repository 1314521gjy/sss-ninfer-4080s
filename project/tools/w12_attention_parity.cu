// W12 phase 2: is one attention row's output the same bytes whatever the batch it is called in?
//
// The same K/V and the same query row (same logical position, same sequence) are run alone (T=1)
// and inside a call of T rows, T in 1/2/4/8/16, one sequence or several. Every row of the T-row
// call is compared against its own singleton run.
//
// Two observables, because the BF16 output alone is too coarse: BF16 has an 8-bit mantissa, so a
// 1-ulp FP32 reduction-order difference usually rounds to the same BF16 word (measured: splits 19
// vs 10 gives 0 BF16 diffs). The FP32 partials (per row/head/split O, m, l) are compared as raw
// bits, which sees every reduction-order change.
//
// Guards as W6: 0xFF poison + unwritten/nan counts, a same-call repeat determinism gate, and a
// non-vacuity check on both observables. Sensitivity controls:
//   H: the same row at splits 19 vs 20, merged on the host in FP64 -- different split boundaries
//      must show a nonzero difference (proves the FP32 observable sees reduction order);
//   F: uniform=true, the drafter's block attention, whose key_range takes the call's last row.
//
// Build: build/w12/build-probe.bat (nvcc -c) + build/w12/link-probe.bat (cl, links the engine libs).

#include "models/inkling2/kernels.h"
#include "models/inkling2/kv_planes.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace ninfer::models::inkling2;

namespace {

constexpr int kD       = 128;
constexpr int kKVHeads = 8;
constexpr int kQHeads  = 24; // group 3, the release's geometry
constexpr int kRel     = 16;
constexpr int kExtent  = 128;
constexpr int kWindow  = 512;
constexpr int kRing    = 576; // round_up(window + 16, 16)
constexpr int kSeqs    = 8;  // sequences the KV storage holds
constexpr int kCap     = 16; // rows a call may hold
constexpr int kSplitsCap = 32; // partial buffer capacity, above any engine's split count
int g_splits             = 19; // set from the device: clamp(2 * SMs / kv_heads, 1, 512)

#define CU(x)                                                                                      \
    do {                                                                                           \
        const cudaError_t e = (x);                                                                 \
        if (e != cudaSuccess) {                                                                    \
            std::printf("CUDA ERROR %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__);    \
            std::exit(2);                                                                          \
        }                                                                                          \
    } while (0)

// A value keyed by (kind, position, head, dim): the same bytes in every call that holds them.
float keyed(unsigned kind, int p, int h, int d) {
    unsigned x = unsigned(p) * 2654435761u + unsigned(h) * 40503u + unsigned(d) * 2246822519u +
                 kind * 3266489917u;
    x ^= x >> 15;
    x *= 668265263u;
    x ^= x >> 13;
    return (float(x & 0xFFFFFF) / float(0xFFFFFF)) * 2.0f - 1.0f;
}

struct Cfg {
    const char* name = "";
    bool full        = true;
    bool mxfp8       = false;
    int splits       = 19;
    bool uniform     = false;
    int row_group    = 1;
    bool sink        = true;
    bool q8_out      = false;
    int ctx          = 4000; // sequence 0's first position
    int seqs         = 1;   // sequences the call's rows spread over
};

struct Kv {
    int slots = 0;
    __half* k = nullptr;
    __half* v = nullptr;
    std::uint8_t* kc = nullptr;
    std::uint8_t* ks = nullptr;
    std::uint8_t* vc = nullptr;
    std::uint8_t* vs = nullptr;
    KvPlaneView kp{}, vp{};
    std::int64_t seq_stride = 0, head_stride = 0;
};

Kv make_kv(bool full, bool mxfp8, int slots) {
    Kv kv;
    kv.slots       = slots;
    kv.head_stride = std::int64_t(slots) * kD;
    kv.seq_stride  = std::int64_t(kKVHeads) * kv.head_stride;
    const unsigned kind0 = full ? 1u : 2u;
    if (!mxfp8) {
        const std::size_t n = std::size_t(kSeqs) * kKVHeads * slots * kD;
        std::vector<__half> host(n);
        for (int s = 0; s < kSeqs; ++s) {
            for (int h = 0; h < kKVHeads; ++h) {
                for (int p = 0; p < slots; ++p) {
                    for (int d = 0; d < kD; ++d) {
                        const std::size_t at =
                            ((std::size_t(s) * kKVHeads + h) * slots + p) * kD + d;
                        const float x = keyed(kind0 + unsigned(s) * 10u, p, h, d) * 0.5f;
                        host[at] = __float2half(x);
                    }
                }
            }
        }
        CU(cudaMalloc(&kv.k, n * 2));
        CU(cudaMalloc(&kv.v, n * 2));
        CU(cudaMemcpy(kv.k, host.data(), n * 2, cudaMemcpyHostToDevice));
        // V differs from K so a K/V mix-up cannot pass unnoticed.
        for (auto& x : host) { x = __float2half(__half2float(x) * -0.75f + 0.125f); }
        CU(cudaMemcpy(kv.v, host.data(), n * 2, cudaMemcpyHostToDevice));
        return kv;
    }
    const int code_row = kv_code_bytes(KvCoding::Mxfp8), scale_row = kv_scale_bytes(KvCoding::Mxfp8);
    kv.kp.coding = kv.vp.coding = KvCoding::Mxfp8;
    kv.kp.code_row = kv.vp.code_row = code_row;
    kv.kp.scale_row = kv.vp.scale_row = scale_row;
    kv.kp.code_head = kv.vp.code_head = std::int64_t(slots) * code_row;
    kv.kp.scale_head = kv.vp.scale_head = std::int64_t(slots) * scale_row;
    kv.kp.code_seq = kv.vp.code_seq = std::int64_t(kKVHeads) * kv.kp.code_head;
    kv.kp.scale_seq = kv.vp.scale_seq = std::int64_t(kKVHeads) * kv.kp.scale_head;
    CU(cudaMalloc(&kv.kc, std::size_t(kSeqs) * kKVHeads * slots * code_row));
    CU(cudaMalloc(&kv.ks, std::size_t(kSeqs) * kKVHeads * slots * scale_row));
    CU(cudaMalloc(&kv.vc, std::size_t(kSeqs) * kKVHeads * slots * code_row));
    CU(cudaMalloc(&kv.vs, std::size_t(kSeqs) * kKVHeads * slots * scale_row));
    kv.kp.codes = kv.kc;
    kv.kp.scales = kv.ks;
    kv.vp.codes = kv.vc;
    kv.vp.scales = kv.vs;
    // kv_store's src is [head][unit row][128], the unit row spanning every sequence.
    const int rows_count = kSeqs * slots;
    std::vector<__half> host(std::size_t(kKVHeads) * rows_count * kD);
    for (int h = 0; h < kKVHeads; ++h) {
        for (int s = 0; s < kSeqs; ++s) {
            for (int p = 0; p < slots; ++p) {
                for (int d = 0; d < kD; ++d) {
                    const std::size_t at =
                        (std::size_t(h) * rows_count + s * slots + p) * kD + d;
                    host[at] = __float2half(keyed(kind0 + unsigned(s) * 10u, p, h, d) * 0.5f);
                }
            }
        }
    }
    std::vector<std::int32_t> pos(rows_count), seq(rows_count);
    for (int s = 0; s < kSeqs; ++s) {
        for (int p = 0; p < slots; ++p) {
            pos[s * slots + p] = p;
            seq[s * slots + p] = s;
        }
    }
    __half* src = nullptr;
    std::int32_t *dpos = nullptr, *dseq = nullptr;
    CU(cudaMalloc(&src, host.size() * 2));
    CU(cudaMalloc(&dpos, rows_count * 4));
    CU(cudaMalloc(&dseq, rows_count * 4));
    CU(cudaMemcpy(src, host.data(), host.size() * 2, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(dpos, pos.data(), rows_count * 4, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(dseq, seq.data(), rows_count * 4, cudaMemcpyHostToDevice));
    kernels::KvStoreArgs sa;
    sa.rows.positions  = dpos;
    sa.rows.sequences  = dseq;
    sa.rows.tokens     = rows_count;
    sa.src             = src;
    sa.src_head_stride = std::int64_t(rows_count) * kD;
    sa.rows_count      = rows_count;
    sa.heads           = kKVHeads;
    sa.dst             = kv.kp;
    kernels::kv_store(sa, 0);
    for (auto& x : host) { x = __float2half(__half2float(x) * -0.75f + 0.125f); }
    CU(cudaMemcpy(src, host.data(), host.size() * 2, cudaMemcpyHostToDevice));
    sa.dst = kv.vp;
    kernels::kv_store(sa, 0);
    CU(cudaDeviceSynchronize());
    CU(cudaFree(src));
    CU(cudaFree(dpos));
    CU(cudaFree(dseq));
    return kv;
}

struct Buffers {
    float* q = nullptr;
    float* r = nullptr;
    float* sinks = nullptr;
    float* gate = nullptr;
    float* table = nullptr;
    float* partial = nullptr;
    __nv_bfloat16* out = nullptr;
    std::int8_t* qs = nullptr;
    half2* ds = nullptr;
    std::int32_t* positions = nullptr;
    std::int32_t* sequences = nullptr;
    std::size_t partial_bytes = 0;
};

Buffers make_buffers() {
    Buffers b;
    CU(cudaMalloc(&b.q, std::size_t(kCap) * kQHeads * kD * 4));
    CU(cudaMalloc(&b.r, std::size_t(kCap) * kQHeads * kRel * 4));
    CU(cudaMalloc(&b.sinks, std::size_t(kCap) * kQHeads * 4));
    CU(cudaMalloc(&b.gate, std::size_t(kCap) * kQHeads * kD * 4));
    CU(cudaMalloc(&b.table, std::size_t(kExtent) * kRel * 4));
    b.partial_bytes = kernels::attention_workspace_floats(kCap, kQHeads, kSplitsCap) * 4;
    CU(cudaMalloc(&b.partial, b.partial_bytes));
    CU(cudaMalloc(&b.out, std::size_t(kCap) * kQHeads * kD * 2));
    CU(cudaMalloc(&b.qs, std::size_t(kCap) * kQHeads * kD));
    CU(cudaMalloc(&b.ds, std::size_t(kCap) * kQHeads * (kD / 32) * 4));
    CU(cudaMalloc(&b.positions, std::size_t(kCap) * 4));
    CU(cudaMalloc(&b.sequences, std::size_t(kCap) * 4));
    std::vector<float> tab(std::size_t(kExtent) * kRel);
    for (int e = 0; e < kExtent; ++e) {
        for (int c = 0; c < kRel; ++c) { tab[std::size_t(e) * kRel + c] = keyed(7u, e, c, 0) * 0.05f; }
    }
    CU(cudaMemcpy(b.table, tab.data(), tab.size() * 4, cudaMemcpyHostToDevice));
    return b;
}

std::size_t row_words(const Cfg& c) {
    return std::size_t(kQHeads) * kD + (c.q8_out ? std::size_t(kQHeads) * (kD / 32) * 2 : 0);
}
std::size_t row_partial(const Cfg& c) {
    return c.splits > 1 ? std::size_t(kQHeads) * c.splits * (kD + 2) : 0;
}

struct Result {
    std::vector<unsigned short> out; // per row: row_words(c)
    std::vector<unsigned> part;      // per row: row_partial(c), raw FP32 bits
    int unwritten = 0, nans = 0, poison = 0;
    float amax = 0.0f;
};

// One call of T rows: sequence seq0+u's rows at positions base + 7u .. +per-1.
Result run(const Cfg& c, const Kv& kv, Buffers& b, int T, int base, int seq0) {
    const int per = T / c.seqs;
    std::vector<float> q(std::size_t(T) * kQHeads * kD), r(std::size_t(T) * kQHeads * kRel);
    std::vector<float> sk(std::size_t(T) * kQHeads), gt(std::size_t(T) * kQHeads * kD);
    std::vector<std::int32_t> pos(T), seq(T);
    for (int t = 0; t < T; ++t) {
        const int u = t / per, j = t % per;
        const int p = base + 7 * u + j;
        pos[t]      = p;
        seq[t]      = seq0 + u;
        for (int h = 0; h < kQHeads; ++h) {
            for (int d = 0; d < kD; ++d) {
                q[(std::size_t(t) * kQHeads + h) * kD + d]  = keyed(3u, p, h, d);
                gt[(std::size_t(t) * kQHeads + h) * kD + d] = keyed(4u, p, h, d) * 2.0f;
            }
            for (int e = 0; e < kRel; ++e) {
                r[(std::size_t(t) * kQHeads + h) * kRel + e] = keyed(5u, p, h, e) * 0.1f;
            }
            sk[std::size_t(t) * kQHeads + h] = keyed(6u, p, h, 0) * 3.0f;
        }
    }
    CU(cudaMemcpy(b.q, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(b.r, r.data(), r.size() * 4, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(b.sinks, sk.data(), sk.size() * 4, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(b.gate, gt.data(), gt.size() * 4, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(b.positions, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(b.sequences, seq.data(), seq.size() * 4, cudaMemcpyHostToDevice));
    CU(cudaMemset(b.out, 0xFF, std::size_t(kCap) * kQHeads * kD * 2));
    CU(cudaMemset(b.qs, 0xFF, std::size_t(kCap) * kQHeads * kD));
    CU(cudaMemset(b.ds, 0xFF, std::size_t(kCap) * kQHeads * (kD / 32) * 4));
    // The whole allocation, so an inactive split reads the same poison in every call.
    CU(cudaMemset(b.partial, 0xFF, b.partial_bytes));

    kernels::AttentionArgs a;
    a.rows.positions = b.positions;
    a.rows.sequences = b.sequences;
    a.rows.tokens    = T;
    a.q              = b.q;
    a.r              = b.r;
    a.sinks          = c.sink ? b.sinks : nullptr;
    a.sink_stride    = kQHeads;
    a.table          = b.table;
    a.extent         = kExtent;
    a.k_cache        = kv.k;
    a.v_cache        = kv.v;
    a.k_plane        = kv.kp;
    a.v_plane        = kv.vp;
    a.seq_stride     = kv.seq_stride;
    a.head_stride    = kv.head_stride;
    a.ring           = c.full ? 0 : kRing;
    a.window         = c.full ? 0 : kWindow;
    a.query_heads    = kQHeads;
    a.kv_heads       = kKVHeads;
    a.scale          = 1.0f / std::sqrt(float(kD));
    a.splits         = c.splits;
    a.uniform        = c.uniform;
    a.partial        = c.splits > 1 ? b.partial : nullptr;
    a.row_group      = c.row_group;
    a.row_groups     = c.row_group > 1 ? (T + c.row_group - 1) / c.row_group + c.seqs - 1 : 0;
    a.gate           = b.gate;
    a.gate_stride    = kQHeads * kD;
    if (c.q8_out) {
        a.out_q.qs = b.qs;
        a.out_q.ds = b.ds;
    } else {
        a.out = b.out;
    }
    kernels::attention(a, 0);
    CU(cudaDeviceSynchronize());

    Result res;
    const std::size_t cw = std::size_t(kQHeads) * kD;
    const std::size_t sw = std::size_t(kQHeads) * (kD / 32) * 2;
    const std::size_t rw = row_words(c);
    res.out.resize(std::size_t(T) * rw);
    if (c.q8_out) {
        std::vector<std::int8_t> qc(std::size_t(T) * cw);
        std::vector<unsigned short> ds(std::size_t(T) * sw);
        CU(cudaMemcpy(qc.data(), b.qs, qc.size(), cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(ds.data(), b.ds, ds.size() * 2, cudaMemcpyDeviceToHost));
        for (int t = 0; t < T; ++t) {
            for (std::size_t i = 0; i < cw; ++i) {
                res.out[t * rw + i] = unsigned short(unsigned char(qc[t * cw + i]));
            }
            for (std::size_t i = 0; i < sw; ++i) { res.out[t * rw + cw + i] = ds[t * sw + i]; }
        }
    } else {
        CU(cudaMemcpy(res.out.data(), b.out, res.out.size() * 2, cudaMemcpyDeviceToHost));
    }
    for (std::size_t i = 0; i < res.out.size(); ++i) {
        const unsigned short w = res.out[i];
        if (c.q8_out) {
            if (w == 0xFF) { ++res.unwritten; }
            continue;
        }
        if (w == 0xFFFFu) { ++res.unwritten; }
        if ((w & 0x7F80u) == 0x7F80u) { ++res.nans; }
        const float f = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&w));
        if (std::isfinite(f)) { res.amax = std::fmax(res.amax, std::fabs(f)); }
    }
    if (c.splits > 1) {
        // Partials: [T][Hq][splits] rows of D, then [T][Hq][splits] (m, l) pairs.
        const std::size_t rows = std::size_t(T) * kQHeads * c.splits;
        std::vector<float> all(rows * kD + 2 * rows);
        CU(cudaMemcpy(all.data(), b.partial, all.size() * 4, cudaMemcpyDeviceToHost));
        const std::size_t rp = row_partial(c);
        res.part.resize(std::size_t(T) * rp);
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < kQHeads; ++h) {
                for (int s = 0; s < c.splits; ++s) {
                    const std::size_t row = (std::size_t(t) * kQHeads + h) * c.splits + s;
                    float* dst = reinterpret_cast<float*>(
                        &res.part[t * rp + (std::size_t(h) * c.splits + s) * (kD + 2)]);
                    std::memcpy(dst, &all[row * kD], kD * 4);
                    dst[kD]     = all[rows * kD + 2 * row];
                    dst[kD + 1] = all[rows * kD + 2 * row + 1];
                }
            }
        }
        for (unsigned w : res.part) {
            if (w == 0xFFFFFFFFu) { ++res.poison; }
        }
    }
    return res;
}

struct Verdict {
    int rows = 0, out_differ = 0, part_differ = 0, worst_out = 0, worst_part = 0;
    int unwritten = 0, nans = 0, nondet = 0;
    float amax = 0.0f;
    std::size_t live_part = 0;
};

Verdict sweep(const Cfg& c, const Kv& kv, Buffers& b, const std::vector<int>& widths) {
    Verdict v;
    const std::size_t rw = row_words(c), rp = row_partial(c);
    for (int T : widths) {
        if (T % c.seqs != 0) { continue; }
        if (c.uniform && (T > 8 || c.seqs > 1)) { continue; }
        const Result block = run(c, kv, b, T, c.ctx, 0);
        const Result again = run(c, kv, b, T, c.ctx, 0);
        v.unwritten += block.unwritten + again.unwritten;
        v.nans += block.nans + again.nans;
        v.amax = std::fmax(v.amax, block.amax);
        v.live_part += block.part.size() - block.poison;
        if (block.out != again.out || block.part != again.part) { ++v.nondet; }
        for (int i = 0; i < T; ++i) {
            const int per = T / c.seqs;
            const int s = i / per, j = i % per;
            Cfg one     = c;
            one.seqs    = 1;
            const Result single = run(one, kv, b, 1, c.ctx + 7 * s + j, s);
            v.unwritten += single.unwritten;
            v.nans += single.nans;
            ++v.rows;
            int d = 0;
            for (std::size_t k = 0; k < rw; ++k) {
                if (block.out[i * rw + k] != single.out[k]) { ++d; }
            }
            if (d) { ++v.out_differ; }
            v.worst_out = std::max(v.worst_out, d);
            int dp = 0;
            for (std::size_t k = 0; k < rp; ++k) {
                if (block.part[i * rp + k] != single.part[k]) { ++dp; }
            }
            if (dp) { ++v.part_differ; }
            v.worst_part = std::max(v.worst_part, dp);
        }
    }
    return v;
}

void report(const char* leg, const Cfg& c, const Verdict& v) {
    const bool ok = v.out_differ == 0 && v.part_differ == 0 && v.unwritten == 0 && v.nans == 0 &&
                    v.nondet == 0;
    std::printf("%-32s %-24s rows %2d  OUT %2d differ (worst %4d/%zu)  FP32 %2d differ (worst %5d/%zu)"
                "  unwr %d nan %d nondet %d amax %.4f live %zu  %s\n",
                leg, c.name, v.rows, v.out_differ, v.worst_out, row_words(c), v.part_differ,
                v.worst_part, row_partial(c), v.unwritten, v.nans, v.nondet, v.amax, v.live_part,
                ok ? "SAME" : "*** DIFFER ***");
}

// Merge one row's partials on the host in FP64, the combine's order (ascending split).
double merge_row(const Result& r, const Cfg& c, int head, int dim) {
    const float* p = reinterpret_cast<const float*>(&r.part[head * c.splits * (kD + 2)]);
    double M = -INFINITY;
    for (int s = 0; s < c.splits; ++s) {
        const float* q = p + std::size_t(s) * (kD + 2);
        if (q[kD] != q[kD]) { continue; } // poison
        M = std::fmax(M, double(q[kD]));
    }
    double num = 0.0, den = 0.0;
    for (int s = 0; s < c.splits; ++s) {
        const float* q = p + std::size_t(s) * (kD + 2);
        if (q[kD] != q[kD]) { continue; }
        const double w = std::exp(double(q[kD]) - M);
        num += w * double(q[dim]);
        den += w * double(q[kD + 1]);
    }
    return den != 0.0 ? num / den : 0.0;
}

} // namespace

int main(int argc, char** argv) {
    const bool quick = argc > 1 && std::string(argv[1]) == "--quick";
    CU(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CU(cudaGetDeviceProperties(&prop, 0));
    g_splits = std::max(1, std::min(512, 2 * prop.multiProcessorCount / kKVHeads));
    std::printf("device %s: %d SMs -> decode_splits_full = %d (sliding 16)\n", prop.name,
                prop.multiProcessorCount, g_splits);
    const std::vector<int> widths = {1, 2, 4, 8, 16};
    const std::vector<int> ctxs   = quick ? std::vector<int>{1215, 4000}
                                        : std::vector<int>{1215, 4000, 32000};
    int failures = 0;
    Buffers b    = make_buffers();

    for (int ctx : ctxs) {
        const int slots = ctx + 64;
        const Kv f16 = make_kv(true, false, slots);
        const Kv mx  = make_kv(true, true, slots);
        const Kv sl  = make_kv(false, false, kRing);
        std::printf("\n=== context %d (full slots %d x %d seqs, sliding ring %d) ===\n", ctx, slots,
                    kSeqs, kRing);
        struct Leg {
            const char* leg;
            Cfg c;
            const Kv* kv;
        };
        std::vector<Leg> legs;
        Cfg base;
        base.ctx  = ctx;
        base.splits = g_splits;
        base.name = "full/f16/rg1/1seq";
        legs.push_back({"A full F16 rg1 1seq", base, &f16});
        Cfg x = base;
        x.name = "full/f16/rg2/1seq";
        x.row_group = 2;
        legs.push_back({"A full F16 rg2 1seq", x, &f16});
        x = base;
        x.name = "full/f16/rg4/1seq";
        x.row_group = 4;
        legs.push_back({"A full F16 rg4 1seq", x, &f16});
        x = base;
        x.name = "full/f16/rg4/4seq";
        x.row_group = 4;
        x.seqs = 4;
        legs.push_back({"A full F16 rg4 4seq", x, &f16});
        x = base;
        x.name = "full/f16/rg4/8seq";
        x.row_group = 4;
        x.seqs = 8;
        legs.push_back({"A full F16 rg4 8seq", x, &f16});
        x = base;
        x.name = "full/f16/rg1/8seq";
        x.seqs = 8;
        legs.push_back({"A full F16 rg1 8seq", x, &f16});
        x = base;
        x.name = "full/mxfp8/rg1";
        x.mxfp8 = true;
        legs.push_back({"B full MXFP8 rg1 1seq", x, &mx});
        x = base;
        x.name = "full/mxfp8/rg4/4seq";
        x.mxfp8 = true;
        x.row_group = 4;
        x.seqs = 4;
        legs.push_back({"B full MXFP8 rg4 4seq", x, &mx});
        x = base;
        x.name = "sliding/f16/1seq";
        x.full = false;
        x.splits = 16;
        legs.push_back({"C sliding F16 1seq", x, &sl});
        x = base;
        x.name = "sliding/f16/8seq";
        x.full = false;
        x.splits = 16;
        x.seqs = 8;
        legs.push_back({"C sliding F16 8seq", x, &sl});
        x = base;
        x.name = "sliding/f16/splits1";
        x.full = false;
        x.splits = 1;
        legs.push_back({"C sliding F16 splits=1", x, &sl});
        x = base;
        x.name = "full/f16/nosink";
        x.sink = false;
        legs.push_back({"D full F16 no sink", x, &f16});
        x = base;
        x.name = "full/f16/splits1";
        x.splits = 1;
        legs.push_back({"D full F16 splits=1", x, &f16});
        x = base;
        x.name = "full/f16/q8out/rg4";
        x.q8_out = true;
        x.row_group = 4;
        legs.push_back({"E full F16 q8 out rg4", x, &f16});
        x = base;
        x.name = "full/f16/splits10";
        x.splits = 10;
        legs.push_back({"G full F16 splits=10", x, &f16});
        x = base;
        x.name = "uniform=true(drafter)";
        x.uniform = true;
        legs.push_back({"F uniform block (control)", x, &f16});

        for (const auto& l : legs) {
            const Verdict v = sweep(l.c, *l.kv, b, widths);
            report(l.leg, l.c, v);
            const bool control = l.c.uniform;
            if (control) {
                if (v.out_differ == 0 && v.part_differ == 0) {
                    std::printf("   !! control did not DIFFER\n");
                    ++failures;
                }
            } else if (v.out_differ != 0 || v.part_differ != 0) {
                ++failures;
            }
            if (v.unwritten != 0 || v.nans != 0 || v.nondet != 0) { ++failures; }
            if (!l.c.q8_out && v.amax < 1e-6f) {
                std::printf("   !! vacuous output (amax %.6g)\n", v.amax);
                ++failures;
            }
            if (row_partial(l.c) > 0 && v.live_part == 0) {
                std::printf("   !! vacuous partials (all poison)\n");
                ++failures;
            }
        }
        // Sensitivity control H: the same row, two split counts, merged in FP64 from the FP32
        // partials. Different boundaries must show a nonzero difference.
        {
            Cfg c19 = base;
            const Result r19 = run(c19, f16, b, 1, ctx, 0);
            Cfg c20 = base;
            c20.splits = g_splits + 1;
            const Result r20 = run(c20, f16, b, 1, ctx, 0);
            double worst = 0.0;
            int nonzero = 0;
            for (int h = 0; h < kQHeads; ++h) {
                for (int d = 0; d < kD; ++d) {
                    const double a = merge_row(r19, c19, h, d);
                    const double z = merge_row(r20, c20, h, d);
                    const double rel = std::fabs(a - z) / std::fmax(1e-30, std::fabs(a));
                    if (rel > 0.0) { ++nonzero; }
                    worst = std::fmax(worst, rel);
                }
            }
            std::printf("%-32s splits %d vs %d, same row, FP64 merge: %d/%d values differ, max rel %.3e  %s\n",
                        "H sensitivity control", g_splits, g_splits + 1, nonzero, kQHeads * kD, worst,
                        nonzero > 0 ? "OK (FP32 sees reduction order)"
                                    : "degenerate: both key-limited to the same active splits");
            const int keys = ctx + 1;
            const int a1 = std::min(g_splits, std::max(1, (keys + 63) / 64));
            const int a2 = std::min(g_splits + 1, std::max(1, (keys + 63) / 64));
            if (nonzero == 0 && a1 != a2) { ++failures; }
        }
        CU(cudaFree(f16.k));
        CU(cudaFree(f16.v));
        CU(cudaFree(mx.kc));
        CU(cudaFree(mx.ks));
        CU(cudaFree(mx.vc));
        CU(cudaFree(mx.vs));
        CU(cudaFree(sl.k));
        CU(cudaFree(sl.v));
    }
    CU(cudaFree(b.q));
    CU(cudaFree(b.r));
    CU(cudaFree(b.sinks));
    CU(cudaFree(b.gate));
    CU(cudaFree(b.table));
    CU(cudaFree(b.partial));
    CU(cudaFree(b.out));
    CU(cudaFree(b.qs));
    CU(cudaFree(b.ds));
    CU(cudaFree(b.positions));
    CU(cudaFree(b.sequences));
    std::printf("\nRESULT: %s (%d unexpected findings)\n",
                failures == 0 ? "all as expected" : "SEE ABOVE", failures);
    return failures == 0 ? 0 : 1;
}