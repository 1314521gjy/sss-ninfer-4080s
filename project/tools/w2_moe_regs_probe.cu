// W2 register probe (compile-only; the binary is never executed and needs no GPU).
//
// Explicitly instantiates the MoE vector kernels that inkling2 actually launches, so that
// `ptxas -v` / `cuobjdump -res-usage` report registers, spills and shared memory per
// (kernel, quant type, T). Build with -arch=sm_89, matching the production build.
//
// inkling2 routes every expert product through gguf::moe_vector_product with fused=false
// (src/models/inkling2/executor.cpp:1685, :1691, :2617, :2620) and k = 2304 (gate_up) or
// 1152 (down). Both leave (k/32) % 32 != 0, so moe_launch_chunk picks moe_rows_kernel
// (src/ops/linear/gguf/ggml_bridge_vec.cuh:1596-1597). Cooperative stays false for every
// expert type the artifact uses (only Q4_K/Q6_K can opt in, ggml_bridge_vec.cuh:2391-2410).
//
// T = 1, 2, 4, 8 are the production chunks (ggml_bridge_vec.cuh:1618-1633). T = 16 is not
// instantiated in production; it is added here to measure what a 16-column widening costs.

#include "ggml_bridge_vec.cuh"

#define W2_ROWS(TYPE, T)                                                                           \
    template __global__ void ninfer::ops::gguf::detail::vec::moe_rows_kernel<TYPE, T, false, false>( \
        ninfer::ops::gguf::detail::MoeVecArgs)

#define W2_KERNEL(TYPE, T)                                                                         \
    template __global__ void ninfer::ops::gguf::detail::vec::moe_kernel<TYPE, T, false, false>(    \
        ninfer::ops::gguf::detail::MoeVecArgs)

#define W2_ROWS1(TYPE, COOP)                                                                       \
    template __global__ void ninfer::ops::gguf::detail::vec::moe_rows1_kernel<TYPE, COOP>(         \
        ninfer::ops::gguf::detail::MoeVecArgs)

// --- Primary: the types the task names (NVFP4 = 20/24 layers, Q8_0 = the vector-path control).
W2_ROWS(GGML_TYPE_NVFP4, 1);
W2_ROWS(GGML_TYPE_NVFP4, 2);
W2_ROWS(GGML_TYPE_NVFP4, 4);
W2_ROWS(GGML_TYPE_NVFP4, 8);
W2_ROWS(GGML_TYPE_NVFP4, 16);

W2_ROWS(GGML_TYPE_Q8_0, 1);
W2_ROWS(GGML_TYPE_Q8_0, 2);
W2_ROWS(GGML_TYPE_Q8_0, 4);
W2_ROWS(GGML_TYPE_Q8_0, 8);
W2_ROWS(GGML_TYPE_Q8_0, 16);

// --- The other expert types this artifact actually holds (see reports/W2 §2).
W2_ROWS(GGML_TYPE_Q4_K, 8);
W2_ROWS(GGML_TYPE_Q4_K, 16);
W2_ROWS(GGML_TYPE_Q5_K, 8);
W2_ROWS(GGML_TYPE_Q5_K, 16);
W2_ROWS(GGML_TYPE_Q5_0, 8);
W2_ROWS(GGML_TYPE_Q5_0, 16);
W2_ROWS(GGML_TYPE_IQ4_XS, 8);
W2_ROWS(GGML_TYPE_IQ4_XS, 16);
W2_ROWS(GGML_TYPE_IQ4_NL, 8);
W2_ROWS(GGML_TYPE_IQ4_NL, 16);

// --- Boundary: T = 32 is out of reach for both the ABI (kDecodeTokens / launch switch) and,
// as the numbers show, the register file. Measured to locate the wall, not proposed.
W2_ROWS(GGML_TYPE_NVFP4, 32);
W2_ROWS(GGML_TYPE_Q8_0, 32);

// --- t == 1 uses its own kernel (ggml_bridge_vec.cuh:1600-1603), not moe_rows_kernel<1>.
// Q4_K is the only expert type whose RTX 4080 SUPER profile routes moe width 1 to cooperative
// (device_profiles.json: gguf_moe_vector/q4_k = [[1,"cooperative"],[8,""]]), so both variants
// of that type are measured.
W2_ROWS1(GGML_TYPE_NVFP4, false);
W2_ROWS1(GGML_TYPE_Q8_0, false);
W2_ROWS1(GGML_TYPE_Q4_K, false);
W2_ROWS1(GGML_TYPE_Q4_K, true);
W2_ROWS1(GGML_TYPE_Q5_K, false);
W2_ROWS1(GGML_TYPE_Q5_0, false);
W2_ROWS1(GGML_TYPE_IQ4_XS, false);
W2_ROWS1(GGML_TYPE_IQ4_NL, false);

// --- Control: the row-major moe_kernel inkling2 does NOT hit, same type/T.
W2_KERNEL(GGML_TYPE_NVFP4, 8);
W2_KERNEL(GGML_TYPE_NVFP4, 16);
W2_KERNEL(GGML_TYPE_Q8_0, 8);
W2_KERNEL(GGML_TYPE_Q8_0, 16);