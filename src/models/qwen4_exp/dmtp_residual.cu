#include "models/qwen4_exp/dmtp_residual.h"

#include <cuda_bf16.h>

namespace ninfer::models::qwen4_exp {

namespace {

__global__ void dmtp_anchor_residual_kernel(__nv_bfloat16* residual, const __nv_bfloat16* hidden,
                                            const __nv_bfloat16* down, const __nv_bfloat16* up,
                                            int hidden_size, int width, int rank) {
    extern __shared__ float middle[]; // one float per rank row
    const int sequence = blockIdx.x;
    const __nv_bfloat16* source = hidden + static_cast<long>(sequence) * hidden_size;
    for (int r = threadIdx.x; r < rank; r += blockDim.x) {
        const __nv_bfloat16* row = down + static_cast<long>(r) * hidden_size;
        float sum = 0.0f;
        for (int i = 0; i < hidden_size; ++i) {
            sum += __bfloat162float(row[i]) * __bfloat162float(source[i]);
        }
        middle[r] = sum / (1.0f + __expf(-sum));
    }
    __syncthreads();
    // residual is [hidden_size, width, batch]: the anchor is column 0 of this sequence.
    __nv_bfloat16* target =
        residual + static_cast<long>(sequence) * width * hidden_size;
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        float sum = 0.0f;
        const __nv_bfloat16* row = up + static_cast<long>(i) * rank;
        for (int r = 0; r < rank; ++r) {
            sum += __bfloat162float(row[r]) * middle[r];
        }
        target[i] = __float2bfloat16(__bfloat162float(target[i]) + sum);
    }
}

} // namespace

void dmtp_anchor_residual(const Tensor& residual, const Tensor& hidden, const Tensor& down,
                          const Tensor& up, std::int32_t hidden_size, std::int32_t width,
                          std::int32_t batch, std::int32_t rank, cudaStream_t stream) {
    if (rank <= 0 || batch <= 0) { return; }
    dmtp_anchor_residual_kernel<<<batch, 256, static_cast<std::size_t>(rank) * sizeof(float),
                                  stream>>>(
        static_cast<__nv_bfloat16*>(residual.data), static_cast<const __nv_bfloat16*>(hidden.data),
        static_cast<const __nv_bfloat16*>(down.data), static_cast<const __nv_bfloat16*>(up.data),
        hidden_size, width, rank);
}

} // namespace ninfer::models::qwen4_exp
