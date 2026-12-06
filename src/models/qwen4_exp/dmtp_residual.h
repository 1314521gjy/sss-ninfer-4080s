#pragma once

// The DMTP residual: a rank-256 MLP over the MTP block's final hidden, added to a draft anchor's
// embedding before the DFlash2 block runs (up(silu(down * hidden)) with up initialised to zero, so
// an untrained residual is a no-op). Qwen4-35B-A3B's DMTP paper (arXiv 2611.37561) injects there.

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::models::qwen4_exp {

// residual: BF16 [H, W, B] (the anchor is column 0); hidden: BF16 [H, B]; down: BF16 [rank, H];
// up: BF16 [H, rank]. Accumulates in FP32 and rounds the sum back to BF16.
void dmtp_anchor_residual(const Tensor& residual, const Tensor& hidden, const Tensor& down,
                          const Tensor& up, std::int32_t hidden_size, std::int32_t width,
                          std::int32_t batch, std::int32_t rank, cudaStream_t stream);

} // namespace ninfer::models::qwen4_exp
