# K4・Inkling-2-Mini 逐层量化地图与 Maya 算子可移植边界

> 证据等级：`.ninfer` 头 JSON 只读解析 + 双侧源码/文档（R1）；**未做 kernel 级数值对照**。
> 来源：R1-recon.md §D；`sources/ninfer-all-603a99ca/`、`sources/project-maya-v1.1.77/`。

## 逐层量化（本机 artifact：`Inkling-2-Mini-UD-IQ4_XS-ninfer-v3.ninfer`）

- 汇总计数：`gguf_nvfp4` 40 张量（20 层 × gate_up+down）、`gguf_q8_0` 255、`gguf_q6_k` 17、`gguf_q5_k` 3、`gguf_q5_0` 3、`gguf_q4_k` 1、`gguf_iq4_xs` 1、`gguf_iq4_nl` 1、`fp32` 856、`bf16` 3。
- **20/24 层 MoE 是 NVFP4**（gate_up 与 down 均 NVFP4，另有 fp32 的每专家 scale）。
- 尾部 4 层（与 NInfer 文档 `docs/inkling2.md:33-35` 一致）：

| 层 | MoE gate_up | MoE down | 备注 |
|---|---|---|---|
| 20 | q5_k | q5_0 | attention q/k/gate=q6_k，rel/o=q8_0 |
| 21 | q5_k | q5_0 | attention q/k=q6_k，gate/rel/o=q8_0 |
| 22 | q4_k | q5_0 | attention q=q5_k，k/gate=q6_k，rel/o=q8_0 |
| 23 | iq4_xs | iq4_nl | attention q/k/gate/rel=q6_k，o=q8_0 |

- 层 0–19：MoE 全 NVFP4；attention 以 q8_0 为主，q6_k 例外出现在层 1/18/19/20/21/22/23 的 query、层 2/5/7/13/23 的 relative。
- 形状：gate_up 是单个 `[E*2304, 2304]` 张量（每专家 2×1152 行），down 是 `[E*2304, 1152]`；`moe/gate_up_scale`、`down_scale` 为 `fp32[128]`。
- DSpark：3 层，attention/MLP 全 q8_0，`markov_embed/out` 为 bf16，`block_size=8`。
- 权重"保持 GGUF 块、逐行导入、不重量化"（`docs/inkling2.md:32-35`），布局 `gguf_blocks_v1`。

## Maya v1.1.77 三个 kernel 的实际边界

- Maya **直接读 unsloth GGUF**（`docs/INKLING2.md:124`），块编码与 ggml 同源；专家表布局是 `blob[]` 每专家指针 + `eb0/off_down` 偏移，`w13` 行 **gate 偶、up 奇**（`tools/inkling2_gguf.py:22-23`）。
- 专家 kernel 激活是 **FP16**（`x16`，`src/ik2/ik2_kernels.cu:7652-7665`）；NVFP4 在寄存器按 UE4M3 子块 scale 解成 FP16 进 mma（`:2907-2964`、`:3022-3035`）。
- **类型覆盖盲区**：`decode_value` 仅支持 NVFP4/Q8_0/Q6_K/IQ3_XXS/IQ4_XS/Q5_K，其它返回 `0.0f`（`:2833-2890`）⇒ **Q5_0、Q4_K、IQ4_NL 不受支持**。
- attention：`attn_decode_mma_kernel` 模板 `KVT` 实例化 F16 与 FP8；FP8 是**单一标量缩放**（`v_inv_scale` + `qk_scale`，`:7817-7862`）。

## NInfer 侧已有能力（决定 Phase 2 是微架构优化，不是补能力）

- NVFP4 专家 **matrix kernel** 已存在，含 `cp.async` 分段（`docs/inkling2.md:44-48`）；decode（≤8 行）走 vector 核 + q8_1 激活；SiTU 直接写 down 的 q8_1 输入（`:59-60`）。
- decode/verify attention **已在 tensor core**（F16 高位 + 2^12 余量拆分，FP32 scores/softmax；`:89-99`）。
- KV 默认 **MXFP8**：E4M3 + 每 32 值一个 2 的幂 scale（`:270-278`）；`fp8`/`nvfp4` KV 未构建（`:157-160`）。

## 三分类结论

| Maya kernel | 分类 | 理由 |
|---|---|---|
| `attn_decode_mma`（F16 KV） | **必须按 NInfer layout 改写**（算法可参考） | NInfer 已有 tensor-core attention，但 KV 是 MXFP8 平面/环/checkpoint，query 融合 gate/relative、sink、短卷积在同一 epilogue；布局不同 |
| `attn_decode_mma`（FP8 KV） | **不可直接移植**（对默认 MXFP8） | Maya FP8 = 标量缩放；NInfer MXFP8 = 每 32 值块缩放，解码公式不同，二进制替换必然错数 |
| `experts_gate_up_swiglu_mma` | **必须按 NInfer layout 改写**；尾部 4 层**不可移植** | A16 vs NInfer A8/q8_1；行布局（gate/up 奇偶 vs 单张量）；scale/SiTU 接线不同；`decode_value` 不支持 Q4_K/Q5_0/IQ4_NL |
| `experts_down_mma` | 同上 | down 输入在 NInfer 是 SiTU 直接产出的 q8_1，Maya 是 FP16 `h`；换核即改数值路线 |

## 硬门与陷阱

- **exactness 硬门**：NInfer 要求 verify 行与 decode 行逐位一致（`docs/inkling2.md:97-99` 明确）；Maya 的求和顺序不同。任何换核必须过 greedy sha / 双精度对照，否则不可发货。
- 本机 artifact 的 4 个尾部层没有 Maya 路径，**必须保留 NInfer 现有路径作为 fallback**，或先补 Q5_0/Q4_K/IQ4_NL 解码。
- 不要假设 Maya kernel 能二进制替换：它的文件格式/行打包/激活类型与 `.ninfer` 均不同。