# K13・单模型特化：收益分层与工具链

> 证据等级：R4 外部调研（论文/仓库，2026-11-24）+ 本机约束；**论文倍数带硬件/模型落差，未在本机复现**。
> 来源：`reports/R4-frontier.md` §T3、结论。

## 1) 收益分层（重要）

| 层级 | 手段 | 成本 | 备注 |
|---|---|---|---|
| ① 宿主侧（最便宜） | CUDA Graph reuse、overlap scheduler、档位图 pad-to-nearest、build 期常量折叠/去动态分发 | 低 | 不改数值路径，逐位门安全；应最先做 |
| ② 专用核（中成本） | TileLang 固定形状 dequant 融合核、无损 layout 重排、expert-major 分组 | 中 | 每个核需 parity harness（greedy sha） |
| ③ 持久核/megakernel（高成本、研究性） | 单层/整模型 persistent kernel、事件驱动调度 | 高 | 先融合单层 MoE 链，不是整模型 |

- **CUDA Graph 不是终点**：图内每 kernel 发射仍 ~1.3µs（Hazy H100 实测），前序 kernel 扫尾与下一 kernel 加载延迟；**sm89 没有 PDL → 图内相邻 kernel 无法重叠**，persistent kernel 是绕开路线。
- **但气泡占比在"小模型+BS1+每 kernel 几十 µs"最大**；我们 8 路 decode 步 ~28ms、带宽主导，气泡占比小 → **别指望论文 2.5× 落到 8 路吞吐**。
- **NVFP4 在 sm89 只是存储格式**：FP4 block-scaled MMA 仅 SM100/SM120（TileLang 亦如此）；上游 NVFP4 走 `vec_dot_nvfp4_q8_1` CUDA-core 点积。**B200 的"NVFP4 原生加速"数字对我们无效。**

## 2) 可借的宿主侧机制（生产级）

- **TensorRT-LLM**：per-(模型,精度,并行度,GPU) 离线 build engine（运行时零通用分发）；**CUDA Graph padding**（batch 不匹配已捕获尺寸时 pad 到最近更大档，实测某些模型/硬件 +22% e2e）；**Overlap Scheduler 默认开**（第 n 步 GPU 一发射就准备 n+1）。
  - 框架不可搬（GGUF 块不被 TRT 原生支持，重量化违反硬约束）；机制可借：① (lane,draft) 档位图族 + pad-to-nearest；② overlap scheduler；③ build 期常量折叠（24 层/2304 hidden/3072 专家/每层固定 quant 核）。
- **llama.cpp / ik_llama.cpp**：graph reuse（上游 PR #8366、ik PR #94）、无损 layout 重排（R4 行交错，非重量化）、融合 MoE 算子（社区实测 MTP +20%，未本机核）。
- **Maya**：per-model engine + 专家 GPU/RAM/NVMe 分层；对我们权重全驻留 32GB，可降维为 **L2 persisting**（4080S L2 64MB，`cudaStreamSetAttribute accessPolicyWindow` 钉热专家/热 KV），不是换成 Maya 底座。

## 3) 专用核工具链

- **TileLang**（已核实）：**PR #2093 加入完整 Windows 构建/运行时**；**PR #2198 原生 SM75+ MMA（FP16/INT8/INT4）→ sm89 可用**；persistent tile-scheduler（PR #2441）；MXFP8/NVFP4 block-scaled MMA 仅 SM100/SM120（sm89 走 dequant 融合）。
  - 优点：**归约顺序显式可控**（tile/loop 可见），比闭源库更容易证 parity。
  - 我们形状全固定 → **直接 AOT，不需要 FlashInfer 式 JIT**；借 FlashInfer 的"按 (layout,mask,dtype) 组合生成专用核"方法论。
- **Parity 硬门**：新核必须过 greedy sha/双精度对照；sha 对近似平票可能翻转 → 要么逐位复现旧输出，要么显式与用户重定基线。

## 4) expert-major 分组（T1×T2×T3 的公共最小机制）

- **MegaBlocks 思想**：token 按专家 id 排序分组 → 每专家权重只读一次、组内 per-token-warp 各算各的；无 capacity 填充。
- 对我们：8 lane 的激活专家并集**每专家权重读一次**（不是每 token 各读一遍）→ 降带宽 + 支持多行 + 保逐位（前提是组内点积与现 vector 核一致；上游 `mul_mat_vec_q_moe` per-token-warp 天然满足，**本机同构性待 R7**）。
- 这是"多路投机 + prefill/decode 带宽 + 专用核"三个目标的**公共最小机制**。

## 5) megakernel 三家（研究性，不是第一刀）

| 项目 | 机制 | sm89/Windows | 结论 |
|---|---|---|---|
| MPK / mirage | tGraph（SM 粒度 task/event）+ 核内调度 + 混合发射（MoE JIT）+ fused gather-GEMM + smem 分页/跨 task 流水；Qwen-8B 293 launch→1，单卡 1.0–1.7×（A100/H100/B200） | **开源、MoE demo 已核（deepseek/glm/kimi 等）；无 Ada demo/数据；构建链 Linux（MPI/nvshmem）** | 可借 fused gather-GEMM/单层链 persistent；不搬编译器 |
| Hazy Megakernels | on-GPU 指令解释器 + smem 分页（13×16KiB）+ 全局计数器 + chunk 化 MLP；H100 BS1 78% 带宽、~2.5× vLLM | **H100/B200 专属，213KB smem 假设；Ada 每 SM 100KB** | 不可原样；借设计（先单层 MoE） |
| Event Tensor | 多维事件数组 IR + 符号 shape + 动态 push-pop 调度；MoE 路由/变 batch 不需重编译 | 抽象可移植；**仓库未核实** | 恰好解决变 lane/draft 与 MoE 路由动态性；中期跟踪 |

- **落地建议**：先只融合**单层 MoE decode 链**（router→gather→GEMV→scatter→norm）为 persistent kernel，验证带宽利用率与逐位一致，再逐层扩；整模型 megakernel 是季度级项目。

## 6) 明确不推荐

- 换 TRT-LLM / ExLlama / Maya 底座：GGUF 块硬约束 + 尾 4 层量化类型不支持（Maya 的 kernel 类型盲区见 K4）。
- 追 "NVFP4 原生加速"：sm89 无 FP4 MMA。
- 直接抄 POD-Attention 融合核：需重写 attention 并重证逐位，且有 chunked-prefill 反例（见 K12）。

## 7) 陷阱

- 宿主侧收益最便宜，但不要把它当"特化"的全部；专用核/megakernel 的数值自由度会撞 greedy sha。
- CUDA Graph 只消 CPU 发射，不消 GPU 端 kernel 间隔；sm89 无 PDL，不能靠 graph 获得 kernel 重叠。
- 任何论文倍数（2.5×、1.7×、+59%）都是特定硬件/模型/基线；本机必须先测基线气泡占比再定 ROI。