# K11・多路投机：成熟方案与前沿

> 证据等级：R4 外部调研（二手/官方文档，抓取 2026-11-24）+ R3 本机源码；**论文倍数一律带硬件/模型落差，不可当本机预期**。
> 来源：`reports/R4-frontier.md` §T1、结论；本卡只提炼机制与边界。

## 1) 上游两个核必须分开讲（**上游事实；本机不同构——R7 裁决：本机 MoE 核不是 per-token-warp，扩行贵**）

- **dense `mul_mat_vec_q`（llama.cpp `ggml/src/ggml-cuda/mmvq.cu`，master 2026-11）**：
  - 行数 `ncols_dst` 是编译期模板参数，`MMVQ_MAX_BATCH_SIZE=8`，host 断言 + switch 实例化 1..8；Ada（cc==ADA_LOVELACE）dispatch 阈值按 RTX 4090 实测调过（Q2_K≤4、Q3_K≤6、其余≤8），超过走 MMQ。
  - **逐位风险**：`calc_nwarps()` 随行数变化（generic 表 1–4 行 4 warps、5–8 行 2 warps）→ K 维切分与部分和顺序变 → **不同行数实例化之间不保证逐位一致**。
  - **fusion 只支持 `ncols_dst=1`**（`GGML_ASSERT(!has_fusion)`）；多行会退化为非融合路径 → bias/scale/GLU 位置变化也会破坏逐位。
  - ⇒ 本机已由 R7 裁决：GGUF dense 钉死 4 warp、K 切分与 T 无关（NVFP4 路径亦钉死 4 warp）；扩行的成本在 MoE 寄存器列维（见 K15）。
- **MoE `mul_mat_vec_q_moe`（MUL_MAT_ID 专用）**：
  - grid=(rows/2, experts)，block=(warp_size, ncols_dst)；**每 token 独占一个 warp、只做 warp 内归约、无跨 warp/跨行共享归约** → 每行结果与 batch 行数无关，**天然逐位一致**；上限 8 只是 `launch_bounds(8×32=256)`，sm89 每 block 上限 1024 → **扩到 16/32 只是 block y 与 launch_bounds 的改动**，寄存器压力小（每线程 tmp[2]）。
  - 多 token + fusion 支持，是 T1 最便宜的 kernel 侧机制；**但 R7 裁决本机 MoE 不是该结构**（block.y=专家/warp=权重行/T=token 列，扩行贵，见 K15）。

## 2) 生产级方案（可借机制）

- **vLLM V1**（docs.vllm.ai spec-decode，2026-11）：
  - **batch expansion**：verify 批 = BS×(K+1) 行一次进 target；CUDA Graph 按 n×(K+1) 形状族捕获。
  - **Dynamic SD**：`num_speculative_tokens_per_batch_size` 查表按并发降 K（官方例 1–64→3、65–128→1、129–512→0）。
  - **Adaptive Verification（默认关，2026-11）**：每 (request,position) 槽位算 **survival probability = 逐位置接受率累乘**；**全局 token 预算**来自启动 cost profile；槽位**跨请求竞争**（高置信请求的第 5 位可挤掉低置信请求的第 1 位）。接受率来源：**DSpark confidence head 可直接用**；否则 draft logits 小 logistic 或 suffix 历史。
  - 口径：有 greedy 等价 e2e 测试，但官方明说 batch 变化可能改 logprobs/输出 → **"无损"是分布级，不是逐位级**。
- **SGLang**（docs.sglang.io adaptive spec decoding）：
  - **(lane,draft) 档位预捕获图 + 按 BS 槽 EMA 接受长度选档**；运行时切换 = 引用交换（不重捕获）；warmup/update_interval/滞回/ceiling 防抖；默认 BS≥32 锁 step=1；**仅 topk=1（正是我们形态）**。
  - DFLASH/DSPARK 路径是线性 block verify（非树），与 DSpark 链式草稿同构。
- **llama.cpp server**（上游 README）：
  - `--spec-draft-n-max`（默认 3）/`n-min`/`p-min`：**逐 lane 草稿早停**（置信度低于阈值就少猜/不猜），最简动态 draft 长度。
  - **社区警告**：开 drafter 后 greedy 不保证与不开时逐位一致——CUDA 批量校验会翻转近似平票。这正是我们硬门要防的，**抄调度可以，抄数值路径不行**。

## 3) 科研前沿（方向参考，非近期项）

| 方向 | 机制 | 对本机 | 落差 |
|---|---|---|---|
| SpecInfer / Sequoia | token tree + 树并行 verify；Sequoia 离线 DP 算行预算→最优树形 | 算法纯 host 侧可用；行预算 8/16/32 几档表极小 | 论文数字 A100/L40 稠密，非 sm89 MoE 4bit |
| MagicDec | 大 batch 长上下文时瓶颈转 KV 读，verify 多行仍赚 | 仅 **KV-bound** 才成立；我们 MoE 专家权重流量随 batch 增长 + MXFP8 减半 KV → **进入该 regime 的上下文阈值高得多** | Llama3.1-8B，BS32–256，8×A100/H100/L40 |
| TurboSpec / D-cut | goodput 闭环控制 draft 长度（成功 token/step_cost）；D-cut 跨请求 verify 深度剪枝（MoE 测过） | 纯 host 算法；cost profile 必须本机实测，不抄论文曲线 | D-cut 稠密 1.26–1.65×、MoE 最高 3.0×，未注明 4bit/Ada |
| ASPIRE | per-lane 异步 draft/verify 相位；draft 期间刷新稀疏上下文 | 思想可用；"draft 行与 verify 行同批"工程量大，先做 per-lane 相位 | 自投机+稀疏 attention，与本机外部 DSpark 不同构；代码未核实 |
| EAGLE-3 | 去特征预测损失、多层融合、training-time test | **需重训**，中期项；不影响 verify 数值 | SGLang 实测吞吐峰值 BS≈56（转述） |

## 4) 主脑定量账（**未实测估算**）

- 固定 8 行预算下多路投机**数学上必亏**：2 lane×4 行 ≈4.2 tok/步 < 8 lane×1 行=8 tok/步（接受率 57.8% 链式）。
- **破局充要条件 = 行预算与 lane 数解耦 + 按置信度动态压缩每 lane draft 数**。
- 例（未实测）：行预算 32 → 8 lane×4 行 ≈16.8 tok/步；8 lane×2 行（1 draft）≈12.6 tok/步。

## 5) 陷阱

- 不要把上游 dense MMVQ 的归约/融合行为当成"本机就是这样"；**R7 已证伪同构：本机 MoE 不是 per-token-warp（见 K15）**。
- 不要把 vLLM/SGLang 的"无损"理解成逐位一致；我们的门是 greedy sha。
- 不要在固定 8 行预算下期待多路投机正收益；先解耦行预算。
- 论文/上游倍数一律不是本机预期：硬件（sm89 vs H100/B200）、模型（MoE 4bit vs 稠密 bf16）、KV（MXFP8 块缩放）全不同。

graph reuse 与 expert-major 在本机**已实现**（见 K15），不再是待做项；剩下的宿主开销是 O(b²)校验/堆分配/map 查找/stage 同步。