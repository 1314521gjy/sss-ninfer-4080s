# K12・单卡 prefill/decode 干扰治理

> 证据等级：R4 外部调研（官方文档/论文，2026-11-24）+ R3 本机源码；**论文倍数带硬件落差，未在本机复现**。
> 来源：`reports/R4-frontier.md` §T2、结论。

## 1) 与 K9 的关系（必须先读）

- **K9（本机源码）**：今天的慢是 **单 stream 串行 + SJF + 32:1 decode 配额 + 计时口径**；prefill/decode 从未在同一 launch 并发。
- **K12（外部）**：如果真让两阶段并发，**DRAM 带宽是天花板**（4080S 256-bit GDDR6X，约 736 GB/s 量级，改装卡以实测为准）；两个阶段都在读权重，带宽共享。
- **两者不矛盾：今天根本没并发。** 排序纪律：**先改调度（迭代级交错/小 chunk/发射顺序），不要先上 SM 分区**；分区不切 DRAM 带宽，收益上限未知。

## 2) 迭代级交错（生产级，机制可抄）

- **Sarathi-Serve / vLLM V1**：
  - 把长 prefill 切 chunk；每个 iteration **先排满所有 decode**（每请求 1 token），剩余 token 预算用 prefill chunk 填满（piggyback）；预算直接决定 TBT 上界。
  - vLLM V1 文档（2026-11-22）：chunked prefill 默认开；预算小（2048）→ ITL 好；预算大→ TTFT 好；吞吐建议 >8192。
  - **kernel 级混批不可抄**：vLLM 把 decode 行混进 prefill GEMM，会改变 decode 数值路径，直接撞逐位门。**可抄的是迭代级交错**：decode/verify/draft 图（已有）→ 一个 prefill chunk（eager，integer matrix 核）→ 下一步 decode。
  - chunk 尺寸 = decode 最大停顿；过小会重读已缓存前缀 KV（attention 开销升）；GEMM tile 量子化（chunk token 尽量贴 tile 倍数，社区经验 256）。
- **落地**：本机扫 `chunk ∈ {128,256,512,1024,2048}` 的 (decode 步时延, prefill tok/s) 曲线，选满足 decode TBT 目标的最大 chunk。零 kernel 改动。

## 3) DuetServe（2025-11，单卡配方最完整）

- **机制**：
  1. 默认聚合模式（chunked prefill，decode 优先）；**attention-aware roofline** 预测混批步时延（token 级 + 序列级 + 通信项），预测 TBT 将超 SLO 才触发分区。
  2. **分区优化器**：按 SM 分区实测 Π_SM(S) 与 B_HBM(S)，枚举 decode SM 数（步长 2），约束 t_d≤TBT，目标 max(k·T_decode+T_prefill)/max(k·t_d,t_p)（一个 prefill 批并行跑 k 个 decode 步）。
  3. **执行引擎**：libsmctrl 把 SM 掩码绑到每条 stream；decode 用 CUDA Graph、prefill eager；**先发射 decode 图再发射 prefill**（图发射 <0.5ms vs prefill 逐 launch 几十 ms）；**look-ahead decode**：预分配 k 步 KV slot/元数据，连发 k 个 decode 图，中间无 CPU-GPU 同步。
  4. H100 实测：**20% SM ≈ 60% 峰值带宽**（带宽随 SM 超线性饱和）；2×H100 Qwen3-8B/14B，对 vLLM/SGLang 最高 1.3×。
- **对本机**：libsmctrl 是 Linux 导向 → **用 green contexts 替代**；其余可移植。
- **最小机制（按性价比）**：① **look-ahead k 步 decode 图连发**（消每步 host 同步）；② **decode 图先发射、prefill chunk 后发射**；③ roofline 触发器（只在 TBT 将超标时分区）；④ 本机重测"带宽-SM 曲线"。
- **落差**：H100 稠密 bf16 + FA3；我们 Ada MoE 4bit，带宽-SM 曲线与 attention 占比不同，**倍数不可外推**。

## 4) 平台机制：Windows 上什么能用

- **MPS：官方明确 Linux only**（man page/文档 "available on 64-bit Linux only"）；Windows/WDDM GeForce 无法 TCC → **MPS 路线封死**；MIG 同理（数据中心卡）。
- **Green contexts**：
  - 官方支持 **Compute Architecture 7.X、8.X**（smCount 必须偶数、alignment=2）；sm89 在列表。
  - 流程：`cuDeviceGetDevResource(SM)` → `cuDevSmResourceSplitByCount`/`cuDevSmResourceSplit` → `cuDevResourceGenerateDesc` → `cuGreenCtxCreate` → `cuGreenCtxStreamCreate`；CUDA 12.4 起 Driver API（13.1 起 Runtime API）。
  - **两条官方警告**：a) SM 分区不相交也**不保证 kernel 并发执行或前向进度**（workqueue 等共享资源；可配 `CU_WORKQUEUE_SCOPE_GREEN_CTX_BALANCED`）；b) 重配置要重建 ctx → **预创建几组分区、运行时换 stream 绑定**。
  - **Windows 支持无明文**（不像 MPS 明说 Linux only）→ **需本机 5 分钟 API 探测**（调用返回成功即可用）。
  - **分区不切 DRAM 带宽**：只隔离 SM/L2 的一部分干扰。
- **stream priority**：Windows 可用，但只影响待调度 block，不能抢占已驻留 block；与小 chunk 联用才有效。
- **本机建议**：双 stream（decode 图高优先级 / prefill 低）+ 可选 green ctx 16/64 分区；分区比例按本机带宽-SM 曲线 + roofline 触发器。

## 5) POD-Attention 与多卡 PD 家族

- **POD-Attention**（ASPLOS'25）：prefill CTA（tensor core）与 decode CTA（CUDA core）同 SM 共驻，attn 最高 +59%（均值 28%，A100/H100 稠密 bf16）。
  - **有反例**：flashinfer#1022 报在 SGLang chunked-prefill 负载下比独立 BatchPrefill 慢 ~3×。
  - 对我们：attention 是 MXFP8 块缩放自研核 + 逐位门；换 POD = 重写 attention 并重证逐位，**短期不现实**；只借"计算密集与访存密集 CTA 共驻"思想，退化为 stream/SM 分区 + 小 chunk。
- **多卡 PD 家族**（DistServe/Splitwise/Mooncake/Llumnix/Semi-PD）：单卡不可用；只借 **TTFT/TBT 双 SLO + goodput 建模**。Semi-PD 的"MPS 分进程 + IPC 共享权重"在 Windows 不可用；单进程里用 green ctx 替代。

## 6) 陷阱

- 不要先上 SM 分区：分区不切带宽，且今天根本没并发；先做迭代调度/小 chunk/发射顺序。
- 不要抄 vLLM 的 kernel 级混批：decode 行必须留在 vector 路径。
- chunk 过小不是免费：重读前缀 KV、GEMM tile 效率下降。
- green contexts 不保证并发/前向进度；Windows 支持需实测，不能假定。
- 所有 H100/A100 数字不是 4080S 的预期；带宽-SM 曲线必须本机测。