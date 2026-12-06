STATUS: DONE

# R4 ・外部前沿调研：多路投机 / prefill-decode 带宽抢占 / 单模型极致特化

任务 ID：R4（外部研究调查员，只读调研）
硬约束过滤器：单张 RTX 4080 SUPER 32GB（sm89，Ada，无 PDL/TMA）、Windows 11、单卡；
模型 Inkling-2-Mini（24 层 MoE，3072 专家，hidden 2304；20/24 层 NVFP4 + 尾 4 层 GGUF k-quants/IQ 混合；GGUF 块不重量化；KV=MXFP8 块缩放；DSpark 3 层 markov 草稿器，3 drafts，单路接受率 57.8%）；
引擎现状：1–8 路连续批处理，decode/verify 走 vector 核（≤8 行硬上限），prompt 走 integer matrix 核，sm89 CUDA Graph 已用（decode/verify/draft 三图）；
正确性硬门：verify 行与 decode 行逐位一致（greedy sha 对照）。

每条方案按四问作答：机制 / sm89+Windows 可用性 / 与约束冲突 / 可借鉴最小机制。
标注口径：【可用】【需改造】【不可用】；区分"论文声称"与"有可复现实现"。

---

## T1 ・多路投机解码（batch>1 同时投机，突破 2 lane 封顶）

### T1.0 先决判断：8 行上限是"软件 dispatch + 模板实例化"，不是硬件墙

- 上游 llama.cpp `ggml/src/ggml-cuda/mmvq.cu`（master，2026-11 抓取）：
  - `mul_mat_vec_q<type, ncols_dst, ...>` 的行数 `ncols_dst` 是**编译期模板参数**，host 端 `GGML_ASSERT(ncols_dst <= MMVQ_MAX_BATCH_SIZE)`（=8），switch 实例化 1..8。
  - `ggml_cuda_should_use_mmvq()` 在 **Ada（cc==ADA_LOVELACE）上的 dispatch 阈值是 RTX 4090 实测调出来的**：Q2_K≤4 行、Q3_K≤6 行、其余≤8 行；超过就走 MMQ（integer matrix）路径。→ 我们的"8 行硬上限"本质是这条 dispatch 策略 + 模板表，**可以改**。
  - **逐位一致性风险点（关键）**：`calc_nwarps()` 随行数变化——generic 表下 1–4 行用 4 warps、5–8 行用 2 warps。K 维切分给不同 warp 数 → 部分和相加顺序不同 → **不同行数实例化之间不保证逐位一致**。decode（1 行，4 warps）与 8 行 verify（2 warps）在上游就存在归约顺序差。我们引擎已过 greedy sha 门，说明本机核要么钉死了归约配置、要么 verify 走了与 decode 相同的切分——**扩行前必须核对本机核这一点**（本机源码侧由 R3 负责，此处只标记风险）。
  - **结构性逐位一致的多行路径已经存在**：`mul_mat_vec_q_moe`（MUL_MAT_ID 专用 MoE 多 token 核）：grid=(rows/2, experts)，block=(warp_size, ncols_dst)，**每个 token 独占一个 warp、只做 warp 内归约、无跨 warp/跨行共享归约** → 每行结果与 batch 行数无关，天然逐位一致。其上限同样是 8（launch_bounds=8×32=256 线程），但 sm89 每 block 上限 1024 线程 → **扩到 16/32 token 只是 block y 维与 launch_bounds 的改动**，寄存器压力小（每线程 tmp[2]）。这是 T1 最便宜的 kernel 侧最小机制。
  - 另一个坑：上游 dense MMVQ 的 gate/bias/GLU **fusion 只支持 ncols_dst=1**（`GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst=1")`）；MoE 核 `mul_mat_vec_q_moe` 支持多 token + fusion。若本机 decode 用了融合核而多行 verify 退化为非融合路径，bias/scale/GLU 的计算位置变化也会破坏逐位一致。→ 多行 verify 必须走"与 decode 同融合形态"的核。
- 定量账（接受率 57.8%，链式 d drafts，每 lane 占 d+1 行）：
  - 固定 8 行：2 lane×4 行 ≈ 2×(1+0.578+0.334+0.193)=4.2 tok/步 < 8 lane×1 行=8 tok/步。**固定 8 行下多路投机必亏**，这就是引擎现在多路关投机的合理性来源。
  - 出路只有两条（可叠加）：① 扩行预算（上面的 MoE per-token-warp 核扩到 16/32，或把 verify 按 ≤8 行分块多次 launch——行独立所以分块不改数值，CUDA Graph 内多几个节点而已）；② 按负载/置信度动态压缩每 lane 的 draft 数（下面 A/B 类的主菜）。
  - 例：行预算扩到 32 → 8 lane×4 行 ≈ 16.8 tok/步（相对 8 tok/步 +110%）；或 8 lane×2 行（1 draft）≈ 12.6 tok/步。接受率按位置衰减，实际收益要实测，但量级上"多路+投机"成立的前提就是行预算与 lane 数解耦。

### T1-A1 ・vLLM V1：batch expansion + 全局预算自适应 verify（生产级，机制最贴合）

- **机制**：
  1. verify 批 = BS×(K+1) 行一次性进 target（"batch expansion"，官方设计文档链接见 vLLM spec decode docs 页尾 Resources）；CUDA Graph 按 n×(K+1) 形状族捕获（vLLM-Ascend 文档明确给出 `cudagraph_capture_sizes=[5,10,15,20]` 对应 BS1–4、K=4 的例子，同一设计）。
  2. **Dynamic SD**：`num_speculative_tokens_per_batch_size=[[start_bs,end_bs,K],...]` 查表，按并发降 K（官方例：1–64→3，65–128→1，129–512→0）。MoE+DP>1 时自动禁用（我们单卡 DP=1，不受影响）。
  3. **Adaptive Verification**（2026-11 文档，默认关）：每个 (request, position) draft 槽位算 **survival probability = 该请求逐位置接受率估计的累乘**；全局 token 预算来自**启动时 cost profile**（对各形状实测步耗时，选"期望接受 token/秒"最大的 token 数）；槽位**跨请求竞争**预算——高置信请求的第 5 位可以挤掉低置信请求的第 1 位。接受率估计三来源：**DSpark 自带 confidence head 直接用**；其他 drafter 用 draft logits 上的小 logistic 模型在线校准；suffix 用历史统计。要求 full cudagraph、attention backend 容忍 device 侧决定的 query 长度。
  4. `method:"dspark"` 已是一等方法（DeepSeek-V4-Flash-DSpark 官方示例），`draft_sample_method=greedy/probabilistic`、`rejection_sample_method=block`。
  5. 正确性口径：有 greedy 等价 e2e 测试（tests/v1/spec_decode），但官方明说 **batch 变化可能改变 logprobs/输出**（浮点+batched 算子非确定性）——他们的"无损"是分布级，**不是我们的逐位级**。
- **sm89+Windows**：框架本体（Python/Linux 生态）不可整体搬；**机制全部可移植**（查表、EMA、预算排序都是 host 侧调度逻辑，与硬件无关）。【需改造·借机制】
- **与约束冲突**：batched GEMM 数值 ≠ 逐位门（我们坚持 vector 核即可绕开）；CUDA Graph 已有（兼容，且 adaptive verification 恰好要求 full graph）；MXFP8 KV 不受影响（verify 与 decode 共用 KV 路径）；8 行上限需先按 T1.0 扩。
- **最小机制**：**"全局行预算 + survival-probability 跨 lane 排序截断"**。我们 8/16/32 行预算就是它的 global budget；DSpark 若有 confidence head 直接用，没有就用逐位置接受率 EMA（57.8% 是均值，逐位置衰减曲线实测一次即可）。这一步不动 kernel，只动调度，是 T1 性价比最高的第一刀。
- 来源：docs.vllm.ai/en/latest/features/speculative_decoding/（含 dynamic_speculative_decoding/、adaptive_verification/ 子页，2026-11-13/11-07 更新）；vllm-project/vllm tests/v1/spec_decode。

### T1-A2 ・SGLang：batched EAGLE/DFlash worker + 分层预捕获图 + EMA 自适应步数（生产级）

- **机制**：
  1. EAGLEWorker 对**整个 running batch** 同时做 draft（draft 模型 batched extend/decode），verify 用 target 一次 batched forward + **tree mask**；建树 kernel 在 `sgl-kernel/csrc/speculative/eagle_utils.cu::build_tree_efficient`（Triton 版 `python/sglang/srt/speculative/triton_ops/spec_tree.py`）：每个 draft token 看完整 prefix + 只看自己祖先路径。verify 后 `forward_draft_extend_after_decode` 给 draft KV 补 accepted tokens。
  2. **DFLASH/DSPARK 路径 = 线性 block verify（非树）**，与 DSpark 链式草稿同构；block verification（arXiv 2403.10444）保留最长被接受前缀；greedy 请求走确定性 argmax 匹配。
  3. **Adaptive speculative decoding**（--speculative-adaptive）：按 **BS 分槽独立 EMA** 跟踪平均接受长度，`target_steps≈clamp(round(ema_accept_len)+1, candidates)`；每个候选 step 档位是一个 `SpecRuntimeState`，**各自预捕获 CUDA Graph**，运行时切换=引用交换、不重捕获；warmup/update_interval/上下滞回/ceiling_coeff 防抖。默认保守配置 BS≥32 锁 step=1。仅支持 topk=1（链式）——正好是我们的形态。
  4. overlap scheduler V2（draft/verify 与 host 调度重叠）也要求 topk=1。
- **sm89+Windows**：框架不可整体搬（Linux/Python）；机制可移植。其 FA3 backend 是 Hopper 专属，但 triton/flashinfer backend 在 Ada 可用——我们不需要它的 attention，只需要调度结构。【需改造·借机制】
- **与约束冲突**：tree mask attention 与 decode attention 的数值一致性由他们自己的 backend 保证（分布级）；我们要逐位级 → 多 lane verify 的 mask 必须是"每 lane 独立因果链"的块对角扩展，且 attention 核与 decode 同路径。CUDA Graph 已有 → 分档预捕获图的做法直接兼容（我们已有 decode/verify/draft 三图，按 (lane 数, draft 数) 档位扩图即可）。
- **最小机制**：**(lane 数 × draft 数) 档位化预捕获图 + 按 BS 槽的 EMA 接受长度选档**。比 vLLM 的逐槽位排序更粗但实现最简单，适合作为 T1 第一步的调度骨架；第二步再上 A1 的细粒度预算。
- 来源：docs.sglang.io/advanced_features/speculative_decoding.html、docs.sglang.io/docs/advanced_features/adaptive_speculative_decoding.md（2026-11 抓取）；sgl-project/sglang 仓库路径如上。

### T1-A3 ・TensorRT-LLM：IFB 下的 explicit draft tokens / Medusa 树打包（生产级，对照参考）

- **机制**：Medusa/EAGLE/ReDrafter 把 **logits 预测、beam/树展开、draft 接受判定全部放进 engine 内部**（`explicit_draft_tokens`），host 只收最终 token；ReDrafter 明确支持 **Inflight Fused Batching（连续批处理）**；Medusa 树用 `medusa_choices`（路径的 TopK 索引表示，如 [[0,0,0,0],[0,1,0],[1,0],[1,1]]）在运行时打包成稀疏 mask 一次 verify；树结构是运行时参数可换。
- **sm89+Windows**：sm89 官方支持（Ada FP8）；但 **Windows 支持仅限旧 windows 分支，当前主线 Linux** → 框架不可用，机制可参考。【不可用·框架；可借鉴·机制】
- **与约束冲突**：engine 内接受判定意味着 verify/decode 同 engine 同 kernel 族——思路上与我们的逐位门一致；但 TRT 的 batched GEMM 同样不保证跨 batch 逐位一致。GGUF 块量化不被 TRT-LLM 原生支持（需重量化，违反硬约束）。
- **最小机制**：① 树候选的"路径索引"紧凑表示（若将来 DSpark 出 top-k 候选做树 verify）；② 把接受判定/回滚搬进 graph 内减少 host 同步（我们 draft/verify 图已存在，可评估把 greedy 比较+接受长度计算也捕获进图）。
- 来源：nvidia.github.io/TensorRT-LLM/advanced/speculative-decoding.html（commit 0c9430e，2025-09-15）；examples/redrafter、examples/medusa README。

### T1-A4 ・llama.cpp 上游 server：同血缘的多 slot 投机（生产级，最接近的参照系）

- **机制**：master 已把投机做成 `--spec-type none,draft-simple,draft-eagle3,draft-mtp,draft-dflash,draft-dspark,draft-dflash2,draft-lilicorr,ngram-*` 一族；`--spec-draft-n-max`（默认 3）/`--spec-draft-n-min`/`--spec-draft-p-min`（greedy 概率下限，低于即停草稿）/`--spec-draft-p-split`；server 本身是 multi-slot + cont-batching。DSpark 系草稿（3 层 block + Markov 头）在 2026 年进入上游（如 LFM2.5-VL DSpark 需要 PR #29339 构建）。
- **sm89+Windows**：llama.cpp 原生支持 Windows+Ada。【可用·参照系】（我们 fork 自它，但本机已大改，具体差异归 R3。）
- **与约束冲突**：社区 DSpark README 明确警告：**开 drafter 后 greedy 输出不保证与不开时逐位一致——CUDA 上批量校验会翻转近似平票 token**。这正是我们硬门要防的事，也说明上游默认口径低于我们的门；抄它的调度可以，抄它的数值路径不行。
- **最小机制**：`n_min + p_min` 的**逐 lane 草稿早停**（草稿置信度低于阈值就少猜/不猜）——动态 draft 长度的最简实现，不需要 cost model。
- 来源：raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/server/README.md（2026-11-24 抓取）；ggml-org/llama.cpp PR #29339（LFM2.5-VL DSpark，转引自社区实测文，未逐行核 PR）。

### T1-B1 ・SpecInfer（ASPLOS 2024）：token tree + 树并行 verify 的奠基工作

- arXiv 2305.09781（2023-05 提交，v4 2024-04），Miao et al.，CMU。**机制**：多个小模型/多次采样生成候选组织成 token tree；target 一次 forward 用**拓扑感知 causal mask**（每节点只看祖先）并行验证整棵树；KV 按树增量复用。**开源**：论文摘要明确给出 github.com/flexflow/FlexFlow（SpecInfer 在其 inference 分支）。
- **sm89+Windows**：FlexFlow 本体 Linux 为主；机制（mask+KV 布局）与硬件无关。【需改造·借机制】
- **冲突**：树 verify 的 attention 必须与 decode 逐位一致 → 我们的 mask attention 已在单路 verify 用过，扩成"多 lane × 每 lane 一棵树"的块对角 mask 是同构扩展；行数=树节点数，吃行预算。
- **最小机制**：祖先 mask 的紧凑表示 + 树节点→KV slot 映射。若 DSpark 的 Markov 头能廉价给出每位置 top-k，树可以在同样行预算下换更高期望接受长度（Sequoia 的 DP 可离线算最优树形）。
- 落差标注：论文数字（1.5–2.8×/2.6–3.5×）是稠密模型 + 分布式/offloading 场景，非单卡 Ada MoE。

### T1-B2 ・Sequoia（2024）：硬件感知的最优树形 + 稳健采样

- arXiv 2402.12374（2024-02，v3 2025-07），Chen, May, Svirschevski, Huang, Ryabinin, Jia, Chen。**机制**：① 动态规划求给定预算下最优树结构；② sampling without replacement 的验证法（跨温度稳健）；③ **hardware-aware tree optimizer：按硬件实测 verify 成本曲线自动选树的 size/depth**。实验 A100（Llama2-7B/13B、Vicuna-33B 最高 4.04×）与 L40 offloading（70B）。
- **开源**：已核实 github.com/Infini-AI-Lab/Sequoia（官方，tree_search.py 生成 growmap，附 A100/L40 预生成树；README 指向重构版 Infini-AI-Lab/UMbreLLa，支持 Llama3/Qwen/DeepSeek+AWQ）。注意其 TODO 明示：**不支持 INT4/8 量化、不支持多 GPU** → 我们只能借树形搜索算法，不能跑它的引擎。
- **sm89+Windows**：算法层（DP+成本曲线）纯 host 侧，可用。【可用·算法】
- **冲突**：sampling without replacement 面向温度>0；我们 greedy 门之下用不上其采样部分，只用树形优化。
- **最小机制**：离线 DP 算"行预算→最优树形"查找表（我们的行预算只有 8/16/32 几档，表极小），运行时查表。
- 落差标注：A100 稠密模型数字不可外推到 sm89 MoE 4bit。

### T1-B3 ・MagicDec（ICML 2025）：大 batch 长上下文下投机仍然有效的理论+实证

- arXiv 2408.11049（2024-08，v5 2025-04），Sadhukhan, Chen, Chen, Tiwari, Lai, Shi, Yen, May, Chen, Chen。**机制**：指出 batch/序列变长时瓶颈从权重读转向 **KV 读**，此时 verify 多行的边际成本仍低 → 投机在大 batch 仍赚；draft 用**稀疏 KV（StreamingLLM 式窗口）**压 draft 成本；给理论模型选最优 drafting 策略。Llama3.1-8B、BS 32–256 最高 2.51×。
- **开源**：已核实 github.com/Infini-AI-Lab/MagicDec（官方；实验在 8×A100/8×H100/8×L40；支持 StreamingLLM/SnapKV 两种 draft KV 预算、flashinfer/paged attention；仓库标注 ICLR 2025，会议归属以 arXiv 为准）。
- **sm89+Windows**：机制可用。【需改造】
- **冲突/落差**：其前提是 KV 流量主导；我们 MoE decode 的**专家权重流量**随 batch 增长（激活专家并集），MXFP8 KV 又减半了 KV 流量 → 我们进入"KV-bound regime"的上下文长度阈值比论文高得多。短中上下文下别指望论文倍数；长上下文（≥数万 tok）方向性成立。
- **最小机制**：① draft 侧窗口化 KV（DSpark KV 本来就小，确认其不随全长上下文线性读）；② 用"权重流量 vs KV 流量"的实测比值决定何时开多路投机（接 A1 的 cost profile）。

### T1-B4 ・TurboSpec / SmartSpec（2024，vLLM 实现）：goodput 闭环控制 draft 长度

- arXiv 2406.14066（2024-06 提交，v3 2025-07 改名 TurboSpec），Liu, Park, Hu, Kwon, Li, ... Stoica, Zhang。**机制**：在线 profile 执行环境，预测 **goodput=成功产出的 token 速率**，反馈算法动态调 intra-request 并行度（K），避免"投机反而降吞吐"。**实现**：论文称在 vLLM 上实现并跨负载/硬件验证；vLLM 今天的 Dynamic SD 查表可视为其简化落地。
- **sm89+Windows**：控制算法纯 host 侧。【可用·算法】
- **冲突**：无（不改数值路径）。
- **最小机制**：优化目标定为 `E[accepted tokens]/step_cost(BS,K)`，step_cost 启动时实测成表，K 在线查表+EMA 微调——不需要完整控制器。

### T1-B5 ・ASPIRE（COLM 2026）：异步混批——drafting 与 verifying 请求同批共存

- arXiv 2609.17943（2026-09-16），Ziashahabi, Zarch, Gao, Annavaram, Avestimehr（USC）。**机制**：① **unified mixed forward**：同一 batched forward 里有的请求在 draft、有的在 verify，取消全局 draft-verify 相位；② 每请求在线 scheduler（接受率估计 + batch-aware cost model）独立决定何时 verify；③ intra-draft refresh layer（draft 期间在某一层做全 attention 刷新稀疏上下文）。自投机（稀疏 attention 当 draft）路线，1.70–4.58× vs AR，比最强自投机基线平均 +27%。
- **开源**：摘要未附链接，**未核实**。
- **sm89+Windows**：思想可用；其稀疏 attention draft 与我们 DSpark 外部草稿器不同构。【需改造·借思想】
- **冲突**：混批要求每行独立数值路径——我们的 per-token-warp MoE 核恰好满足；但"draft 行与 verify 行同批"意味着 DSpark 前向与 target 前向要能拼批，工程上不如"每 lane 独立相位、全局异步"好落地。
- **最小机制**：**每 lane 独立 draft/verify 相位**（不必全批同步 verify）：某 lane 草稿置信度低就提前 verify，高就多猜一步——把 A2 的 EMA 选档从全局细化到 per-lane。这是"并行+投机"的终极形态，但建议放在 A1/A2 落地之后。

### T1-B6 ・D-cut（2026-07）：跨请求 verify 深度剪枝（MoE 上验证过）

- arXiv 2607.14647（2026-07-16），Liu, Shen, Cen, ... Zhu。**机制**：跨请求联合选 draft token，把 verify 预算集中到最可能被接受的 token；**runtime cost model 按 GPU 架构/并行策略自适应剪枝深度**。稠密+MoE 都测了：高并发下平均加速 1.26×→1.65×，MoE 最高 3.0×。
- **开源**：摘要未附链接，**未核实**。
- **sm89+Windows**：算法可用。【可用·算法】
- **冲突**：无；与 vLLM Adaptive Verification 思想重合（一个学术版一个工业版，互相佐证该路线成熟度）。
- **最小机制**：同 A1——置信度排序 + 全局预算截断；D-cut 的增量是"cost model 显式含硬件架构项"，提醒我们 cost profile 必须在本机 sm89 实测而不是抄论文曲线。
- 落差标注：论文 MoE 数字未注明是否 4bit 块量化/单卡 Ada，倍数不可直接外推。

### T1-B7 ・草稿质量线（EAGLE-2/3 等）：决定多路投机收益上限，但需要重训

- EAGLE-2（arXiv 2406.16858，EMNLP 2024）：上下文感知动态树；EAGLE-3（arXiv 2503.01840，2025-03）：去掉特征预测损失、多层特征融合、training-time test。SGLang/vLLM 均已生产集成（见 A1/A2）。SGLang 社区实测转述：vLLM 上 EAGLE 吞吐增益峰值在 BS≈24，EAGLE-3 推迟到 BS≈56 → **草稿质量直接决定"多路还值不值得投机"的并发上限**。
- 对我们：DSpark 已训好（57.8% 单路接受率），换 EAGLE-3 式草稿要重训+对齐目标模型特征，**不是近期项**；列出作为中期方向。HASS 等训练对齐方法本次未核实细节，不展开。
- 【需改造·重训】；与逐位门无冲突（草稿质量只影响接受率，不影响 verify 数值）。

### T1 小结（推荐顺序）

1. **kernel 侧**：把 MoE per-token-warp 向量核（mul_mat_vec_q_moe 同构）token 上限 8→16/32，或 verify 按 ≤8 行分块多 launch；**钉死归约配置与融合形态**保证逐位门。（T1.0）
2. **调度侧第一刀**：vLLM 式全局行预算 + 逐位置接受率（DSpark confidence head 或 EMA）跨 lane 排序截断；SGLang 式 (lane,draft) 档位预捕获图。（A1+A2）
3. **第二刀**：per-lane 异步相位 + goodput cost profile（B4/B5/B6 思想合并）。
4. 树 verify（B1/B2）与草稿重训（B7）作为后续增益项，不是破 2 lane 封顶的必要条件。

---

## T2 ・prefill 与 decode 抢占带宽（单卡干扰治理）

### T2.0 先决判断：我们的干扰是 DRAM 带宽级，不是 SM 占用级

- 实测：8 路并发时每请求 prefill 4093→619 tok/s（÷6.6），decode 35.7 tok/s。两个阶段**都在读权重**：MoE prefill 一个 chunk 激活的专家并集很大（chunk 越大越接近全量专家），decode 每步读"8 lane 激活专家并集 + KV"。4080 SUPER 是 256-bit GDDR6X（标称带宽约 736 GB/s，改装卡以实测为准），**带宽是共享的，SM 分区不能把 DRAM 带宽切开**。
- 推论：① 任何"空间分区"方案（MPS/green ctx/libsmctrl）只能隔离 SM 与 L2 的一部分干扰，**带宽争抢仍在**，收益上限要用 DuetServe 式"带宽-SM 曲线"实测（见 B2：H100 上 20% SM 就能拿到 ~60% 峰值带宽——decode 不需要全部 SM，这是分区成立的物理基础，但 Ada 曲线必须本机重测）。② 时间维度的 token 预算/小 chunk 仍然是第一优先。③ 我们 decode/verify 走 vector 核、prompt 走 integer matrix 核，**不能照抄 vLLM 的"decode 行混进 prefill GEMM"混批**——那会改变 decode 的数值路径，直接撞逐位门。可抄的是调度结构，不是混批 kernel。

### T2-A1 ・Sarathi-Serve / chunked prefill + decode 优先 token 预算（生产级，vLLM/SGLang/DeepSpeed 均已落地）

- **机制**：
  1. Sarathi-Serve（arXiv 2403.02310，OSDI 2024，Agrawal et al.，微软研究院印度）：把长 prefill 切成 chunk，**stall-free batching**——每个 iteration 先排满所有 decode（每请求 1 token），剩余 token 预算用 prefill chunk 填满（piggyback）；token 预算直接决定 TBT 上界。前身 SARATHI（arXiv 2308.16369）提出 chunked-prefill + piggyback。
  2. vLLM V1 官方文档（docs.vllm.ai/en/latest/configuration/optimization/，2026-11-22）：**chunked prefill 默认开启**；调度先批所有 pending decode，再在 `max_num_batched_tokens` 预算内排 prefill，放不下自动切块。调参：预算小（如 2048）→ITL 好；预算大→TTFT 好；吞吐导向建议 >8192。文档引用 2401.08671 与 2308.16369。
  3. DeepSpeed-FastGen（arXiv 2401.08671，2024-01，Holmes et al.，微软）：**Dynamic SplitFuse**——长 prompt 切块与 decode 组合成固定大小的混合批，短 prompt 直接融合；论文称对 vLLM 最高 2.3× 有效吞吐、3.7× 更低尾延迟（其 baseline 是 2024 初的 vLLM，数字有时代落差）。
  4. SGLang：`--enable-mixed-chunk` + PrefillAdder 同时核算请求槽位/KV token/input-token 预算/chunk 预算（python/sglang/srt/managers/scheduler.py）。
- **sm89+Windows**：调度机制与硬件无关。【可用·借机制】
- **与约束冲突**：**kernel 级混批不可抄**（decode 行必须留在 vector 路径）。可抄的是**迭代级交错**：decode/verify/draft 图（已有）→ 一个 prefill chunk（eager，integer matrix 核）→ 下一步 decode。chunk 大小 = 干扰旋钮：chunk 执行时间就是 decode 的最大停顿。另两个工程注意：chunk 过小会重复读已缓存前缀的 KV（attention 开销上升）；GEMM tile 量子化（chunk token 数尽量贴近 tile 尺寸倍数，社区经验 256）。
- **最小机制**：**"decode 优先 + 固定 prefill chunk 预算"的迭代调度器**。本机实测一条曲线：chunk ∈ {128,256,512,1024,2048} 时的 (decode 步时延, prefill tok/s)，选满足 decode TBT 目标的最大 chunk。这是 T2 的第一刀，零 kernel 改动。
- 来源：arXiv 2403.02310 / 2308.16369 / 2401.08671；docs.vllm.ai optimization 页；SGLang scheduler（转引自社区源码拆解，路径已给出）。

### T2-A2 ・CUDA stream priority + Green Contexts：单进程内的空间分区（平台机制，sm89 可用）

- **机制与可用性核查**（CUDA Driver API 文档 6.23 Green Contexts，v13.5，2026-11 抓取）：
  1. **MPS 不可用**：官方文档/man page 明确 "CUDA MPS is available on 64-bit Linux only"；Windows（WDDM，GeForce 无法 TCC）没有 MPS → `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` 这条路线**对我们封死**。MIG 同理（仅数据中心卡）。
  2. **Green contexts 可用（sm89 在支持列表）**：文档明确 "On Compute Architecture 7.X, **8.X**, and all Tegra SoC: smCount must be a multiple of 2, alignment=2"（9.0+ 才是 alignment 8）。流程：`cuDeviceGetDevResource(SM)` → `cuDevSmResourceSplitByCount`/`cuDevSmResourceSplit` → `cuDevResourceGenerateDesc` → `cuGreenCtxCreate` → `cuGreenCtxStreamCreate`。4080 SUPER 80 SM 可切如 16(decode)+64(prefill)。CUDA 12.4 起 Driver API 可用（13.1 起 Runtime API 也可）。
  3. **两个官方警告**：a) "即使 SM 分区不相交，也不保证 kernel 并发执行或前向进度"（还有 workqueue 等共享资源）；配 `CU_WORKQUEUE_SCOPE_GREEN_CTX_BALANCED` 可最大化互不干扰。b) 分区重配置要重建 green ctx → **预创建几组分区、运行时换 stream 绑定**（Semi-PD 的进程轮换在单进程里退化为引用交换，便宜得多）。
  4. **Windows 支持**：文档未把 Windows 列入排除项（不像 MPS 明说 Linux only），但本次未找到明确的 Windows 支持声明 → **标注：需本机 5 分钟 API 探测确认**（cuDeviceGetDevResource/cuGreenCtxCreate 返回成功即可用）。
  5. **stream priority**（cudaStreamCreateWithPriority）：Windows 可用，但只影响**待调度 block** 的优先级，不能抢占已驻留 block；两个阶段都打满带宽时作用有限。与小 chunk 联用才有效（kernel 短→调度边界多→优先级见效快）。
- **与约束冲突**：无 kernel 数值改动（同一 kernel 在不同 SM 子集上跑，逐位结果不变——SM 分区不改归约顺序）；CUDA Graph 可捕获进 green ctx stream（需验证 graph capture 与 green ctx 的组合，文档允许 cuCtxFromGreenCtx 转成常规 CUcontext 使用）。
- **最小机制**：**双 stream（decode 图高优先级 / prefill chunk 低优先级）+ 可选 green ctx SM 分区（16/64 起步）**，分区比例按 B2 的 roofline 选。这是"单卡版 PD 分离"的正确打开方式：单进程、共享权重/KV、零 IPC。
- 来源：docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GREEN__CONTEXTS.html；MPS man page/官方文档；CUDA 12.4 release notes（green ctx 引入）。

### T2-A3 ・Semi-PD：计算分离 + 存储统一（生产级研究原型，Windows 需换底座）

- arXiv 2504.19867（2025-04），Hong, Chen, Wang, Li, ... Dai, Liang, Wang（清华/无问芯穹系）。**机制**：prefill/decode 各一个进程，用 **MPS 把 x%/y% SM 分给两进程**；权重与 KV 通过 **CUDA IPC 共享一份**；MPS 不支持运行时改 SM 比例 → **双组进程轮换**（推理组+休眠组，休眠组重设比例后在 step 边界角色切换）。
- **sm89+Windows**：MPS+IPC 均 Linux-only → **原样不可用**。【不可用·原样；可借鉴·结构】
- **与约束冲突**：我们是单进程，权重/KV 天然共享，IPC 这一半完全不需要；计算分离用 A2 的 green ctx 替代即可。
- **最小机制**：① "SM 比例是 TTFT/TBT 的调节旋钮"这一建模；② 比例切换放在 step 边界、预创建备选配置（对应我们的预创建 green ctx 组）。
- 落差标注：论文实验为 Linux 数据中心卡 + 稠密模型，Windows/Ada/MoE 无数据。

### T2-B1 ・POD-Attention（ASPLOS 2025）：prefill/decode attention 同 SM 并发融合核

- arXiv 2410.18038（2024-10，v2 2025-02），Kamath, Prabhu, Mohan, Peter, Ramjee, Panwar（MSR India + UT Austin）。**机制**：hybrid batch 的 attention 单核化——prefill CTA 走 tensor core（计算密集）、decode CTA 走 CUDA core（访存密集），**SM-aware CTA 调度让两类 CTA 同 SM 共驻**；配套 tile 尺寸选择、每 SM 并发 CTA 数、virtual decode CTAs、限制 prefill split 数。attention 最高提速 59%（均值 28%）。**实现**：已并入 FlashInfer（flashinfer-ai/flashinfer issue #1022 讨论其 SGLang 集成）。
- **sm89+Windows**：kernel 是 FA2 风格（sm80+ 可移植）；FlashInfer 本体 Windows 支持有限。【需改造·高成本】
- **与约束冲突**：我们的 attention 是 MXFP8 块缩放 KV 的自研核 + 逐位门 → 换 POD 等于重写 attention 并重新证明逐位一致，短期不现实。**且有反例**：flashinfer#1022 报告在 SGLang chunked-prefill 负载下 POD 比独立 BatchPrefill 核慢 ~3×——融合核不是稳赚。
- **最小机制**：只借思想——"计算密集 CTA 与访存密集 CTA 共驻同一 SM 互补"。在我们这里退化为 A2 的 stream/SM 分区 + 小 chunk，而不是融合核。
- 落差标注：论文数字是 A100/H100 稠密 bf16；MoE 4bit + MXFP8 KV 场景未验证。

### T2-B2 ・DuetServe（2025-11，v2 2026-05）：按需自适应 SM 分区 + 无中断 decode 执行（最完整的单卡配方）

- arXiv 2511.04791，Gao, Jiang, Zarch, Wong, Hill, Annavaram（USC/UCR/UW-Madison）。**机制**（已读全文 HTML）：
  1. 默认聚合模式（chunked prefill，decode 优先）；**attention-aware roofline** 预测混批步时延：token 级算子（GEMM/norm，按总 token 数）+ 序列级算子（attention，按每请求 q/c 长度逐项累加）+ 通信项；预测 TBT 将超 SLO 才触发空间分区。
  2. **分区优化器**：初始化时对每个 SM 分区大小实测 Π_SM(S) 与 B_HBM(S)；枚举 decode SM 数 S_d（步长 2），约束 t_d(S_d)≤TBT，目标 max (k·T_decode+T_prefill)/max(k·t_d, t_p)——**一个 prefill 批并行跑 k 个 decode 步**，自然倾向"decode 给刚好够的最小 SM 数，其余全给 prefill"。
  3. **执行引擎**：libsmctrl（Bakita & Anderson，RTAS'23 "Hardware Compute Partitioning on NVIDIA GPUs"，UNC；仓库 rtsrv.cs.unc.edu/cgit/libsmctrl.git，GitHub 镜像 atomicapple0/libsmctrl）把 SM 掩码绑到**每条 stream**；decode 用 CUDA Graph、prefill eager；**先发射 decode 图再发射 prefill**（图发射 <0.5ms，prefill 逐个 launch 几十 ms）；**look-ahead decode**：预分配 k 步 KV slot、预备好 k 步元数据，连发 k 个 decode 图、中间不做 CPU-GPU 同步。
  4. 关键实测（H100）：**20% SM ≈ 60% 峰值带宽**（带宽随 SM 超线性饱和），FLOPs 随 SM 线性 → decode 拿小分区不吃亏。实验：2×H100、CUDA 13.0、Qwen3-8B/14B 稠密、FA3；对 vLLM/SGLang 最高 1.3× 请求吞吐且 TBT 更低。
- **sm89+Windows**：libsmctrl 是 Linux 导向的 C 库（Windows 支持未核实）→ **用 A2 的 green contexts 替代 libsmctrl 即可**，其余全部可移植。【需改造·底座替换】
- **与约束冲突**：无——decode 图照旧（逐位门不变）；look-ahead 要求 KV slot 预留与元数据提前准备，我们连续批处理已有 KV 管理，改造量中等；roofline 的 attention 项要按 MXFP8 KV 的实际字节数重写。
- **最小机制**（按性价比排序）：① **look-ahead k 步 decode 图连发**（消灭每步 host 同步，prefill 才有空隙可钻）；② **decode 图先发射、prefill chunk 后发射**的顺序纪律；③ roofline 触发器（只在 TBT 将超标时分区，平时全卡聚合）；④ 本机重测"带宽-SM 曲线"定分区比例。
- **开源**：论文未附代码链接（自述 ~3000 行 Python 实现），**未核实公开仓库**。
- 落差标注：H100 稠密 bf16 + FA3；我们 Ada MoE 4bit 的带宽-SM 曲线、attention 占比都不同，倍数不可外推，但机制同构。

### T2-B3 ・NanoFlow（2024，开源已核实）：设备内 nano-batch 流水线 + 异步 CPU 调度

- arXiv 2408.12757，Zhu, Zhao, Zhao, ... Kasikci（UW efeslab）。仓库 github.com/efeslab/Nanoflow（已核实存在，C++ 后端 ~4K 行 + Python 前端；CUTLASS GEMM + FlashInfer attention + MSCCL++）。**机制**：把请求切成 **nano-batch**，在算子粒度打破顺序依赖，用**执行单元调度**让 compute-bound（GEMM）、memory-bound（attention/KV）、network-bound 算子同时跑；**异步控制流**：第 i 步结束前就完成 i+1 的批形成与 KV 分配，不等 EOS 检测，i+2 再退休完成请求；完成请求的 KV 逐层异步 offload 到 SSD。8×A100 上对 TRT-LLM v0.8 最高 1.91×（ baseline 均关量化/投机/前缀缓存）。
- **sm89+Windows**：框架 Linux/Docker；机制可移植。【需改造·借机制】
- **与约束冲突**：nano-batch 若把 decode 行拆进不同 GEMM 形状会撞逐位门 → 只对 **prefill 侧**做 nano-batch 切分，decode 图保持整批。
- **最小机制**：① 异步控制流（host 调度与 GPU 执行重叠，我们若已做则跳过）；② prefill chunk 再切 nano-batch，与 decode 图在两条 stream 上交错，用算子级互补（GEMM 吃算力时 attention 吃带宽）代替整块时间片轮转。
- 落差标注：其收益大头在多卡 network overlap 与 70B 稠密；单卡 MoE 4bit 下 network 项为零，收益打折。

### T2-B4 ・多卡 PD 分离家族（对照项，全部不可直接落地）

- DistServe（arXiv 2401.09670，OSDI 2024）：prefill/decode 分卡 + goodput 双 SLO（TTFT/TBT）放置算法。Splitwise（arXiv 2311.18677，ISCA 2024）：相位分池 + 异构硬件（prefill 用高算力卡、decode 用高带宽卡）+ 层间流水。Mooncake（arXiv 2407.00079，FAST 2025）：KVCache 中心调度 + 传输引擎。Llumnix（arXiv 2406.03243，OSDI 2024）：跨实例请求活迁移。
- **sm89+Windows 单卡**：【不可用】（都要求 ≥2 卡/多机）。
- **可借鉴最小机制**：DistServe 的"TTFT 与 TBT 分开定 SLO、按 goodput 而非裸吞吐调参"——落到我们这里就是 A1 的 chunk 预算选择目标函数；Mooncake 的 KV 中心复用我们已有（prefix/context 复用）。其余（KV 传输、迁移）单卡无意义。

### T2 小结（推荐顺序）

1. **第一刀（零 kernel 改动）**：decode 优先 + prefill 固定 chunk 预算的迭代调度（A1），本机扫 chunk 尺寸曲线定预算。
2. **第二刀（小改动）**：DuetServe 的 look-ahead k 步 decode 图连发 + decode 图先发射纪律（B2①②），把 host 同步从关键路径拿掉。
3. **第三刀（平台机制）**：双 stream 优先级 + green ctx SM 分区（A2），分区比例由本机"带宽-SM 曲线"+ roofline 触发器决定（B2③④）；Windows 可用性先做 5 分钟 API 探测。
4. POD 融合核（B1）与 NanoFlow 全套（B3）列为后续选项；多卡家族（B4）只借 SLO 建模。

---

## T3 ・单模型极致特化（剥离通用性，换形状特化/专用核/整模型融合）

### T3.0 先决判断：我们已特化了一半，剩下的收益在"图级宿主开销 + kernel 边界气泡 + MoE 专用融合"

- 已有：单模型、固定形状、decode/verify/draft 三张 CUDA Graph。尚未吃到的（按文献与上游代码推断，具体以 R3 源码侧为准）：每步 ggml 图重建/动态分发（上游 llama.cpp 直到 2024 底才由 PR #8366 引入 graph reuse，ik_llama.cpp PR #94 移植）、kernel 边界气泡、MoE 路由→gather→expert GEMV→scatter 的多 kernel 链。
- **CUDA Graph 不是终点**（Hazy Research 实测，H100）：图内每 kernel 发射仍 ~1.3µs（stream 上 2.1µs），加上前序 kernel 扫尾（straggler blocks）与下一 kernel 的权重/激活加载延迟，BS1 小模型下 vLLM/SGLang 只用到 ≤50% 带宽。**sm89 没有 PDL，图内相邻 kernel 无法重叠**——persistent kernel/megakernel 正是绕开这一点的路线。
- **但要诚实标注 ROI 落差**：上述气泡占比在"小模型 + BS1 + 每 kernel 几十 µs"时最大。我们 8 lane decode 步时延 ~28ms（35.7 tok/s×8），带宽主导，气泡占比小；megakernel 的第一收益场景是**低并发单路延迟**与**MoE 每层大量小 kernel 的链**，以及 draft/verify/prefill 的细粒度共调度（与 T2 协同）。别指望论文里 2.5× 直接落到 8 路吞吐上。
- **NVFP4 在 sm89 只是存储格式**：FP4 block-scaled MMA 是 sm100/sm120 专属（TileLang 的 MXFP8/NVFP4 block-scaled GEMM 明确只在 SM100/SM120 落地，PR #1945/#2364）；上游 ggml 的 NVFP4 走 `vec_dot_nvfp4_q8_1` CUDA-core 点积。凡宣称"NVFP4 原生加速"的 B200 数字对我们无效。

### T3-A1 ・TensorRT-LLM：per-model 构建 + 图填充 + 重叠调度（生产级）

- **机制**：① 经典 TensorRT engine 路径（docs "Use TensorRT Engine" / legacy tensorrt_quickstart）：**每个 (模型, 精度, 并行度, GPU) 组合离线 build 一个 engine**，形状用 optimization profile 固定区间，算子融合走 plugin，权重在 build 期预处理/重排——运行时零通用分发。② 当前 PyTorch 后端（architecture/overview，commit 0c9430e）：PyExecutor 循环 = Scheduler + KVCacheManager + ModelEngine + Sampler；**CUDA Graph padding**：batch 不匹配已捕获尺寸时 pad 到最近的更大档位（实测某些模型/硬件 +22% e2e 吞吐）；**Overlap Scheduler 默认开**：第 n 步 GPU 一发射就准备/发射 n+1，CPU 在 GPU 忙时处理 n-1 的结果。
- **sm89+Windows**：sm89 官方支持；Windows 仅旧分支。框架不搬（GGUF 块不被 TRT 原生支持，重量化违反硬约束）。【不可用·框架；可用·机制】
- **与约束冲突**：图填充多算的 padding 行在 vector 核里行独立，不污染真实行（逐位门安全）；overlap scheduler 不改数值。
- **最小机制**：① (lane 数, draft 数) 档位图族 + pad-to-nearest（与 T1-A2 同一件事）；② **overlap scheduler**：host 在 GPU 跑第 n 步时准备第 n+1 步元数据/KV slot——若本机引擎还没做，这是最便宜的单模型特化收益；③ build 期常量折叠：24 层/2304 hidden/3072 专家全部编译期常量化，去掉运行时 shape 推导与 quant-type switch（每层固定选 NVFP4 核或尾 4 层 GGUF 核）。
- 来源：nvidia.github.io/TensorRT-LLM/architecture/overview.html、legacy/tensorrt_quickstart.html、quick-start-guide（Ada 支持列表）。

### T3-A2 ・ExLlamaV2/V3：消费级单模型族专用引擎（生产级社区项目）

- **机制**：turboderp（现 turboderp-org）出品，只为 Llama 系等少数架构服务：自研 EXL2（V2）/EXL3（V3，基于 Cornell RelaxML 的 QTIP trellis 量化）格式 + 配套手写 CUDA kernel（dequant 融合 GEMV/GEMM、flash attention 集成）；V3 增加 2–8bit KV 量化、TP/EP、投机解码、多模态（格式科普与 DeepWiki 索引，2026-09）。社区定位"单卡性能榨干机"：不做复杂高并发调度，单请求延迟优先。
- **sm89+Windows**：V2 有 Windows wheel（著名）；V3 的 Windows 支持本次未核实（检索到的 wheel 示例为 linux）。【可用·参照系】
- **与约束冲突**：**EXL3 格式不可抄**（重量化违反 GGUF 块硬约束）；可抄的是"为固定模型族手写 dequant 融合核 + 单请求延迟优先"的工程组织。
- **最小机制**：per-tensor 位宽/核选择的离线决策表（我们已固定量化包，退化为 per-layer 核选择表）；KV 量化与 attention 核的一体化设计（我们 MXFP8 KV 已做，对照其 2–8bit 方案查遗漏）。
- 来源：deepwiki.com/turboderp-org/exllamav3（2026-09-12 索引）、everydev.ai/tools/exllamav3（v1.6.1）、aihot.news GGUF/EXL2/EXL3 格式科普（2026-09-19）；github.com/turboderp/exllamav3 已 404（迁组织）。

### T3-A3 ・Project Maya：per-model engine + 专家分层驻留（生产级社区项目，本机有 v1.1.77）

- **机制**（本机 sources/project-maya-v1.1.77/README.md 只读核对 + 仓库 github.com/mw00/project-maya）：为 GLM-5.3/GLM-5.3-Flash/DeepSeek-V4.1-Flash/MiniMax-M3.1-Flash/Hy4-Flash **每个模型单独建一个 engine**（"Each model has an engine built for it"）；**专家按对话热度分层驻留 GPU/RAM/NVMe** 并随聊天迁移；启动时实测 GPU/CPU/RAM/SSD 自调参；Windows + AMD 支持；最多 8 路并发；自有 GGUF 量化档位 XS/S/M/L。
- **sm89+Windows**：原生支持（本机就在 Windows 跑）。【可用·参照系】
- **与约束冲突**：① Maya 重量化到自有档位——我们保持 artifact 块，不抄；② 专家 offload 分层对我们 unnecessary（权重全量驻留 32GB）；③ 本机侦查（R1/R2 口径）Maya 不支持我们尾 4 层的量化类型 → 不能直接换引擎。
- **最小机制**：① "每模型一个 engine"的代码组织（我们已是，确认剥离干净：删掉其他模型的 arch 分支/quant 分支/动态 shape 路径）；② **热专家驻留思想降维到 L2**：全量权重在 VRAM 时，用 cudaStreamSetAttribute accessPolicyWindow / L2 persisting 把高频专家与热 KV 钉在 L2（4080S L2 64MB），减少 DRAM 重读——这是 Maya 分层在"全驻留"场景的等价物；③ 启动期硬件自 profiling 生成调参表（与 T2 roofline 共用）。
- 来源：本机 README（绝对路径见证据节）；github.com/mw00/project-maya（README badge 指向）。

### T3-A4 ・llama.cpp 上游 / ik_llama.cpp：同血缘的"通用引擎内的单模型特化"（生产级）

- **机制**（上游 mmvq.cu，master 2026-11 抓取，全文已读）：
  1. 每种 quant 一个 `vec_dot_*_q8_1` 编译期函数表（含 **NVFP4/MXFP4**）；`mul_mat_vec_q<type, ncols_dst, ...>` 全模板化，行数/融合形态编译期决定。
  2. **MoE 专用多 token 核** `mul_mat_vec_q_moe`：每 token 一个 warp、ids 选专家、gate/bias/GLU/scale 融合进 up-proj。
  3. **按架构调好的 dispatch 表**：Ada 上 Q2_K≤4/Q3_K≤6/其余≤8（注释明说 tuned on RTX 4090）；GB10 有专门 prefetch 路径——"通用引擎"内部其实已经是 per-(arch,quant,shape) 特化。
  4. ik_llama.cpp（github.com/ikawrakow/ik_llama.cpp，issue #1699 核实存在）：IQK 量化族 + **R4 行交错无损重排**（IQ4_K_R4 等，PR 461/462/493）、**融合 MoE 算子**（offload MoE 上 MTP 实测 +20%，社区实测文）、**graph reuse**（PR #94 ← 上游 PR #8366，避免每 token 重建 ggml 图）、量化 KV 的 fattn 核。
- **sm89+Windows**：两者都原生支持。【可用·同血缘】
- **与约束冲突**：R4 重排是**无损 layout 重排（不重量化）**，与"保持 GGUF 块"兼容（上游 --repack 同理）；融合核改动必须过逐位门。
- **最小机制**：① **graph reuse**（若本机每步重建图，先抄这个）；② 无损重排到 sm89 友好 layout（如果当前 block layout 导致非合并访存）；③ 把上游"Ada dispatch 表 + 融合 MoE 向量核"当作我们 8→16/32 行扩展的基线实现（T1.0 已述）。
- 来源：raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/src/ggml-cuda/mmvq.cu；github.com/ikawrakow/ik_llama.cpp/issues/1699；ik_llama.cpp PR #94/#461（转引自社区源码笔记，PR 号未逐一对原仓库核实）。

### T3-B1 ・MPK / Mirage Persistent Kernel：整模型编译成单持久核（开源，MoE 已支持，sm89 未验证）

- arXiv 2512.22219（2025-12 提交，v2 2026-06），Cheng, Zhang, Zhou, ... Ye, Lai, ... Miao, Chen, Jia（CMU/清华/NVIDIA/UMich/PKU）。仓库 github.com/mirage-project/mirage（mpk 分支，开源）。
- **机制**：① **tGraph**：SM 粒度的 task/event 图——task=单 SM 上的计算/通信单元，event=同步点；编译器做 event 融合/归一化（每 task 至多依赖/触发一个 event）/线性化（同 event 触发的 task 连续存放，运行时只用 start/end 两索引）。② **核内运行时**：SM 分 worker 与 scheduler 两类（num_workers + (local+remote schedulers)/4 = 物理 SM 数），去中心化调度，无 CPU 往返。③ **混合发射**：静态算子 AOT 预分配；**MoE 用 JIT 发射**——路由产生的 meta-tensor 决定任务分发，**fused gather-GEMM** 把 token gather 融进 GEMM 加载段，省一轮显存往返。④ **分页共享内存 + 跨 task 软件流水**：cp.async 在当前 task 计算时预取下一 task 数据。⑤ 效果：Qwen-8B 293 次 launch→1 次；单 GPU 对 vLLM/SGLang 1.0–1.7×（A100/H100/B200，小 batch 小模型收益最大）；多 GPU 最高 1.2×；早期博客口径 1.2–6.7×（多 GPU）。
- **MoE 支持已核实**：mpk 分支 demo/ 下有 deepseek_v3、glm4_moe、glm53_moe、glm53_flash、glm53_dsa、kimi_k3_moe、gpt_oss 等 MoE demo（2026-11 抓取目录）。
- **sm89+Windows**：demo 只有 demo_hopper/demo_blackwell，论文测 A100/H100/B200，**无 Ada demo/数据**；构建链 Linux（MPI/nvshmem）。【需改造·高成本；sm89 可用性未验证】
- **与约束冲突**：MPK 从张量程序生成自己的 kernel（bf16/fp16 权重路径），**GGUF 块 dequant 核要以自定义 task 形式接入**（task 是 CUDA 模板，原理可行，工程量大）；生成核的归约顺序≠我们现核 → 逐位门要全量重验；megakernel 取代 CUDA Graph（不冲突，是替代）。
- **最小机制**（不搬整套编译器）：① **fused gather-GEMM**：MoE decode 里把"按 ids gather token→expert GEMV"融成一个核（上游 mul_mat_vec_q_moe 已部分做到，确认我们本机形态）；② **task/event 核内调度**：把一层 MoE 链（router→gather→GEMV→scatter→norm）做成一个 persistent kernel，用全局计数器同步（B2 的轻量版）；③ 跨层权重预取流水（sm89 用 cp.async，不需要 TMA）。
- 落差标注：1.7× 是稠密/大 MoE 在数据中心卡 + 其自有 kernel 生态的数字；我们 GGUF 4bit + 已有 CUDA Graph 的基线更强，增量会小。

### T3-B2 ・Hazy Research Megakernel（ThunderKittens 系）：手写整模型单核（开源，H100/B200 专属）

- 博客 "Look Ma, No Bubbles! Designing a Low-Latency Megakernel for Llama-1B"（2025-05-27，Spector, Juravsky, Sul, Dugan, Lim, Fu, Arora, Ré）；代码 github.com/HazyResearch/Megakernels（开源）。
- **机制**（全文已读）：**on-GPU 解释器**——每 SM 领一条**指令序列**（Python 侧离线排好，可复用数百次 forward）；指令集 = RMSNorm+QKV+RoPE / attention / attention-reduce / O-proj+residual / RMSNorm+up-gate+SiLU / down-proj+residual / RMSNorm+LM-head，全部同一 CUDA 模板（load/store/compute 脚手架）。**共享内存分页**：H100 213KB 切成 13×16KiB 页，指令显式申请/释放，解释器把释放页传下一指令 → 权重加载跨指令流水。**全局计数器同步**：指令完成 increment，开始 wait 目标值；**MLP 中间态切 4 chunk 各带计数器** → down-proj 只等自己的 chunk，不等整个 hidden（比 PDL 的 cudaGridDependencySynchronize 细）。数字：H100 BS1 用到 78% 带宽，~2.5× vLLM、>1.5× SGLang；B200 <680µs/forward；图内 launch 仍 ~1.3µs。
- **sm89+Windows**：**不可用原样**——H100/B200 专属，213KB smem 假设（Ada 每 SM 100KB），指令实现基于其 Hopper/Blackwell 模板。【不可用·原样；可借鉴·设计】
- **与约束冲突**：稠密 Llama-1B BF16、静态 per-SM 调度，**不处理 MoE 动态路由**（需 B3 的动态版）；逐位门要求我们的指令实现保持现核归约顺序。
- **最小机制**：指令模板 + smem 分页 + 细粒度计数器 + chunk 化生产-消费。落地建议：**先只融合一层 MoE decode 链**（不是整模型），验证带宽利用率提升与逐位一致，再逐层扩。
- 落差标注：其 2.5× 的基线是"BS1 + 1B 模型 + 每 kernel 极短"；我们 8 lane + 24 层 MoE 的气泡占比小得多，收益要本机测。

### T3-B3 ・Event Tensor / ETC（MLSys 2026）：动态 megakernel 的编译抽象（MoE 路由 + 变 shape 的正解）

- arXiv 2604.13327（2026-04），Cheng, Jin, Hou, Wang, Lai, ... Jia, Chen（CMU/SJTU/NVIDIA/Berkeley/Princeton/清华/PKU）。
- **机制**：**Event Tensor = 多维事件数组**（元素=SM 粒度任务集完成事件，带 wait count），作为编译器 IR 的 first-class 对象，notify()/wait() 显式编码 tiled task 依赖；**符号维度** → 同一图模板运行时实例化不同 shape（batch/lane 数变化无需重编译/重捕获）；**数据依赖动态性（MoE）** → 动态 push-pop 调度器（依赖解析后 task 推入，SM 原子弹出就绪 task）；调度逻辑直接编译进核，运行时不实例化整图。实验 B200：低 batch 服务与 MoE 层端到端延迟 SOTA，AOT 消除 warmup。
- **开源**：awesome-megakernel 列表标"—"，**未核实公开仓库**。
- **sm89+Windows**：抽象与调度机制可移植（不依赖 B200 特性）；数字不可外推。【需改造·思想可用】
- **与约束冲突**：无原理冲突；它恰好解决我们 T1×T3 的交点——**(lane 数, draft 数) 动态变化时不用预捕获 N 张图**，一个 persistent 模板 + 符号 shape 运行时实例化。
- **最小机制**：① 用 event-tensor 式依赖编码替代"每档位一张图"；② MoE 专家负载不均时用 push-pop 动态派 task（替代静态均分）。这是 megakernel 路线在我们场景的**正确形态**，建议作为中期研究方向跟踪。
- 来源：arxiv.org/abs/2604.13327、hyper.ai/cn/papers/2604.13327（中文摘要）、github.com/qhy991/Awesome-MegaKernel（制品状态表）、Zhaojp-Frank/AwesomePaper-for-AI（机制拆解，二手）。

### T3-B4 ・形状特化工具链：FlashInfer JIT 与 TileLang（前者生产级，后者已支持 Windows）

- **FlashInfer**（arXiv 2501.01005，MLSys 2025，Ye, Chen, Lai, ... Chen, Kasikci, Grover, Krishnamurthy, Ceze；github.com/flashinfer-ai/flashinfer）：block-sparse + 可组合 KV 格式统一存储异构；**attention 模板 JIT**（按 dtype/head_dim/mask/KV layout 特化）；负载均衡调度兼容 CUDA Graph 静态配置；已集成 vLLM/SGLang/MLC。sm89 可用（FA2 系模板）；Windows 官方支持有限（JIT 需 nvcc，未核实）。【需改造·借思想】我们形状全固定 → **不需要运行时 JIT，直接 AOT 特化**；借的是"按 (layout,mask,dtype) 组合生成专用核"的方法论。另：FlashInfer 也是 POD-Attention（T2-B1）的宿主。
- **TileLang**（github.com/tile-ai/tilelang，已核实）：TVM 之上的 Pythonic tile DSL，示例含 GEMM/**Dequant GEMM**/FlashAttention/LinearAttention；**2026-05 PR #2093 加入完整 Windows 构建与运行时支持**；**原生 SM75+ MMA 路径（FP16/INT8/INT4，PR #2198）→ sm89 可用**；persistent tile-scheduler 原语（PR #2441）；DeepSeek V4 算子示例（PR #2148）；MXFP8/NVFP4 block-scaled MMA 仅 SM100/SM120（sm89 走 dequant 融合路径）。【可用·工具】
- **与约束冲突**：新核必须过逐位门 + greedy sha 对照（注意 sha 是对基线输出，近似平票 token 可能翻转 → 要么保持归约顺序逐位一致，要么与用户确认重定基线）。TileLang 生成的核归约顺序可控（显式 tile/loop），比闭源库更容易证明 parity。
- **最小机制**：用 TileLang 为**固定形状**（2304 hidden、固定 expert 中间维、IQ4_XS/NVFP4 块、MXFP8 KV）写 dequant 融合 GEMV/GEMM 与 attention，在 4080S 上 autotune；以现核为 parity 参照。这是"专用核"路线里迭代成本最低的工具。
- 来源：arxiv.org/abs/2501.01005；github.com/tile-ai/tilelang README news（PR 号均见 README）。

### T3-B5 ・MoE kernel 组织参照：MegaBlocks 的 expert-major 无填充组织

- MegaBlocks（arXiv 2211.15841，MLSys 2023，Gale et al.，Stanford/Databricks；github.com/databricks/megablocks）：dropless MoE，**token 按专家排序分组 → 每专家一个 block-sparse GEMM，无 capacity 填充**。训练出身，但组织方式对多 lane decode 同样成立：8 lane 的激活专家并集**每专家权重只读一次**（而非每 token 各读一遍）→ 直接降 T2 的带宽争抢。
- **sm89+Windows**：组织方式与硬件无关；其 CUTLASS block-sparse kernel 本身面向训练形状。【可用·思想】
- **与约束冲突**：expert-major 重排后，**每 token 的点积归约顺序必须与现 vector 核完全一致**才能过逐位门（上游 mul_mat_vec_q_moe 的 per-token-warp 结构天然满足；换成 grouped GEMM 则要重验）。
- **最小机制**：多 lane verify/decode 时按专家 ids 排序分组，组内复用 per-token-warp 点积——权重读一次、token 各算各的。这是 T1（多行）与 T2（带宽）与 T3（专用核）三目标的公共最小机制。
- 落差标注：MegaBlocks 论文数字是训练吞吐，不可外推；此处只借数据组织。

### T3 小结（推荐顺序）

1. **宿主侧特化（最便宜）**：graph reuse + overlap scheduler + 档位图 pad-to-nearest + build 期常量折叠/去动态分发（A1/A4）。
2. **专用核（中成本）**：TileLang 固定形状 dequant 融合核 + 无损重排 + expert-major 分组（B4/B5/A4），全程 parity harness。
3. **持久核融合（高成本、研究性）**：先单层 MoE 链 persistent kernel（B1/B2 最小机制），中期跟踪 Event Tensor 式动态 megakernel（B3）解决变 lane/draft 与路由动态性；整模型 megakernel 是一个季度级项目，不是第一刀。
4. Maya/ExLlama 作为"单模型引擎组织"参照，不作为替换底座。

---

## 结论

**T1 ・多路投机（破 2 lane 封顶）**
- **推荐路线 1（先做）**：行预算与 lane 数解耦 + 全局预算调度。kernel 侧把 MoE per-token-warp 向量核（上游 `mul_mat_vec_q_moe` 同构）token 上限 8→16/32，或零 kernel 改动地把 verify 按 ≤8 行分块多次 launch（行独立 ⇒ 逐位不变）；调度侧抄 vLLM Adaptive Verification 的"全局行预算 + 逐位置 survival probability 跨 lane 排序截断"（DSpark confidence head 或 EMA 估计），配 SGLang 式 (lane,draft) 档位预捕获图。理由：8 行固定预算下多路投机在数学上必亏（T1.0 定量账），这两件事是破局的充要条件，且全部不碰数值路径。
- **推荐路线 2（跟进）**：per-lane 异步 draft/verify 相位 + goodput cost profile（TurboSpec/D-cut/ASPIRE 思想合并），把"何时 verify、猜多长"从全局同步细化到每 lane。理由：接受率逐 lane 差异大，全局同步浪费预算；D-cut 在 MoE 上验证过该方向。
- 树 verify（SpecInfer/Sequoia）与草稿重训（EAGLE-3 系）是后续增益项，不是破封顶的必要条件。

**T2 ・prefill/decode 带宽抢占**
- **推荐路线 1（先做）**：decode 优先 + 固定 prefill chunk 预算的迭代调度（Sarathi-Serve/vLLM V1 结构，但**不混批**——decode 行留在 vector 路径），叠加 DuetServe 的 look-ahead k 步 decode 图连发与"decode 图先发射"纪律。理由：零 kernel 改动、不碰逐位门，直接给 decode 停顿设上界；chunk 尺寸本机扫曲线定。
- **推荐路线 2（第二刀）**：green contexts SM 分区（如 16/64）+ roofline 触发器（只在 TBT 将超标时分区）。理由：这是 MPS 在 Windows 单进程下的合法替代（MPS 明确 Linux-only），sm89 在官方支持列表（8.X，alignment 2）；但**先做 5 分钟 Windows API 探测 + 本机带宽-SM 曲线实测**，因为分区不切 DRAM 带宽，收益上限取决于"少量 SM 能拿多少带宽"（H100 上 20% SM≈60% 带宽，Ada 未知）。
- POD 融合核、NanoFlow 全套列后续；多卡 PD 家族只借 TTFT/TBT 双 SLO 建模。

**T3 ・单模型极致特化**
- **推荐路线 1（先做）**：宿主侧特化——graph reuse、overlap scheduler、档位图 pad-to-nearest、build 期常量折叠与去动态分发；随后用 TileLang（已支持 Windows、sm75+ MMA 路径）为固定形状写 dequant 融合专用核 + expert-major 分组，全程 parity harness。理由：成本最低、与 T1/T2 共享机制（档位图、行独立、专家分组降带宽）。
- **推荐路线 2（中期研究）**：持久核/megakernel——先融合单层 MoE decode 链（MPK 的 fused gather-GEMM + Hazy 的指令模板/smem 分页/细粒度计数器），跟踪 Event Tensor（MLSys 2026）式动态 megakernel 解决变 lane/draft 与路由动态性。理由：sm89 无 PDL，图内 kernel 无法重叠，persistent kernel 是唯一能做跨算子/跨层流水的路线；但整模型 megakernel 工程量大、ROI 在低并发场景最大，不应作为第一刀。
- 明确不推荐：换 TRT-LLM/ExLlama/Maya 底座（GGUF 块硬约束 + 尾 4 层量化类型不支持）；NVFP4"原生加速"叙事（sm89 无 FP4 MMA）。

## 证据

（全部为本次只读检索实际抓取/核对的来源；二手博客仅作线索，关键机制均以一手来源为准。抓取日期 2026-11-24。）

**T1**
1. vLLM 官方文档：docs.vllm.ai/en/latest/features/speculative_decoding/（含 dynamic_speculative_decoding/、adaptive_verification/ 子页；2026-11-13/11-07 更新）——batch expansion、Dynamic SD 查表、Adaptive Verification 全局预算/survival probability/DSpark confidence head、greedy 等价测试与"batch 变化可改 logprobs"声明、dspark method。
2. SGLang 官方文档：docs.sglang.io/advanced_features/speculative_decoding.html、docs.sglang.io/docs/advanced_features/adaptive_speculative_decoding.md——EAGLE/DFLASH/DSPARK/STANDALONE/NGRAM、tree mask kernel 路径（sgl-kernel/csrc/speculative/eagle_utils.cu）、EMA 分档自适应 + 预捕获图切换、overlap V2 要求 topk=1。
3. TensorRT-LLM 文档：nvidia.github.io/TensorRT-LLM/advanced/speculative-decoding.html（commit 0c9430e）——Medusa 树打包/medusa_choices、ReDrafter explicit_draft_tokens + IFB、EAGLE engine 内接受判定。
4. llama.cpp 上游：raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/server/README.md——--spec-type draft-dspark 等、--spec-draft-n-max/n-min/p-min/p-split、multi-slot cont-batching。
5. llama.cpp 上游 kernel：raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/src/ggml-cuda/mmvq.cu（全文抓取）——MMVQ_MAX_BATCH_SIZE=8 断言、Ada dispatch 表（tuned on RTX 4090）、calc_nwarps 随行数变化、mul_mat_vec_q_moe per-token-warp、fusion 仅 ncols_dst=1（dense 路径）、NVFP4/MXFP4 vec_dot。
6. SpecInfer：arXiv 2305.09781（ASPLOS'24，Miao et al.）abs 页；开源 github.com/flexflow/FlexFlow（摘要给出）。
7. Sequoia：arXiv 2402.12374 abs 页；github.com/Infini-AI-Lab/Sequoia（仓库页核实：tree_search.py、A100/L40 growmaps、TODO 明示不支持 INT4/8 与多 GPU；重构版 UMbreLLa）。
8. MagicDec：arXiv 2408.11049 abs 页（Sadhukhan et al.，2024-08，v5 2025-04）；github.com/Infini-AI-Lab/MagicDec（仓库页核实：8×A100/H100/L40 实验、StreamingLLM/SnapKV draft budget）。
9. TurboSpec（原 SmartSpec）：arXiv 2406.14066 abs 页（Liu et al.，2024-06，v3 2025-07 改名；vLLM 上实现）。
10. ASPIRE：arXiv 2609.17943 abs 页（COLM 2026，Ziashahabi et al.，USC，2026-09-16）。
11. D-cut：arXiv 2607.14647 abs 页（Liu et al.，2026-07-16；稠密+MoE，高并发 1.26→1.65×，MoE 最高 3.0×）。
12. EAGLE-2/3：arXiv 2406.16858 / 2503.01840（经 SGLang 官方文档引用核实）；block verification arXiv 2403.10444（同）。
13. DSpark 生态线索（二手，仅作方向佐证）：vLLM/SGLang 的 dspark 支持见 1/2 一手文档；社区实测文（CSDN/gitcode 镜像，2026-10/11）提及 dspark README 的 --spec-draft-n-max 钳 7 与"批量校验翻转近似平票"警告——警告本身与 5 的 kernel 结构分析一致。

**T2**
14. Sarathi-Serve：arXiv 2403.02310（OSDI'24）；SARATHI：arXiv 2308.16369（经 vLLM 官方 optimization 页引用核实）。
15. vLLM 官方：docs.vllm.ai/en/latest/configuration/optimization/（2026-11-22）——V1 chunked prefill 默认开、decode 优先、max_num_batched_tokens 调参（2048 ITL / >8192 吞吐）、引用 2401.08671 与 2308.16369。
16. DeepSpeed-FastGen：arXiv 2401.08671 abs 页（Holmes et al.，2024-01-09，Dynamic SplitFuse）。
17. CUDA Green Contexts：docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GREEN__CONTEXTS.html（v13.5，全文抓取）——7.X/8.X smCount  multiples of 2、9.0+ alignment 8、并发/前向进度无保证、workqueue BALANCED、cuCtxFromGreenCtx。
18. MPS Linux-only：nvidia-cuda-mps-control man page（manpages.ubuntu.com）"available on 64-bit Linux only"；CUDA Features Archive 13.0（docs.nvidia.com）。
19. Semi-PD：arXiv 2504.19867（HTML v1 抓取）——MPS x/y SM 分配、IPC 统一存储、双组进程轮换。
20. POD-Attention：arXiv 2410.18038 abs 页（ASPLOS'25，Kamath et al.）；FlashInfer 集成与性能反例：github.com/flashinfer-ai/flashinfer/issues/1022。
21. DuetServe：arXiv 2511.04791（HTML v2 全文抓取，2026-05-30）——libsmctrl per-stream SM 掩码、attention-aware roofline、分区优化器、look-ahead decode、H100 20% SM≈60% 带宽、2×H100 Qwen3 实验。
22. libsmctrl：github.com/atomicapple0/libsmctrl（仓库页核实；RTAS'23 "Hardware Compute Partitioning on NVIDIA GPUs"，Bakita & Anderson，UNC；原仓库 rtsrv.cs.unc.edu/cgit/libsmctrl.git）。
23. NanoFlow：arXiv 2408.12757（经 Nexus 引用核实）；github.com/efeslab/Nanoflow（仓库页核实：nano-batching、执行单元调度、异步控制流、CUTLASS+FlashInfer+MSCCL++、8×A100 对 TRT-LLM v0.8 1.91×）。
24. FastServe：arXiv 2305.05920（NSDI'26 technical sessions 页 + 社区拆解核实：skip-join MLFQ、迭代级抢占）。
25. 多卡家族：DistServe arXiv 2401.09670（OSDI'24）、Splitwise arXiv 2311.18677（ISCA'24）、Mooncake arXiv 2407.00079（FAST'25）、Llumnix arXiv 2406.03243（OSDI'24）——ID 经多篇 2026 论文参考文献交叉核实（arxiv.org/html/2609.27085v1、2508.01989v1、2507.06608v2）。
26. Nexus（SM 比例测量佐证）：arXiv 2507.06608（HTML 检索结果）。

**T3**
27. MPK：arXiv 2512.22219（alphaXiv abs 页抓取：官方摘要 + 作者列表 + 论文结构概述；MoE JIT/fused gather-GEMM 细节出自其 AI overview，标注为二手）；github.com/mirage-project/mirage（mpk 分支 README 全文 + demo/ 目录核实：deepseek_v3/glm4_moe/glm53_*/kimi_k3_moe/gpt_oss MoE demo、demo_hopper/demo_blackwell、PersistentKernel API、num_workers+schedulers/4=SM 数）；博客 zhihaojia.medium.com/compiling-llms-into-a-megakernel（README 链接）。
28. Hazy Megakernel：hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles（全文抓取：指令解释器、smem 分页 13×16KiB、计数器同步、4-chunk MLP、H100 78% 带宽/2.5× vLLM、图内 launch 1.3µs、PDL 粗粒度）；github.com/HazyResearch/Megakernels（博客给出）。
29. Event Tensor：arXiv 2604.13327（MLSys 2026；hyper.ai 中文摘要 + arxiv HTML 引言抓取 + Awesome-MegaKernel 列表）；机制拆解二手：github.com/Zhaojp-Frank/AwesomePaper-for-AI。
30. FlashInfer：arXiv 2501.01005 abs 页（MLSys 2025，Ye et al.；JIT/block-sparse/CUDAGraph 兼容调度；集成 vLLM/SGLang/MLC）。
31. TileLang：github.com/tile-ai/tilelang（README news 抓取：Windows PR #2093、SM75 MMA PR #2198、tile scheduler PR #2441、SM100 MXFP8 PR #1945、SM120 NVF4 PR #2364、DeepSeek V4 示例 PR #2148）。
32. ExLlamaV3：deepwiki.com/turboderp-org/exllamav3（2026-09-12 索引）、everydev.ai/tools/exllamav3（v1.6.1）、aihot.news 格式科普（EXL3 基于 QTIP；V3 加 KV 量化/TP/EP/投机）；github.com/turboderp/exllamav3 404（迁组织）。
33. Project Maya：本机 E:/infer-build/handoff/inkling-engine-handoff-20261124/sources/project-maya-v1.1.77/README.md（只读核对：per-model engine、专家 GPU/RAM/NVMe 分层、Windows/AMD、8 路、自有量化档位）；公开仓库 github.com/mw00/project-maya（README badge 指向，未另行抓取）。
34. ik_llama.cpp：github.com/ikawrakow/ik_llama.cpp/issues/1699（仓库存在核实）；PR #94 graph reuse、PR #461 R4 家族、融合 MoE（社区源码笔记转引，PR 号未逐一核对原仓库）。
35. MegaBlocks：arXiv 2211.15841（MLSys 2023）；github.com/databricks/megablocks（常识性引用，本次未抓取）。
36. Awesome-MegaKernel 制品状态表：github.com/qhy991/Awesome-MegaKernel（AutoMegaKernel sm75–sm120、Luminal、TileRT 8×B200 二进制 wheel 等条目，作线索未逐一核实）。
37. 本机上游 kernel 对照：E:/infer-build/handoff/inkling-engine-handoff-20261124/sources/ninfer-all-603a99ca/third_party/ggml-quants/src/ggml-cuda/（只读 ls/grep：fork 已重组，vecdotq.cuh/mmq.cuh 存在；未做全面审计，归 R3）。

## 未完成与原因

1. **Green contexts 在 Windows 的可用性未获官方明文**：驱动 API 文档未把 Windows 列入排除项（与 MPS 的"Linux only"明文不同），但也未找到明确支持声明。只读调研无法跑 API 探测（任务禁 GPU 任务）→ 标注"需本机 5 分钟探测"。
2. **MPK 在 sm89 的可用性未验证**：仓库 demo 仅 Hopper/Blackwell，论文测 A100/H100/B200；无 Ada 数据。不编造结论。
3. **ASPIRE、D-cut、DuetServe、Event Tensor 的公开代码仓库未找到/未核实**：摘要与正文均未附链接（DuetServe 自述 3000 行 Python 未言开源）。按"论文声称"口径记录。
4. **POD-Attention 原始独立仓库未定位**：仅核实 FlashInfer 集成（issue #1022）；不影响机制结论。
5. **ExLlamaV3 的 Windows wheel 未核实**（V2 Windows 支持为社区常识，V3 检索到的示例为 linux wheel）。
6. **HASS 细节未核实**，主动略去不展开（避免编造）；EAGLE-2/3 以 SGLang 官方文档引用为准。
7. **本机引擎内部事实未审计**（任务分工归 R3）：mmvq 归约配置是否随行数变化、融合形态、是否每步重建图、DSpark 是否带 confidence head——本报告只标记风险与核对点，不下断言。
8. **所有论文倍数均未在 sm89 + MoE + GGUF 4bit + MXFP8 KV 上复现**（任务禁跑 GPU）；报告内已逐条标注硬件/模型落差。
9. 检索环境时间为 2026-11，故包含 2026 年论文（ASPIRE/D-cut/DuetServe v2/Event Tensor/MPK v2）；2026 年前的经典工作（SpecInfer/Sequoia/MagicDec/Sarathi 等）均已核实原始出处。

## 建议下一步

1. **交 R3/本机侧核对三个 parity 关键点**：① 本机向量核 K 维切分/warp 数是否随 ncols_dst 变化（上游 calc_nwarps 会变）；② decode 与多行 verify 的融合形态是否一致（上游 dense fusion 仅 1 行）；③ 是否每步重建 ggml 图（graph reuse 是否已移植）。
2. **实施队先做两个零风险探测**（非本调研任务内）：① Windows 上 cuDeviceGetDevResource/cuGreenCtxCreate API 探测（不跑 workload）；② 4080S 上"带宽-SM 曲线"与"prefill chunk 尺寸-步时延曲线"微基准。
3. **T1 第一刀原型**：verify 按 ≤8 行分块多 launch（不动 kernel）+ 全局行预算/EMA 接受率调度，过 greedy sha 门后再评估扩行模板（16/32）。
4. **T2 第一刀原型**：decode 优先 chunk 调度 + look-ahead k 步图连发 + decode 图先发射；green ctx 分区作为第二刀，探测通过后上。
5. **T3 第一刀**：graph reuse/overlap/常量折叠清单化；TileLang 单 quant 类型 dequant 融合核 spike（以现核为 parity 参照）。
6. **跟踪清单**：mirage-project/mirage（sm89/Ada 支持进展）、Event Tensor 开源动向、vLLM adaptive verification 的 DSpark confidence head 接口、SGLang DSPARK 多路实现细节。
7. 若用户接受"重定 greedy 基线"，专用核/megakernel 的数值自由度会大很多——建议把这个问题显式提给用户决策（当前硬门下所有新核必须逐位复现旧输出）。