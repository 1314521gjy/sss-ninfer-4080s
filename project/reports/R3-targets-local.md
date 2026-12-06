STATUS: DONE

# R3 新目标本机源码侧侦查

任务：T1 破 verify 8 行 / T2 prefill-decode 抢占 / T3 单模型剥离面。
源码根：`E:/infer-build/handoff/inkling-engine-handoff-20261124/sources/ninfer-all-603a99ca/`

## 结论

1. **T1（verify 8 行）**：8 不是一条硬件限制，而是至少 **5 处叠加**——vector kernel 的 T=1..8 模板与寄存器布局（`a[T][8]`）、MoE vector 的 chunk=1/2/4/8、DSpark drafter 的 uniform attention 8 行、服务并发 `kMaximumConcurrency=8`、以及 executor 的两条显式校验。直接改常量会触发 "columns must be 1..8" 并溢出寄存器。**最快解除 2 lane 封顶的路线是 (c) 分块 verify（≤8 行/子调用）**，exactness 保持；性能路线 (a) 扩到 T=16 需重构寄存器/SMEM；(b) matrix verify 的 kernel 现成，但 matrix 与 vector 无等价证明，逐位一致风险高。另外 **drafter 只能单序列串行出草稿**（每 lane 一次 pass + 一次 host 同步），多路投机必须同时做 drafter 批量化。
2. **T2（prefill/decode 抢占）**：有 **chunked prefill**；prefill 与 decode 在**同一 stream 串行**、无优先级/无重叠；prefill 一次只服务一个请求且是 **SJF**（剩余最短优先）；decode 配额 `decode_rounds_per_prefill` 默认 32 rounds/chunk。c=8 的 4093→619 根因 = **per-request prefill 计时包含等待 + SJF 串行化 + 32:1 配额**，不是"专家核不同"。现成旋钮 `--decode-rounds-per-prefill` 生效；**`--prefill-chunk` 被 Inkling 忽略**（硬编码 2048/1024/512）。
3. **T3（单模型剥离）**：`qwen3_5/` 是"共享基础设施（frontend/load/runtime_types/parameters）+ Qwen 专用（program/execution/state）"的混合体，**不能整目录删**；可低风险删除的是 qwen4_exp/deepseek_v41/gemma4/flint 四个模型及其 core/tests；`HostKVArena`/`DiskKvBridge`/`paged_kv_cache` 等是目标 2/Phase 4 的**可复用件**，不要一删了之；可常量折叠 12 组硬形状（24 层/48 visits/128 experts/top8/GQA3/DSpark block8 等），收益类型是减分支/减 launch/减寄存器/减体积。

## 证据

- 详见 T1/T2/T3 各节的 `file:line` 与命令输出；关键锚点：
  - T1：`ggml_bridge.h:60`；`ggml_bridge_vec.cuh:814/834/1019-1032/1120-1133/1618-1633/1646`；`executor.cpp:1432-1435/1677/2882/2929/2969/2990/3015-3026`；`kernels.cu:3153/3221-3224`；`base.h:12`。
  - T2：`inkling2_core.cpp:1483-1510/1511-1538/1776/2093/285-297/696-699`；`executor.cpp:240/327/3383/3178-3181`；`device.cu:249`；`serve_options.cpp:865-875`；`bench-ninfer-2-6-8.json`。
  - T3：代码量统计（bash）；`.ninfer` 头解析（TextConfig/VisionConfig/DSparkConfig）；`engine.cpp:525-610`；`model_instance.h:4-7`；`inkling2_core.cpp:14-15/217`；`inkling model.cpp:8-9`；ops/core 直接 include 矩阵（Python 统计）。
- 全部只读：未编译、未启引擎、未加载 GPU、未做网络文献调研。

## 未完成与原因

- **未实测** 8 lane×3 drafts 的净 wall 与接受率（只读侦查，禁 GPU）；路线 (c) 的实际收益、路线 (a) 的寄存器/性能影响都需 worker 构建后 ABBA。
- **未验证 matrix verify 与 vector decode 的位一致性**：没有现成跨路径测试；文档只保证 vector 家族内部 same bits。此项需 GPU 单测（greedy sha/逐位）。
- **ops 依赖闭包未做**：只统计了直接 include（如 `gdn_*`/`sparse_moe` 在 Inkling 处为 0），未计算 ops 之间的交叉依赖；构建裁剪前必须补一次图分析。
- **drafter 批量化未设计**：只确认了现状（单序列、串行、host sync），未给出 kernel/API 方案。
- 未做上游网络查证（按任务约束），沿用 R1 的 pin 结论（`603a99ca` / Maya v1.1.77 均无更新版本）。

## 建议下一步

1. **先落 (c) 分块 verify 原型**：executor 内部按每 lane 行序切 ≤8 行子块、逐块 `decode_body` 写 KV、最后统一 `commit`；目标 8 lane×3 drafts。ABBA 测净 wall、接受率，并用 greedy sha 门验收。
2. **同时试 T2 现成旋钮**：`--decode-rounds-per-prefill` = 4/8/16/32（c=8 混合负载）；再让 Inkling 尊重 `--prefill-chunk`（512/1024/2048）做 A/B，观察 decode 抖动与 per-request prefill 计时。
3. **(a) 扩 T=16 先做可行性实验**：单类型 T=16 vs T=1 位一致 + 寄存器/occupancy 评估；确认后再决定是否投入全类型实例化。(b) matrix verify 仅作最后手段。
4. **T3 先做低风险裁剪**：删 4 个模型 + core + tests；再做常量折叠专用 profile（visits/layer-types/heads/experts 优先）；`HostKVArena` 等保留复用。
5. **drafter 批量化单独立项**：当前 N lane = N pass + N 次 host 同步，是 8 路投机的硬瓶颈；与 verify 分块并行推进。

---

## T1・突破 verify 8 行上限

### T1-1 物理来源：至少四个叠加的 "8"，不是一条硬件限制

| # | 8 的位置 | 性质 | 证据 |
|---|---|---|---|
| 1 | `kMaxVectorColumns = 8` | 公开常量，对应 vector kernel 的模板列数包络 | `src/ops/linear/gguf/ggml_bridge.h:60`；`ggml_bridge_vec.cuh:1019-1032`（`launch_columns` 只实例化 1..8，否则抛 "columns must be 1..8"）、`:1120-1133`（`jobs_columns` 同） |
| 2 | vector kernel 的寄存器结构 | `float acc[kRows][T]` + 每个 slice 的 `int a[T][8]`、`float d[T], sum[T]` 都在线程寄存器里 | `ggml_bridge_vec.cuh:814`、`:834`、`:862`；T=8 时已是 64 个 int + 16 个 float 的活跃集，T=16/32 会溢出到 local memory |
| 3 | MoE vector 的 chunk | `moe_launch_fused` 只接受 chunk=1/2/4/8，否则抛错 | `ggml_bridge_vec.cuh:1618-1633`；`cooperative_loads` 对 width>8 返回 false（`:37-40`） |
| 4 | DSpark drafter 的 uniform attention | `spark_pass` 用 `d.block=8` 且 `aa.uniform=true`；uniform attention 明确拒绝 `t > 8` | `executor.cpp:1060-1130`（`spark_pass` 的 b=block）、`kernels.cu:3153`（"a uniform block of 1..8 decode rows"） |
| 5 | 服务并发 | `kMaximumConcurrency = 8`（独立于 kernel） | `include/ninfer/base.h:12`；`model_instance.cpp:296-298`；`inkling2_core.cpp:233`（sequences clamp 1..8） |

- decode 的 `b > kMaxVectorColumns`（`executor.cpp:2929`）与 verify 的 `rows > kMaxVectorColumns`（`:2969`）是两条独立校验，只是恰好同值。
- 结论：**不是"把常量改大"就能解决**；vector 的 8 是寄存器/模板设计上限，MoE、drafter、服务并发各自还有自己的 8。

### T1-2 改大到 16/32 会断在哪些地方（逐个 file:line）

- **dense vector**：`launch_columns`/`jobs_columns` 需要新增 case 并实例化 20 种 block type × T=9..32 × KS（0/5120/6144/10240/17408）× Fused/Cooperative（`ggml_bridge_vec.cuh:1019-1032`、`launch_k` `:1005-1017`、`:1120-1133`）；`vec_rows` 的 `acc[kRows][T]`/`a[T][8]`（`:814`/`:834`）决定寄存器上限——T=32 时每线程 `a` 就 256 个 int，**必须改成按列分块/共享内存**才可能不溢出。
- **MoE vector**：`moe_launch_fused` chunk 1/2/4/8（`:1618-1633`）；`moe_kernel`/`moe_rows_kernel` 的 T 模板（`:1142`、`:1285`）；`kDecodeTokens=8` 的另一条 decode MoE 路径（`:1646`）不在 Inkling 主路径，但同属 8 约束。
- **executor**：
  - `decode_rows()` 固定 `min(kMaxVectorColumns, max(sequences, draft_tokens+1))`（`:1432-1435`）→ 决定 attention scratch 大小（`:1523-1525`）；
  - `decode_body` 把 `c.q8 = !bf16_rows` 写死（`:2882`），与 b 无关；`head_logits_q8` 注释与实现只接受 `t <= 8`（`:2695-2730`）；
  - 专家 q8 路径条件 `act != nullptr && t <= kMaxVectorColumns`（`:1677`）；
  - `expert_input(t, q8)` 的 q8 形态说明（`:1541-1546`）；
  - 图 key：decode=`b`（`:2946`）、verify=`16+rows`（`:2990`），`warm_up` 只预捕获 `b<=8` 与 `rows=draft+1`（`:3042-3082`）；`kGraphReserve=320MiB`（`:1303`）可能需上调。
- **attention（主模型）**：decode/verify 的非 uniform 路径按行开 block，`groups = t`，**没有 8 行上限**（`kernels.cu:3221-3224`）；`row_group>1` 只允许 full visit（`executor.cpp:2409-2412`）；`kMaxRowGroup=4`（`kernels.h:226`）只是"同一序列连续行合块"的优化，不是总行数上限；`kSplitRows=16`（`kernels.h:92`）只影响 split mix 的快速路径（>16 行走普通路径，仍正确）。
- **drafter**：`spark_pass` 的 b=block=8 且 uniform attention 硬拒 t>8（`kernels.cu:3153`）⇒ **drafter 本身不可能 >8 行**，与主模型 verify 行数解耦；扩 verify 不等于扩 drafter。

### T1-3 已有的 matrix verify 路径（可复用性）

- dense：`gguf_project` 在 `t <= 8` 走 vector，`t > 8` 走 matrix（`gguf_linear.cpp:315`、`:331+`；workspace 在 `:249-263` 按 `max_tokens` 预分配，prefill_chunk=2048 已覆盖 32 行）。
- MoE：`experts()` 仅当 `act != nullptr && t <= 8` 走 `moe_vector_product`，否则走 `quantize_moe_matrix_activation + moe_matrix_product`（`executor.cpp:1677-1706`）——**matrix MoE 已存在且支持 >8 行**（tile 16/32/64/128，`ggml_bridge.cu:1419-1500`）。
- head：`forward` 的 matrix head 已支持 `t <= kMaxLogitRows=256`（`executor.h:125`，实现 `executor.cpp:2685-2712`）；decode 的 q8 head 才是 8 上限（`:2695`）。
- matrix kernel 类型：除 IQ1_M/MXFP4 外都有（`matrix_product` 的 switch 明确排除 IQ1_M/MXFP4，`ggml_bridge.cu:1305-1345`）。
- **Exactness 关键**：
  - vector 的设计是"每个 32 值 slice 只解码一次，与每一列点积"（`docs/gguf.md:37-49`），同一行在不同 T 下按列算术不变；文档只声称"同一 launch 的多个 product 各自算完，输出 same bits"（`:49`），以及 MoE decode 核与 `moe_kernel` 逐位一致（`ggml_bridge_vec.cuh:1635-1646` 注释）。
  - matrix 走 llama.cpp 的 `mul_mat_q` 整数 tensor-core（`docs/gguf.md:50-56`），激活编码/累加顺序与 vector 不同；**未找到 vector vs matrix 的等价性测试或文档声明**（`tests/ops/linear/` 有 `test_gguf_vector_rows`、`test_gguf_mmq_limits`，无跨路径对照）。
  - ⇒ **推测（需实测）**：matrix verify 与 vector decode **不逐位一致**。若采用路线 (b)，要么 decode 也切 matrix（T=1 列性能极差），要么放弃"verify 行 == decode 行"的硬门、改为质量门。

### T1-4 DSpark drafter 的 batch 能力

- `spark_pass`：一次只处理**一个序列**的一个 block（b=8 行：anchor + 7 masks），`d.state/prev/drafts/confidence/host` 都是单份 scratch（`executor.cpp:965-972`、`:1049-1130`）；`contexts` ring 才是 per-sequence（`[sequences][kR][hidden]`）。
- `Executor::Impl::draft` 对 spark 逐序列循环 `spark_draft`（`:3015-3026`）；每次 `spark_draft` 末尾做 pinned D2H 拷贝 + `copied->synchronize()` + `memcpy`（`:1178-1209`）⇒ **N 条 lane 的草稿是 N 次串行 pass + N 次 host 同步**。
- 结论：drafter **没有多序列 batch 能力**；多路投机的 drafter 侧成本随 lane 线性增长，且会打断 GPU 流水。若多路投机要高效，drafter 也需要批量化改造（独立立项）。

### T1-5 调度侧能否容纳 >8 行

- `speculative_round` 已按行打包 `starts/widths`，支持多序列异构宽度（`inkling2_core.cpp:2661-2730`）；唯一硬拒在 `verify` 的 `rows > kMaxVectorColumns`（`executor.cpp:2969`）。
- KV/position：`back()` 按序列增长（`:1368-1393`）；verify 的 `decode_body(rows, false)` 用 `rows.sequences` 逐行写 KV；`commit(sequences, kept)` 按 lane 校验 `kept <= verify_widths` 并推进 position（`:2995-3013`）——**没有全局行数假设**。
- 需要同步扩的：attention scratch 按 `decode_rows()` 分配（`:1523-1525`）、warm_up 预捕获（`:3072-3081`）、图 reserve（`:1303`）、`logits_bf16` 行数（`kMaxLogitRows=256` 足够）。

### T1-6 候选路线对比

| 路线 | 改动面 | exactness | 代价量级 | 备注 |
|---|---|---|---|---|
| **(a) 扩 vector T 到 16/32** | dense vector 模板/launch + 寄存器重构（`a[T][8]` 必须分块或进 SMEM）+ MoE chunk + executor 的 decode_rows/q8/head/warmup/图 | 理论保持（按列算术不变），需新增 T=16 vs T=1 的位一致单测 | 大（10–20 处 + kernel 重构 + 编译量爆炸；T=32 寄存器不可行，需换结构） | 性能上限最高；建议先做 T=16 原型 |
| **(b) matrix verify** | 去掉 2929/2969 的拒收；`decode_body` 对 rows>8 改 `c.q8=false`；attention scratch/warmup/图；MoE matrix 已现成 | **高风险**：matrix 与 vector 无等价证明/测试，verify 行大概率 ≠ decode 行 | 中（6–10 处）；kernel 现成 | 若坚持逐位一致，需 decode 也走 matrix（性能不可接受）或改质量门 |
| **(c) 分块 verify（≤8 行/子调用）** | 只在 executor/scheduler：把一轮 `rows` 按每 lane 行序切成 ≤8 行子调用；每块 `decode_body` 写 KV，最后统一 `commit` | **保持**（每行仍走 vector T≤8，按列算术不变） | 小（无 kernel 改；2–4 个子 pass，dense 权重重读） | **最快解除 2 lane 封顶**；建议先落地 (c) 验证 8 lane×3 drafts 的净 wall，再决定是否投 (a) |

- 以 8 lane × 3 drafts 为例：每 lane 4 行，总 32 行；路线 (c) 需 4 个 8 行子 pass（可按"每块 2 行 × 4 lane"打包，块内保持每 lane 行序），KV 由前一块写入、后一块可见；position 只在最终 commit 推进。
- 路线 (c) 的调度改造点：`verify` 增加"行子集 + 每 lane 宽度"的调用方式（或内部循环），`verify_widths` 在全部子块完成后一次性设置；`spark_inject` 的 `spark_rows` 需按子块累计（drafter cache 写入不能丢行）。
- **不建议**把 `kMaxVectorColumns` 直接改成 16：`launch_columns` 没有 9..16 的实例化，运行时会抛 "columns must be 1..8"（`ggml_bridge_vec.cuh:1031`），且寄存器会溢出。

---

## T2・prefill / decode 抢占机制

### T2-1 调度模型：有 chunked prefill，但只有单 stream 时间片

- `step()` 每次只做一件事：**一个 prefill chunk** 或 **一个 decode round**（`src/runtime/engine/inkling2_core.cpp:1483-1510`）。
- prefill 是 chunked：`prefill_step_tokens()` 返回 ≤ `prefill_chunk` 的 token 数（`:1511-1528`），`prefill_step()` 调 `forward`（`:1837-1853`）。
- 选择策略：
  - **SJF**：`prefills_before()` 取"剩余 prompt 最短者"（`:1474-1481`）；一次只有一个 prefilling 请求，一个 chunk 后重新选择（同一请求若仍最短会继续）。
  - **decode 配额**：`decode_rounds_per_prefill`（默认 0 → `prefill_chunk/64` = **32**，构造处 `:696-699`）→ `decode_rounds_before()` 按 chunk 比例（`:1530-1538`）；有 decoding 且 `decode_run` 未达配额时先跑 decode（`:1497-1505`）。
- 结论：**有 chunked prefill；无 preemption/优先级；公平性靠 "decode 轮数配额 + SJF"**。

### T2-2 同 stream 串行，无优先级/重叠

- prefill 与 decode 都在 `device.stream`：executor 成员 `stream = device.stream`（`src/models/inkling2/executor.cpp:240`、`:327`）；`head_stream()` 返回同一 stream（`:3383`）；主 stream 用 `cudaStreamCreateWithFlags(cudaStreamNonBlocking)`，**无 priority**（`src/core/device.cu:249`）。
- 另有 `guess_stream`（专家 L2 预取，仅 `t==1` decode，`executor.cpp:582`）、`transfer_stream`、`vision_stream`（`device.cu:254/259`）。prefill/decode **不**使用这些 stream。
- 没有 prefill/decode 的计算-拷贝重叠；KV image 的 D2H/H2D 也在主 stream（`executor.cpp:3178-3181`）。唯一 side-stream 重叠是 decode 的专家 L2 预取。

### T2-3 实测 prefill 4093→619 的确切机制

- per-request `prefill_seconds = prefill_start..prefill_end`（`:1776`）；`prefill_start` 在首 chunk 前（`:1454`），`prefill_end` 在 prompt 完成时（`:2093`）⇒ **包含等待其它请求 chunk 的时间**。
- c=8 同时到达 8 个 ~1017 token 的 prompt：SJF 会先把一个请求的 chunk 连续跑完（等长时按 id），其余请求在自己的 `prefill_start..end` 区间里等待；于是每请求的 prompt 速率 ≈ 单路速率/并发数（3878/8 ≈ 485–620），与实测 **619 tok/s** 吻合（`bench-ninfer-2-6-8.json`）。
- 有 decoding 后，`decode_rounds_per_prefill=32` 再压缩 prefill 的时间片（每个 chunk 最多 32 个 decode round），prefill 侧继续被饿；反过来，一个 2048 chunk 运行期间 decode 完全停（单 stream），decode 抖动由 chunk 时长决定。
- 另一个事实：prefill 走 **matrix** 专家核、decode 走 **vector** 专家核（见 T1），但两者**从不在同一 launch 混合**——所以不存在"同一 batch 内两种核取舍"的代码，只有调度层时间片。**抢占根因不是专家核差异，而是单 stream + SJF + 32:1 的 decode 配额。**
- 与 CUDA Graph 无关（prefill 本来 eager，`forward()` 不走图）。

### T2-4 可调项清单

| 旋钮 | 现状 | 对 Inkling 是否生效 |
|---|---|---|
| `--decode-rounds-per-prefill N` | serve CLI（`src/serve/serve_options.cpp:870-875`；0..4096；0=`prefill_chunk/64`=32） | **生效**（`inkling2_core.cpp:696-699` 使用） |
| `--prefill-chunk N`（128 倍数） | CLI 存在（`serve_options.cpp:865-869`、`apps/cli/options.cpp:471`） | **不生效**：Inkling 在构造时强制 `{2048,1024,512}` 阶梯（`inkling2_core.cpp:285-297`），忽略用户值 |
| `--max-concurrency` | 1..8 | 生效 |
| `--prefill-stall-budget-ms` | 存在，但注释明确 **Qwen3.5-family only**（`include/ninfer/engine_options.h:630-635`） | 不生效 |
| `--max-pending-requests` / `--pending-timeout-ms` | 队列层 | 生效（不改变 GPU 时间片） |
| priority / preemption | **不存在** | — |
| 多 stream | 主/transfer/vision 已有，prefill/decode 不用 | — |

### T2-5 最小改码候选（按风险排序）

1. **让 Inkling 尊重 `--prefill-chunk`**（`inkling2_core.cpp:285-297`）：小 chunk（512/1024）降低 decode 停顿与单请求等待；代价是 matrix 专家核的 tile 效率下降（同处注释写明 2048 才填满最宽 tile）。作为 A/B 第一项。
2. **混合负载自适应 chunk**：decoding 活跃时用 512/1024，纯 prefill 用 2048；改 `prefill_step_tokens()`/构造阶梯，不动 kernel。
3. **公平调度**：把 SJF 换成 round-robin/加权（等长 prompt 按 lane 轮转），降低"先完成者独占"的等待方差；只改 `prefills_before()`（`:1474-1481`）。
4. **调 `decode_rounds_per_prefill`**：现成旋钮；建议高并发下实测 4/8/16/32（32 会明显饿 prefill）。
5. **prefill/decode 双 stream 并行**：需要拆 workspace/KV 访问、图指针与 PDL scope，风险高，不作为第一步。
6. **统一 batch（prefill+decode 同 launch）**：结构性大改（kernel 路径不同），不属于最小改动。

---

## T3・单模型剥离面

### T3-1 模型与核心清单（代码量，行数含 .cpp/.h/.cu/.cuh）

| 目录 | 行数 / 文件 | 说明 |
|---|---:|---|
| `src/models/qwen3_5/` | 72,978 / 162 | **共享基础设施 + Qwen 专用**混在一起：program 39,869、frontend 15,302、execution 10,213、load 2,918、state 1,464 |
| `src/models/qwen4_exp/` | 17,533 / 29 | Qwen3.8-Flash-Next |
| `src/models/inkling2/` | 9,988 / 20 | 本项目的模型（config/model/executor/kernels/kv_format/kv_planes/cpu_experts/vision） |
| `src/models/deepseek_v41/` | 9,094 / 17 | DeepSeek-V4.1-Flash |
| `src/models/gemma4/` | 8,397 / 23 | Gemma 4 |
| `src/models/flint/` | 4,785 / 12 | Flint |
| `src/models/dspine/` | 1,665 / 8 | DSpine drafter（Inkling 可选，但本 artifact 用 DSpark） |

- runtime 家族核心：`src/runtime/engine/{qwen4_exp,deepseek_v41,flint,gemma4,inkling2}_core.cpp` + 泛型 `model_instance.cpp`、`engine.cpp`、`admission_policy.cpp`、`kv_capacity.cpp`、`device_profile*.cpp`、`host_memory.cpp`、`public_types.cpp`。
- 工厂与分发：`engine.cpp:525-610` 用 `std::variant` 持有 8 种 core，按 `is_gemma4_artifact` / `is_flint_artifact` / `is_inkling2_artifact` / `is_deepseek_v41_artifact` / `is_qwen4_exp_artifact` 分支构造（`engine.cpp:547/560/573/586/599`）。
- Inkling 的自动投机门也在这里：`engine.cpp:190-212`。

### T3-2 三分类（可删 / 可改造复用 / 必须留）

**① 必须留（Inkling 必需）**

| 类别 | 内容 | 证据 |
|---|---|---|
| 模型本体 | `src/models/inkling2/*`（config/model/executor/kernels/kv_format/kv_planes/cpu_experts/vision） | 20 文件、9,988 行 |
| 运行时核心 | `src/runtime/engine/inkling2_core.{cpp,h}`（3,435 行） | 唯一的 Inkling 调度/服务核心 |
| 通用 runtime | `model_instance.*`、`engine.cpp`、`admission_policy`、`kv_capacity`、`device_profile`、`host_memory`、`context_cache/*`、`worker_*`、`session_*`、`public_types` | `model_instance.h:3-8` 是泛型入口 |
| 共享模型层 | `qwen3_5/model.h`（artifact Model）、`qwen3_5/load*` + `load/bindings.h`、`qwen3_5/frontend/*`（tokenizer/processor/prepared_prompt/steering/graft）、`qwen3_5/program/runtime_types.h`、`qwen3_5/execution/parameters.h` + `expert_runtime.h`、`expert_admission.h`、`measurement.*` | `model_instance.h:4-7`、`model_instance.cpp` 的 include、`inkling2_core.cpp:14-15/217`、`inkling model.cpp:8-9` |
| ops | 直接 include 仅 4 组：`ops/common`、`ops/kv_cache`、`ops/linear/gguf`、`ops/moe_experts`（另 `ops::sampling` 走 runtime 调用） | 对 `inkling2*` 的 include 统计 |
| core | arena/device/expert_delivery/pinned_memory/mapped_host_copy/device_wait/device_launch/startup/growable_region/tensor_parallel 等 | Inkling 直接 include |

**② 仅服务其他模型（可删，按风险从低到高）**

| 目标 | 证据/备注 |
|---|---|
| `src/models/qwen4_exp/`（17.5k）、`deepseek_v41/`（9.1k）、`gemma4/`（8.4k）、`flint/`（4.8k）及其 runtime core | `engine.cpp:525-610` 的五个家族分支可缩成只有 Inkling；对应 `tests/models/*` 一并裁 |
| `src/models/dspine/`（1.7k）+ Inkling core 内的 DSpine 分支 | Inkling 支持 `--spec dspine`（`inkling2_core.cpp:120-180`、`594-720`），但本 artifact 只有 DSpark；**若产品决定不做 DSpine 才可删** |
| qwen3_5 的 `program/`（39.9k）与 `execution/` 的 Qwen 专用部分、`state/`（1.5k） | **不能整目录删**：`program/runtime_types.h`、`execution/parameters.h`、`expert_runtime.h` 被 `model_instance.h` 使用（`:5-7`），需先拆共享头 |
| ops 中仅他用的目录 | 直接 include 统计里 Inkling=0 的目录很多（`gdn_*`、`sparse_moe`、`linear_attention`、`hyper_connection`、`ple_inject`、`qsa_indexer`…），但 **ops 之间存在交叉依赖，本次未做闭包分析**（见"未完成"），不能据此直接删 |

**③ 可改造复用（不要一删了之）**

| 组件 | 现状 | 复用方向 |
|---|---|---|
| `HostKVArena`（`core/host_kv_arena.h:18-278`） | 仅 qwen3_5 使用 | host KV/页化（目标 2/Phase 4） |
| `host_kv_clamp.h:7-24` | 仅 qwen3_5 | WDDM 下 pinned host 预算 |
| `DiskKvBridge`/`disk_kv_store`/`direct_storage_reader` | 仅 qwen3_5 | 磁盘 L3 前缀层 |
| `paged_kv_cache`/`paged_kv_view`/`paged_kv_storage` | qwen3_5/qwen4_exp | KV 页化改造参照 |
| `evictable_kv_pool`/`evictable_weight_pool` | qwen3_5 | VRAM 分层/驱逐 |
| `kv_loan`/`kv_expert_loan`/`cyclic_kv_cache`/`linear_attention_state`/`gdn_replay_records` | qwen3_5 | 仅作设计参照（Inkling 架构不同） |
| `stage_plan`/`stage_link`/`transfer_work`/`host_pages`/`host_worker_pool`/`zero_pages` | qwen3_5/qwen4_exp | 多阶段/主机页/传输计划 |
| `context_image_store` + `ContextImageStore<SequenceImage>` | Inkling 已在用 | 前缀复用/长上下文镜像 |

> 说明：以上"仅 qwen3_5"来自**直接 include 统计**（`host_kv_arena.h` 例：inkling=0、qwen35=5），不含传递依赖；结论是"当前只有别人用"，不是"可以删"。

### T3-3 通用性税（具体位置）

1. **架构分发**：`engine.cpp:53`（家族清单）、`:132/196/572`（Inkling 特判）、`:525-610`（8 路 variant + 构造）；`model_instance.cpp` 的 `construct_model`（`:694`）。
2. **Model/front-end 泛型**：`model_instance.h:3-8` 把 qwen3_5 的 `model.h`、`execution/parameters.h`、`frontend/steering.h`、`program/runtime_types.h` 作为公共类型；`frontend/` 15.3k 行被所有 core 共用（`inkling2_core.cpp:14-15/217`）。
3. **动态形状**：`src/models/inkling2/config.h:30-90` 的 `TextConfig` 全部是运行期字段（hidden/vocab/layers/heads/experts/intermediate/block/window/extent…）；executor 在每次 plan/launch 里读取（KV 尺寸 `executor.cpp:382-480`、workspace `:1520-1600`、专家 `:1650-1706`、attention 投影 `:2370-2440`）。
4. **层型/loop**：`config.h:41-44` 的 `std::vector<bool> full_attention`、`:79-86` 的 `core/visits()`（24 层 → **48 visits**）；executor 每 visit 判 `p.full`（如 `:2409`）。
5. **KV 格式分支**：`kv_format.cpp` 支持 mxfp8/int8/rk8v4/rk4v4/f16（`docs/inkling2.md:157-160`）；executor `:380-480` 按 coding 分支；`kv_codec.cuh`/`kv_planes.cu` 按格式模板/分支。
6. **量化格式分支**：`GgmlType` 20 种（`ggml_bridge.h:22-45`）、`gguf_linear.cpp` 与 `moe` launcher 按类型 switch；本 artifact 只用到 8 种（NVFP4/Q8_0/Q6_K/Q5_K/Q5_0/Q4_K/IQ4_XS/IQ4_NL）。
7. **投机泛型**：Inkling core 同时保留 DSpark / DSpine / lookup-ngram 三条路径（`:120-180`、`:594-720`），本产品只用 DSpark。
8. **专家驻留/EP/CPU**：executor 支持 device/host/disk、expert-parallel、CPU 专家（`plan_delivery`、`expert_peers`、`cpu_experts`、`guess_*`）；本机服务只用 device 驻留。
9. **KV 增长/弹性**：`GrowableRegion`/`growing`（`:104-120`、`:1368-1393`）为可变上下文服务；固定 65K 服务可去掉动态增长。
10. **API/工具/vision/grammar**：由 qwen3_5 frontend 提供（tool calls、structured output、vision 媒体预处理、chat template），删除会直接回归这些能力。
11. **上下文缓存**：泛型 `context_cache/*` + `ContextImageStore`；Inkling 只用 image store，hybrid 资源管理器等为 qwen 服务（可编译裁剪但需确认 Inkling 不间接依赖）。

### T3-4 可常量折叠的硬形状（值来自 `.ninfer` 头解析）

| 常量 | 值 | 折叠收益类型 |
|---|---|---|
| 层数 / visits | 24 层 → **48 visits**；full 层 `{5,11,17,23}`；block=6；loop `core 6..18 × 3 passes`；gate_rank=64 | **减分支 + 减 launch**：静态 visit schedule，按层型（sliding/full/loop）编译期选 kernel，去运行时 `full_attention[i]` 判断 |
| hidden / moe width | 2304 / 1152 | 常量索引与 tile；去动态 stride 计算；可 unroll 固定块 |
| heads | q 24 / kv 8（GQA=3）/ head_dim 128 | attention 已有 `group==3` tensor-core 路径（`kernels.cu:3191-3203`），可编译期固定，去掉 1..4 检查与分支 |
| experts | 128 / top-8（总计 3,072 专家）/ caps 4/25 / route_scale 8 / softcap 30 | 静态 routing 容量、workspace 常量、去边界检查；MoE tile 选择可编译期化 |
| vocab | 201024（padded）/ 200058（unpadded） | head 分块常量、去 padding 分支 |
| 相对特征 | d_rel=16 / extent=1024 / sliding_window=1024 / taps=4 | 静态小循环与表尺寸；可 unroll |
| DSpark | 3 层 / block=8 / markov_rank=256 / heads 24-8-128 / target visits `{5,23,41,48}` | drafter 静态 schedule，减分支/减 host 同步（配合多路批量化） |
| 位置上限 | 训练 1M；服务 65K | KV slot/索引常量（若产品固定 65K 档）；否则保留 capacity 参数 |
| vision | 23 层 / hidden 1024 / heads 16 / patch 20 / merge 2 / proj 4096 / 4096 tokens | 静态 vision 核（若保留 vision） |

- 预期收益类型汇总：**减分支**（层型/KV/量化/traits）、**减 launch**（静态计划与融合）、**减寄存器/索引**（固定形状）、**减体积**（裁模型/ops/量化类型）、**编译期 tile 选择**。
- 这些是"候选收益"，本机**未做任何量化测量**；具体收益需 worker 构建专用 profile 后 A/B。

### T3-5 风险与回归面

- **API/工具调用/vision/prefix reuse**：全部由共享 `qwen3_5/frontend` + `context_cache` 提供；裁共享层会直接回归（tool calls、structured output、vision、多轮前缀复用）。
- **删除模型**会波及：`engine.cpp` 的 variant/分支、`model_instance` 的构造、CMake 的 `sources.cmake`、`tests/models/*`、`tests/ops/*` 中引用。
- **构建裁剪**：`src/models/*/sources.cmake` 是现成入口；`ops/*` 各自 CMakeLists；`ninfer_kernels.dll` 的量化类型裁剪收益大，但需确认保留 kernel 的符号与 device image。
- **硬形状折叠**会破坏通用构建与其他 artifact 测试；建议做"专用 profile"（宏/独立 target），保留通用 target 作为参考/回归。
- **许可证/NOTICE**：NInfer Apache-2.0、Maya MIT（若移植）、ggml MIT，裁剪时保留归属。
- **不要误删**：`HostKVArena`/`DiskKvBridge`/`paged_kv_cache` 等虽当前只有 qwen3_5 用，但正是目标 2 与 Phase 4 的可复用基础设施。

### T3-6 剥离优先级（建议）

1. **构建裁剪**（低风险）：删 `qwen4_exp`/`deepseek_v41`/`gemma4`/`flint` 四个模型 + 对应 runtime core + 其 tests；engine 工厂只留 Inkling；收益是编译时间/二进制/维护面立减。
2. **规格固定**（中风险）：把 `TextConfig` 中 12 组形状编译期化，先做 visits/layer-types/heads/experts；用专用 profile target，保留通用 target。
3. **裁 Inkling 内部未用路径**（中高风险）：DSpine、lookup、host/disk 专家、EP、KV 非 mxfp8 格式——去分支/寄存器/代码；需保留 device 驻留 + mxfp8。
4. **qwen3_5 共享层内联**（高风险、收益小）：把 frontend/load/runtime_types 收敛到项目内，只有追求极致体积再做；必须保持 API/vision/prefix 行为。

> 未完成：ops 目录的**依赖闭包**（哪些 ops 只被被删模型间接使用）本次只做了直接 include 统计，未做完整图分析；构建裁剪前需补一次。

