# K8・多路投机：五重 8 限制与三条突破路线

> 证据等级：源码路径 + 运行日志（R3 只读侦查）；**性能数字除特别标注外均未实测**。
> 来源：`reports/R3-targets-local.md` §T1；源码根 `sources/ninfer-all-603a99ca/`。

## 1) 8 不是一条硬件限制，是 5 处叠加

| # | 位置 | 性质 | 证据 |
|---|---|---|---|
| 1 | `kMaxVectorColumns = 8` | 公开常量，对应 vector kernel 的模板列数包络 | `src/ops/linear/gguf/ggml_bridge.h:60`；`ggml_bridge_vec.cuh:1019-1032`（`launch_columns` 只实例化 1..8，否则抛 "columns must be 1..8"）、`:1120-1133`（`jobs_columns` 同） |
| 2 | vector kernel 寄存器结构 | `float acc[kRows][T]` + 每个 slice 的 `int a[T][8]` 都在线程寄存器 | `ggml_bridge_vec.cuh:814/834/862`；T=8 已是 64 int + 16 float 活跃集，T=16/32 溢出 local memory |
| 3 | MoE vector chunk | `moe_launch_fused` 只接受 chunk=1/2/4/8 | `ggml_bridge_vec.cuh:1618-1633`；`cooperative_loads` width>8=false（`:37-40`）；`kDecodeTokens=8`（`:1646`） |
| 4 | DSpark drafter 的 uniform attention | `spark_pass` b=block=8 且 `uniform=true`；uniform attention 拒绝 t>8 | `executor.cpp:1060-1130`；`kernels.cu:3153` |
| 5 | 服务并发 | `kMaximumConcurrency = 8`（独立于 kernel） | `include/ninfer/base.h:12`；`model_instance.cpp:296-298`；`inkling2_core.cpp:233`（sequences clamp 1..8） |

- executor 的两条独立校验：decode `b > kMaxVectorColumns`（`executor.cpp:2929`）与 verify `rows > kMaxVectorColumns`（`:2969`），只是恰好同值。
- **直接把常量改成 16 会失败**：`launch_columns` 没有 9..16 的实例化，运行时抛 "columns must be 1..8"（`ggml_bridge_vec.cuh:1031`）；同时 `a[T][8]` 的寄存器需求会溢出。

## 2) 三条突破路线

| 路线 | 改动面 | exactness | 代价量级 | 备注 |
|---|---|---|---|---|
| **(a) 扩 vector T 到 16/32** | dense vector 模板/launch + 寄存器重构（`a[T][8]` 必须分块或进 SMEM）+ MoE chunk + executor 的 decode_rows/q8/head/warmup/图 | 理论保持（按列算术不变），需新增 T=16 vs T=1 位一致单测 | 大（10–20 处 + kernel 重构 + 编译量爆炸；T=32 寄存器不可行） | 性能上限最高；建议先做 T=16 原型 |
| **(b) matrix verify** | 去掉 2929/2969 的拒收；`decode_body` 对 rows>8 改 `c.q8=false`；attention scratch/warmup/图；MoE matrix 已现成 | **高风险**：见下 | 中（6–10 处）；kernel 现成 | 若坚持逐位一致，需 decode 也走 matrix（性能不可接受）或改质量门 |
| **(c) 分块 verify（≤8 行/子调用）** | 只在 executor/scheduler：把一轮 `rows` 按每 lane 行序切成 ≤8 行子调用；每块 `decode_body` 写 KV，最后统一 `commit` | **保持**（每行仍走 vector T≤8） | 小（无 kernel 改；2–4 个子 pass，dense 权重重读） | 最快解除 2 lane 封顶；见第 5 节的带宽异议 |

- **matrix vs vector 的 exactness**：vector 的设计是"每个 32 值 slice 只解码一次，与每一列点积"（`docs/gguf.md:37-49`）；matrix 走 llama.cpp `mul_mat_q` 整数 tensor-core（`docs/gguf.md:50-56`）。文档只保证 **vector 家族内部** same bits（`:49`）与 MoE decode 核 vs `moe_kernel` 逐位一致（`ggml_bridge_vec.cuh:1635-1646` 注释）；**未找到 vector vs matrix 的等价性测试或文档声明**。⇒ **推测（待实测）**：matrix verify 与 vector decode 不逐位一致。
- matrix 路径的现成性：dense `gguf_project` 在 `t>8` 自动走 matrix（`gguf_linear.cpp:315/331+`）；MoE `experts()` 在 `t>8` 或 `act==nullptr` 时走 matrix（`executor.cpp:1677-1706`）；head matrix 路径支持 `t<=256`（`kMaxLogitRows`，`executor.h:125`）。

## 3) Drafter 没有 batch 能力（多路投机的硬瓶颈）

- `spark_pass` 一次只处理**一个序列**的一个 block（b=8 行：anchor + 7 masks）；`d.state/prev/drafts/confidence/host` 都是单份 scratch（`executor.cpp:965-972`、`:1049-1130`）；只有 `contexts` ring 是 per-sequence。
- `Executor::Impl::draft` 对 spark 逐序列循环 `spark_draft`（`:3015-3026`）；每次 `spark_draft` 末尾做 pinned D2H + `copied->synchronize()` + memcpy（`:1178-1209`）。
- ⇒ **N 条 lane 的草稿 = N 次串行 pass + N 次 host 同步**。多路投机必须**单独立项做 drafter 批量化**，否则 8 路的投机收益会被 drafter 侧吃掉。

## 4) 调度/KV/position 侧可以容纳 >8 行

- `speculative_round` 已按行打包 `starts/widths`，支持多序列异构宽度（`inkling2_core.cpp:2661-2730`）；唯一硬拒在 `verify` 的 `rows>8`。
- `back()` 按序列增长（`executor.cpp:1368-1393`）；verify 用 `rows.sequences` 逐行写 KV；`commit(sequences, kept)` 按 lane 校验并推进 position（`:2995-3013`）——**没有全局行数假设**。
- 主模型 attention 的非 uniform 路径按行开 block，`groups=t`，无 8 行上限（`kernels.cu:3221-3224`）；`kMaxRowGroup=4` 只用于 full visit 的连续行合块（`kernels.h:226`、`executor.cpp:2409-2412`）。
- 需要同步扩的：attention scratch 按 `decode_rows()` 分配（`executor.cpp:1432-1435`、`:1523-1525`）、`warm_up` 预捕获（`:3042-3082`）、图 reserve（`:1303`）、图 key（verify=`16+rows`，`:2990`）。

## 5) 主脑 architectural 异议（**未实测估算**，原文收录）

> 以下为**未实测估算**，不得当作已验证结论；Worker 必须用 ABBA 净 wall 验证或推翻。

- 路线 (c) 把一轮 verify 拆成 N 个子 pass，**每个子 pass 重读一遍权重**；本机是带宽受限引擎。
- 估算前提：每 lane 4 行（3 drafts），每轮期望提交约 **2.1 token**（由 57.8% 接受率链式估算）。
- **每 token 的权重读次数 ≈ `ceil(lanes×4/8) / 2.1`**：

| lanes | ceil(lanes×4/8) | 每 token 权重读次数 | 对比 plain decode=1.0 |
|---:|---:|---:|---:|
| 2 | 1 | ≈0.48 | 赚 |
| 4 | 2 | ≈0.95 | 约打平 |
| 6 | 3 | ≈1.43 | 亏 |
| 8 | 4 | ≈1.90 | 明显亏 |

- ⇒ **推论：路线 (c) 在 ≤4 lane 可能赚，到 8 lane 很可能净亏**；交叉点约在 4 lane。
- MoE 侧因专家并集效应，放大倍数会小于 4×（估约 2×）；但 dense/attention 权重是实打实的 4×。
- ⇒ **路线 (c) 只能当"功能验证载体 + 低 lane 数探针"，不是 8 路投机的性能终点**；真正的性能路线必须让 32 行在**一次权重读**内完成（路线 a 扩 T，或 b 解决 exactness）。
- 该估算**未实测**；需 worker 以 ABBA 净 wall（含接受率、提交 token 数）验证/推翻。

## 6) 陷阱

- 不要只改 `kMaxVectorColumns`：会抛错 + 寄存器溢出。
- 不要假设 matrix 与 vector 逐位一致：没有证据；换核必须过 greedy sha/双精度对照。
- 扩 verify 行数不等于扩 drafter：drafter 的 8 行是独立硬限。
- 扩行数必须同步扩 attention scratch、warm-up 图捕获与图 reserve，否则首请求会有 capture 尖峰/内存不足。
- 路线选择要有 exactness 门：投机正确性要求 verify 行与 decode 行一致；任何近似都要显式改质量门。