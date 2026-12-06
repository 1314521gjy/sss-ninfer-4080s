# K3・DSpark 多路门控与 verify 8 行天花板

> 证据等级：源码路径 + 运行日志（R1）；多路投机净收益**未实测**。
> 来源：R1-recon.md §C；`sources/ninfer-all-603a99ca/`。

## 两道"策略门"（不是正确性限制）

1. **自动启用门**：`src/runtime/engine/engine.cpp:190-212` `with_family_speculation()`
   - Inkling2 且未显式 `--spec` 时，只有 `max_concurrency == 1` 且 artifact 含 `dspark` 才启用（条件在 `:200-203`）。
   - 默认 3 drafts / floor 0.5：`include/ninfer/engine_options.h:102-103`（`kAutomaticDSparkTokens=3`、`kAutomaticDSparkMinP=0.5F`）。
   - ⇒ 8 路服务用 auto 时**根本没启用 DSpark**：`ninfer-c8.err.log` 无 "DSpark drafter" 行，weights 15.0 GiB（单路 15.4 GiB，drafter 未加载），`bench-ninfer-2-6-8.json` 的 `draft_n=0`。
2. **调度门**：`src/runtime/engine/inkling2_core.cpp:2356-2359` `round_drafts()`
   - `if (spark_drafts != 0) { return decoding == 1 ? drafts : 0U; }`（`:2357`；注释 `:2355` "drafts for one request at a time"）。
   - `steps==0` ⇒ 所有请求进 `batch` 走 `plain_step`（`:2439`、`:2532`）。
   - 即使显式 `--spec dspark --max-concurrency 8`，多路时也不投机；单活跃请求（decoding==1）仍可投机。

## 结构天花板：verify 最多 8 行

- `gguf::kMaxVectorColumns = 8` — `src/ops/linear/gguf/ggml_bridge.h:60`；
- `verify()` 拒绝 `rows > 8` — `src/models/inkling2/executor.cpp:2969`；`decode()` 拒绝 `b > 8` — `:2928-2929`。
- DSpark 3 drafts ⇒ 每 lane 4 行（3 drafts + anchor）⇒ **最多 2 lane 同时投机**（8 行）。
- **8 路全开投机需要换非 vector 的 verify 路径**（split/matrix），属结构性工作，不是改一行开关。

## executor 侧已具备的能力（说明不是布局/正确性限制）

- `Executor::Impl::draft` 对 spark 逐序列调用 `spark_draft`：`executor.cpp:3015-3026`。
- `verify` 支持 per-row widths：`:2952-2992`。
- `speculative_round` 已按行打包 widths（`starts/widths`）：`inkling2_core.cpp:2661-2730`。
- 同一步内 `plain_step(batch)` 与 `speculative_round(speculative)` 已可并存：`:2532-2533`。

## per-lane 异构（1 条 lane 投机、其余 plain）

- **当前不支持**：`steps` 是整步全局量；多 lane 时为 0。
- 三处 lone-request 假设必须复核：
  1. `spark_gate` 仅在 `decoding == 1` 计时 — `:2451`；
  2. `spark_controller` 只处理 "lone drafting + 空 batch/speculative" — `:2482`；
  3. `gated` 观察假设 `batch+speculative==1` — `:2540`。
- 最小改法：`round_drafts` 改看"可投机候选数"而非总 decoding 数 + 把 `drafting` 收窄到 1 条（`:2439-2466`），再复核上述三处。
- 代价：1 lane×4 行 verify + 7 lane plain decode = 每步两次 GPU pass（当前 plain/speculative 也分两次）；专家路由行数变化。**必须 ABBA 看净 wall，不能只看接受率。**

## 决策边界

- 现有成本模型引自 Gemma 4 / RTX 3090（`inkling2_core.cpp:2351-2354`），**未见 Inkling-2-Mini 在 4080S 上的多路投机实测**；任何放开都必须先补本机测量。
- 单路实测接受率 57.8%（564/976，`ninfer-single.err.log`），是"单路 + 3 drafts + auto"的口径，不能外推到多路。