# K9・prefill/decode 抢占的真实机制与旋钮

> 证据等级：源码路径 + 基准 JSON/日志（R3 只读复核）；**未重新跑基准**。
> 来源：`reports/R3-targets-local.md` §T2；源码根 `sources/ninfer-all-603a99ca/`。

## 1) 根因：单 stream 串行 + SJF + 32:1 decode 配额

- **不是带宽争用，也不是专家核差异**：prefill 与 decode 从不在同一 launch 混合。
  - `step()` 每次只做一件事：一个 prefill chunk 或一个 decode round（`src/runtime/engine/inkling2_core.cpp:1483-1510`）。
  - prefill 是 chunked：`prefill_step_tokens()` ≤ `prefill_chunk`（`:1511-1538`），`prefill_step()` 调 `forward`（`:1837-1853`）。
  - **SJF**：`prefills_before()` 取"剩余 prompt 最短者"（`:1474-1481`）；一次只有一个 prefilling 请求，一个 chunk 后重新选择（同一请求若仍最短会继续）。
  - **decode 配额**：`decode_rounds_per_prefill` 默认 0 → `prefill_chunk/64` = **32**（构造 `:696-699`）；`decode_rounds_before()` 按 chunk 比例（`:1530-1538`）；有 decoding 且未达配额时先跑 decode（`:1497-1505`）。
- **同一 stream**：prefill 与 decode 都在 `device.stream`（`src/models/inkling2/executor.cpp:240/327`；`head_stream()` 返回同一 stream，`:3383`）；主 stream 无 priority（`src/core/device.cu:249`）。
- 另有 `guess_stream`（专家 L2 预取，仅 t==1 decode，`executor.cpp:582`）、`transfer_stream`、`vision_stream`（`device.cu:254/259`）；prefill/decode 不使用。KV image 拷贝也在主 stream（`executor.cpp:3178-3181`）。
- **无 preemption、无优先级、无计算-拷贝重叠**；唯一 side-stream 重叠是 decode 的专家 L2 预取。

## 2) 口径陷阱：4093→619 不能当"带宽被抢"的证据

- per-request `prefill_seconds = prefill_start..prefill_end`（`inkling2_core.cpp:1776`）；`prefill_start` 在首 chunk 前（`:1454`）、`prefill_end` 在 prompt 完成时（`:2093`）⇒ **包含等待其它请求 chunk 的时间**。
- c=8 同时到达 8 个 ~1017 token prompt：SJF 会先把一个请求的 chunk 连续跑完（等长按 id），其余请求在自己的 `prefill_start..end` 区间等待；于是每请求 prompt 速率 ≈ 单路/并发数（3878/8 ≈ 485–620），与实测 **619 tok/s** 吻合（`bench-ninfer-2-6-8.json`）。
- ⇒ **4093→619 主要是串行化 + 计时口径**，不能作为"带宽被抢"的证据；真正的带宽问题需看同口径的聚合吞吐/器件利用率。

## 3) 可调项（旋钮表）

| 旋钮 | 现状 | 对 Inkling 是否生效 |
|---|---|---|
| `--decode-rounds-per-prefill N` | serve CLI（`src/serve/serve_options.cpp:870-875`；0..4096；0=`prefill_chunk/64`=32） | **生效**（`inkling2_core.cpp:696-699`） |
| `--prefill-chunk N`（128 倍数） | CLI 存在（`serve_options.cpp:865-869`、`apps/cli/options.cpp:471`） | **完全无效**：Inkling 构造时强制 `{2048,1024,512}` 阶梯（`inkling2_core.cpp:285-297`），忽略用户值 |
| `--max-concurrency` | 1..8 | 生效 |
| `--prefill-stall-budget-ms` | 存在，但注释明确 **Qwen3.5-family only**（`include/ninfer/engine_options.h:630-635`） | 不生效 |
| `--max-pending-requests` / `--pending-timeout-ms` | 队列层 | 生效（不改变 GPU 时间片） |
| priority / preemption | **不存在** | — |
| 多 stream | 主/transfer/vision 已有，prefill/decode 不用 | — |

## 4) 最小改码候选（按风险排序）

1. **让 Inkling 尊重 `--prefill-chunk`**（`inkling2_core.cpp:285-297`）：小 chunk（512/1024）降低 decode 停顿与单请求等待；代价是 matrix 专家核 tile 效率下降（同处注释写明 2048 才填满最宽 tile）。作为 A/B 第一项。
2. **混合负载自适应 chunk**：decoding 活跃时用 512/1024，纯 prefill 用 2048；改 `prefill_step_tokens()`/构造阶梯，不动 kernel。
3. **公平调度**：SJF 改 round-robin/加权（等长 prompt 按 lane 轮转），降低"先完成者独占"的等待方差；只改 `prefills_before()`（`:1474-1481`）。
4. **调 `decode_rounds_per_prefill`**：现成旋钮；高并发建议实测 4/8/16/32（32 会明显饿 prefill）。
5. **prefill/decode 双 stream 并行**：需拆 workspace/KV、图指针与 PDL scope，高风险，不作为第一步。
6. **统一 batch（prefill+decode 同 launch）**：结构性大改（kernel 路径不同），不属于最小改动。

## 5) 陷阱

- 不要把 619 当作带宽结论：它是"等待 + 计时包含排队"的产物。
- `--prefill-chunk` 在 Inkling 上被静默忽略——改它不会生效，必须改代码。
- `decode_rounds_per_prefill=32` 在"还有 prompt 未完成、同时有 decode"时会让 prefill 只拿到 1/32 时间片；先用现成旋钮降低。
- prefill 走 matrix 专家核、decode 走 vector 专家核，但二者从不混合；"专家核不同"不是抢占机制。
- prefill 本来就是 eager（`forward()` 不走 CUDA Graph），与图无关。