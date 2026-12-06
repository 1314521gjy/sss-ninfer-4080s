# K6・基准口径规范与已知陷阱（发货级判据）

> 证据等级：脚本源码 + 运行日志/JSON 实测（R1，只读复核）；**未重新跑基准**。
> 来源：R1-recon.md §F；`benchmarks/inkling-20261124/*.py`、`run/inkling-20261124/*`。

## 四个脚本的口径矩阵

| 脚本 | 引擎 | 请求方式 | decode 口径 | prefill 口径 | warm-up | 缓存规避 |
|---|---|---|---|---|---|---|
| `ninfer_baseline.py` | NInfer | 非流式，1000 out，temp 0 | 引擎 `timings.predicted_per_second` | 引擎 `timings.prompt_per_second` | **无** | 每次 uuid nonce |
| `bench_ninfer_concurrency.py` | NInfer | 非流式，c=2/6/8 | 聚合=Σcompletion/wall；每请求=引擎 `predicted_per_second` 中位 | 引擎 `prompt_per_second` 中位 | **无** | 每请求 uuid nonce |
| `bench_1000.py` | Strata | 流式，levels 1/8/16/32/64 | 每请求=completion/(total−TTFT)（**墙钟**）；聚合=Σcompletion/wall（含 prefill） | TTFT 推算（墙钟） | **有 1 次**（line 150） | 每请求 uuid nonce |
| `measure_single.py` | Strata | 流式，单请求 | 引擎 `/metrics` delta：output_tokens/decode_ms | 引擎 metrics prompt_ms；另给 TTFT 口径 | **无** | 无 nonce（单次） |

## 必守规范

1. **不可混表**：引擎自报（`predicted_per_second` / `prompt_per_second` / metrics decode_ms）与客户端墙钟（total、TTFT、Σcompletion/wall）必须分列标注；同一张表只能比较同一口径。
2. **warm-up 必须对称**：NInfer 两个脚本当前无 warm-up；Strata `bench_1000.py` 有 1 次。跨引擎对比前统一"每 level 先 1 次 warm-up"。
3. **缓存必须记录**：NInfer 记录 `cache_n`（`timings.cache_n`）与日志 `cache 0 (0.0%)`；Strata 记录 `reused`。**非零样本作废或单独标注**；脚本用 uuid nonce 规避前缀缓存。
   - 本套 NInfer 单路日志 req#1/#2/#3 全部 `cache 0 (0.0%)`、`cache_n=0` ⇒ 无前缀缓存虚高。
4. **样本量 n≥3**：同一配置同一 prompt 的实测方差实例：`ninfer-single.err.log` req#2=136.0 tok/s、req#3=146.6 tok/s（**−7.2%**）。单样本不可作验收。
5. **单路与多路不是同配置**：单路 auto 开 DSpark（564/976 接受，weights 15.4 GiB）；8 路 auto 关 DSpark（`draft_n=0`，weights 15.0 GiB，drafter 未加载）。并行扩展曲线必须注明投机状态。
6. **热机/图状态**：NInfer 启动已做 CUDA Graph capture（`CUDA graphs ready | 257 ms`），请求内无首次捕获；但专家 L2/GPU 频率仍会漂移。
7. **负载固定**：1000 in / 1000 out、temp 0、`reasoning_effort=none`；记录 `finish_reason`（`length` 才算跑满）与 `min_completion_tokens`。

## HANDOFF 表格中不可直接比的数字

- 单路 decode：NInfer 146.6 = 引擎 `predicted_per_second`（predicted_ms 6814.5）；Strata 125.2 = 引擎 metrics decode_ms —— 同为引擎自报，但**不同引擎/量化**（IQ4_XS vs SQ-20），只能当量级参考。
- 单路 prefill：NInfer 3878.9 = 引擎 `prompt_per_second`（prompt_ms 262.2）；Strata 1728 = 引擎 prompt_ms（TTFT 口径 1682）；Strata 为 16 槽 + FP8 KV。
- 并发：NInfer 259.7 与 Strata 209.4/247.6 都是**客户端 wall（含 prefill/TTFT）**；但 NInfer 无 warm-up、非流式、8 槽；Strata 有 warm-up、流式、16 槽、FP8 KV。
- 每请求 decode：NInfer 35.7 是**引擎自报**；Strata 32.1 是**客户端 wall（total−TTFT）**。
- 结论：HANDOFF 的 146.6 / 259.7 **不可直接当验收基线**，只能当量级参考；正式验收必须用统一口径重测（n≥3、warm-up 对称、记录 cache/reused 与投机状态）。

## 已知陷阱

- `ninfer_baseline.py` 用 `useModel` = `inkling-2-mini`；Strata 脚本里 model 名是 `inkling-2-mini-sq-20` —— 不要把两边响应字段混用。
- NInfer 的 `timings` 只覆盖引擎内部 decode/prefill；HTTP/排队/序列化时间只在墙钟里。
- Strata 的 `decode_tok_s`（bench_1000）与 `pure_decode_tok_s`（measure_single）**不是同一口径**，不要互引。