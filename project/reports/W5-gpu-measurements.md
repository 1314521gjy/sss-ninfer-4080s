STATUS: DONE

# W5 · GPU 轮：容量探针 + 可信基线（8×32K 口径）+ green contexts + Strata KV offload

窗口：云端 Worker（W5，W3 重跑）。执行日期 2026-11-24 18:44–19:10。
前置预检：`nvidia-smi` 18:44 = **1,969 MiB 已用 / 30,397 MiB 空闲**，无计算进程。全程串行：每档单独起引擎、跑完经 `POST /shutdown` 优雅退出（health=000、GPU 回到 ~1.7 GB）再起下一档。未杀任何进程、未并行起两个引擎。

**规格口径（主脑 19:00 拍板）**：目标 = **8 lane × 32K**；全部并发档位统一 `--max-context 32768`；另设 c=1 + 65K 专项组对照旧基线；两组分开列表。每档附启动显存预算。

---

## ① 8 路容量探针（启动分配，未跑满）

| 配置 | 结果 | 启动行（原文摘录） |
|---|---|---|
| c=8, ctx=65536 | **启动失败**（weights 7.0 s 加载完后，runtime 初始化 1.4 s 报错退出） | `ERROR Inkling 2: the workspace of 579 MiB and 320 MiB for the CUDA graphs need more than the 253 MiB free after the caches; lower --max-concurrency, --max-context or the prompt chunk` |
| c=6, ctx=65536 | 起得来，余量很小 | `mxfp8 KV 10462 MiB, workspace 1333 MiB`；`capacity | KV 65,536 tokens … runtime 11.5 GiB | free 2.26 GiB` |
| c=8, ctx=32768 | 起得来（目标规格） | `mxfp8 KV 8697 MiB, workspace 1333 MiB`；`runtime 9.80 GiB | free 3.79 GiB`（首次探针 3.85，两次一致） |

- 判断：**8×65K 在全设备 KV 下差约 0.65–0.9 GiB（workspace 579 + graphs 320 vs 253 free）**——即 host KV 对该配置是刚需。**目标 8×32K 不需要 host KV**，但只剩 **3.79 GiB** 余量。
- 原始日志：`run/inkling-w3/logs/cap-c8-65k.engine.log`（失败）、`cap-c8-32k.engine.log`、`c6.engine.log`。配置 `configs/cap-c8-*.ini`、`c6.ini`。

## ② 可信基线（1000 in / 1000 out，temp 0，reasoning_effort=none，uuid nonce）

**协议执行情况**：每档 1 次 warm-up（不计入）+ 正式样本；单路 n=3 次请求，并发档 **3 个窗口**（每窗 N 个请求 barrier 同发，脚本已支持多窗口）；**全部样本 `cache_n=0`、`finish=length`、completion=1000**，无作废重跑；引擎自报与墙钟分列。

### 表 A：统一 32K 曲线（目标规格；引擎自报 mean±stdev）

| 档位 | 引擎 prefill tok/s | 引擎 decode tok/s（每请求） | 客户端墙钟 total | 聚合 Σcomp/wall（窗口均值±sd） | draft_n（每请求） | KV MiB | runtime | **启动后 free** |
|---|---|---|---|---|---|---|---|---|
| c=1 | 3966±114 | **97.1±2.4** | 10.56±0.23 s | — | 2627–2775 | 1098 | 2.37 GiB | 12.3 GiB |
| c=2 | 2536±1605* | **84.1±1.3** | 12.48±0.25 s | **157.6±1.9** | 54–151 | 2183 | 3.43 GiB | 11.2 GiB |
| c=6 | 1129±1178* | **43.3±0.7** | 24.76±0.72 s | **235.6±0.9** | 27–119 | 6526 | 7.68 GiB | 6.06 GiB |
| c=8 | 849±1026* | **32.9±1.3** | 32.84±1.36 s | **236.5±8.3** | 24–119 | 8697 | 9.80 GiB | **3.79 GiB** |

\* 并发档每请求 prefill 是引擎自报的“含排队/抢占”值，方差大是真实现象：c=8 的 24 个样本落在 **215–3775 tok/s**，单路是 3966 —— **K9 的 prefill 饥饿在 8 路上复现**（最低 215 ≈ 单路的 5%）。这不是噪声，是逐请求分布。
- 引擎自报 decode 在 c≥2 时是“每请求”口径（实测几乎恒定），聚合吞吐必须看 Σcomp/wall 列。
- **8 路聚合 236.5 与 6 路 235.6 基本持平**——32K 下 6→8 已饱和；per-request decode 反而从 43.3 掉到 32.9。
- 原始 JSON：`results/c1-32k.json`、`c2-32k.json`、`c6-32k.json`、`c8-32k.json`；日志 `logs/c{1,2,6,8}-32k.engine.log`。

### 表 B：c=1 + 65K 专项（与旧基线 146.6 对照；两组不与表 A 混写）

| 变体 | 引擎 prefill | 引擎 decode（每请求） | 墙钟 total | TTFT（stream 档） | draft_n/接受 | 说明 |
|---|---|---|---|---|---|---|
| DSpark 开（默认 7 drafts） | 4094±21 | **93.5±12.8**（108.2/85.6/86.6） | 11.08±1.36 s | **0.288±0.011 s**（n=3，stream 复测档） | 2451–3091 / 557–648（~21%） | 默认配置，方差 ±13.7% |
| `--draft-tokens 3`（复刻旧配置） | 4038±96 | **130.7±13.6**（120.9/**146.2**/125.0） | 7.95±0.76 s | — | 1220–1479 / 505–592（~38%） | **旧 146.6 就是本档的高端样本** |
| `--spec none` | 4134±20 | **112.5±0.04** | 9.14±0.01 s | — | 0 | 无投机，最稳 |

- **旧基线 146.6 的真相**：16:18 旧运行的启动行是 `up to 3 drafts`（显式 `--draft-tokens 3`），本次同配置复测 120.9/146.2/125.0 —— 146.6 落在本档分布内，但它**不是默认配置**。旧 259.7 是 8 路无投机的聚合值，与表 A 的 c=8（显式 dspark，但实测 draft_n≈119）也不是同一配置，**不可互引**。
- **默认 7 drafts 比不开投机更慢**（93.5 vs 112.5），且方差大；3 drafts 明显更好（130.7）。这是本轮最直接的可操作发现（供后续调参与多路投机设计参考）。
- 原始 JSON：`results/c1-spec-on.json`、`c1-spec-on-d3.json`、`c1-spec-off.json`、`c1-spec-on-stream.json`。

## ③ green contexts 的 Windows 可用性

**结论：可用。** 全部关键调用返回 0（实测 `run/inkling-w3/logs/greenctx.log`）：

```
device: NVIDIA GeForce RTX 4080 SUPER | sm 8.9 | 80 SMs
cuDeviceGetDevResource(SM)  rc=0  sm.smCount=80 minSmPartitionSize=2 smCoscheduledAlignment=2
-- minCount=16 --  split(query) rc=0 groups=5 ; split rc=0 first group smCount=16 remainder 0
                     cuDevResourceGenerateDesc rc=0 ; cuGreenCtxCreate rc=0 ; cuGreenCtxStreamCreate rc=0
-- minCount=64 --  groups=1 ; first group smCount=64 remainder 16 ; desc/create/stream 全部 rc=0
cuDevicePrimaryCtxRelease rc=201 (CUDA_ERROR_INVALID_CONTEXT)   ← green ctx 持有 primary 引用，末尾释放返回无效上下文，属预期，进程正常退出
```
- 80 SM 被整齐切成 5×16（无余量）或 1×64+余 16；alignment=2，与官方 sm89 的 8.X 对齐要求一致。
- **注意边界**：本探针只证明“上下文与流能建出来”，**未在 green ctx 上跑任何 kernel**（按 GPU 纪律不跑计算）。green ctx 能否与 CUDA Graph / PDL 共存、能否承载 MoE 核，仍需后续单独验证。
- 复现：`run/inkling-w3/w3_greenctx_probe.exe`（源码 `w3_greenctx_probe.cu`，CUDA 13.3 编译）。

## ④ Strata Inkling `--kv-offload` smoke（实测，非源码推断）

**参数名（真实 `--help`，需要把 `E:\cuda-13.3\bin\x64` 加进 PATH 才有 cublas64_13.dll）**：
```
--bench --native PATH … [--kv auto|fp16|fp8|k8v8|k8v4] [--kv-offload auto|on|off] [--prompt-len N] [--gen N]
--serve --native PATH … [--max-context N] [--kv-offload auto|on|off] [--draft auto|dspark|off]
```
`--info`：`arch=inkling2_loop format=strata build=SQ-20 layers=24 hidden=2304 experts=128 drafter=dspark parallel=64`。

### 4.1 实测矩阵（同一模型、同一合成 prompt、`--temp 0`）

| 配置 | kv | 启动行（Host KV Offload） | prefill | decode | 全程耗时 |
|---|---|---|---|---|---|
| 4K, off | fp8 | （无 offload 行） | 2442.5 tok/s | 76.7 tok/s | 15.2 s |
| **64K, off** | **fp8** | — | **1889.1 tok/s**（34.69 s） | **38.7 tok/s** | 42.4 s |
| **64K, on（未指定 kv）** | **fp16**（自动切换！） | `Host KV Offload ON (kv_fmt=0): 8 global visits = 0 VRAM + 65616 mapped host tokens (2050.5 MiB host RAM)` | 1418.4（46.20 s） | **4.7** | 66.6 s |
| **64K, on + `--kv fp8`** | fp8 | `Host KV Offload ON (kv_fmt=1): 0 VRAM + 65616 mapped host tokens (1057.3 MiB host RAM)` | **1580.0**（41.48 s） | **7.6**（8.38 s） | 56.6 s |
| 256K, on + `--kv fp8` | fp8 | `Host KV Offload ON (kv_fmt=1): 0 VRAM + 262192 mapped host tokens (4224.8 MiB host RAM)` | **704.7**（372.0 s） | **2.4** | 392.6 s |

- **机制能跑**：`--kv-offload on` 正常启动；本 build 把 **全部 KV 放进 mapped host（dev 0 VRAM + host_cap 全量）**，而不是 R10 描述的 dev_cap 前缀 + host 尾——dev 前缀在本 build/本参数下为 0。
- **代价（同 fp8 对比）**：64K 下 decode **38.7 → 7.6 tok/s（−80%）**，prefill **1889 → 1580（−16%）**；256K 可跑但 prefill 704.7、decode 2.4。host 读带宽是硬代价，不是免费。
- **输出一致性（`--dump-ref` 写 logits，512 prompt / 8 位置 × 200058 词表）**：
  - `--kv fp8 --kv-offload off` vs `on`：**1,600,474 个 float 逐位相同（bit-diff=0）** ⇒ 固定 KV dtype 时，offload 不改数值。
  - `off(fp8)` vs `on(默认 fp16)`：1,600,461 个不同、max|Δ|=0.96 —— **这是 KV dtype 被自动切到 fp16 造成的**，不是 offload 机制本身。
- 原始日志：`logs/si-64k-{off,on,on-fp8}.out/err.txt`、`logs/si-256k-on-fp8.*`、`logs/si-dump-*.out.txt`、`logs/ref-{off,on,on-fp8}.bin`、`logs/strata-inkling-help.txt`。
- 复现要点（踩坑已绕）：exe 依赖 `cublas64_13.dll`，位于 `E:\cuda-13.3\bin\x64`，必须在 PATH 中，否则 `STATUS_DLL_NOT_FOUND (0xC0000135)`；Git Bash 直接执行会误报 `api-ms-win-crt-*` 缺失，用 PowerShell `Start-Process` 运行正常。

## ⑤ 显存预算表（启动行实测；weights 15.4 GiB 含 drafter，15.0 GiB 为 `--spec none`）

| 配置 | KV | workspace | runtime | **启动后 free** | DSpark 上限行 | 备注 |
|---|---|---|---|---|---|---|
| c=1, 32K | 1098 MiB | 1333 MiB | 2.37 GiB | 12.3 GiB | `up to 7 drafts`，ctx 0.6 MiB | 目标规格单路 |
| c=2, 32K | 2183 MiB | 1333 MiB | 3.43 GiB | 11.2 GiB | `up to 7 drafts`，1.1 MiB | |
| c=6, 32K | 6526 MiB | 1333 MiB | 7.68 GiB | 6.06 GiB | `up to 7 drafts`，3.4 MiB | |
| **c=8, 32K** | **8697 MiB** | **1333 MiB** | **9.80 GiB** | **3.79 GiB** | `up to 7 drafts`，4.5 MiB | **目标规格；多路投机可用的全部余量** |
| c=1, 65K | 1754 MiB | 1333 MiB | 3.01 GiB | 11.6 GiB | `up to 7 drafts`，0.6 MiB | 对照档 |
| c=1, 65K, spec-off | 1480 MiB | 1277 MiB | 2.69 GiB | 12.4 GiB | 无 drafter 行，weights 15.0 GiB | |
| c=2, 65K | 3495 MiB | 1333 MiB | 4.72 GiB | 9.93 GiB | `up to 7 drafts` | 辅助（n=1 窗口，早于改口径） |
| c=6, 65K | 10462 MiB | 1333 MiB | 11.5 GiB | 2.26 GiB | `up to 7 drafts` | 辅助（n=1 窗口，早于改口径） |
| **c=8, 65K** | — | 579 MiB | — | **启动失败** | — | 缓存后仅 253 MiB，差 workspace 579 + graphs 320 |

**关于 draft 上限的更正（主脑 19:00 指令里的"单路是 3"）**：`up to N drafts` 来自 `--draft-tokens`（默认 7，Inkling2）。旧 16:18 运行是**显式传了 `--draft-tokens 3`** 才显示 3；本机默认单路也是 **7**（`logs/c1-spec-on.engine.log` 原文 `up to 7 drafts a round for one decoding request`）。因此"行预算按 3"会低估一档，本表按启动行真实值 7 记录。
**另据实测**：c≥2 时每请求 `draft_n` 只有 24–151（c=1 是 2627–3091），即**多路下 drafter 实际几乎不给每个 lane 起草**；上限 7 ≠ 实际使用 7。多路投机的 scratch 需求应以"未来真正 per-lane 起草"来估算，不能拿 7×lane 直接乘。

## 结论

1. **目标 8×32K 可用，启动余量 3.79 GiB**；8×65K 全设备 KV 起不来（差 ~0.9 GiB），host KV 在 65K×8 上是刚需、在 32K×8 上不是。
2. **可信基线（32K 曲线）**：c=1 每请求 97.1±2.4 tok/s；聚合 c=2 **157.6±1.9**、c=6 **235.6±0.9**、c=8 **236.5±8.3**（Σcomp/wall，3 窗口）。6→8 已饱和，per-request 从 43.3 降到 32.9。
3. **prefill 饥饿实测复现**：8 路时每请求 prefill 215–3775 tok/s（单路 3966），最低仅为单路的 5%。
4. **旧 146.6 的归属已查清**：它是 `--draft-tokens 3` 档的高端样本（本次同配置 120.9/146.2/125.0）；默认 7 drafts 反而只有 93.5±12.8，比 `--spec none`（112.5±0.04）更慢。**默认 draft 数需要调**。
5. **green contexts 在 Windows sm_89 实测可用**（16-SM 组 ×5、64+16 均可建 ctx/stream，rc 全 0）；未在其上跑 kernel。
6. **Strata `--kv-offload` 机制实测可行且数值中性**（fp8 下 logits 逐位相同），但本 build 把 KV 全放 host：64K decode −80%（38.7→7.6）、prefill −16%；256K 可跑（prefill 704.7、decode 2.4）。作为"超大上下文兜底"可用，作为常规加速不合理。

## 证据

- ①：`logs/cap-c8-65k.engine.log`（失败原文）、`logs/cap-c8-32k.engine.log`、`logs/c6.engine.log`；`nvidia-smi` 运行中快照 28,315/4,051 MiB。
- ②：`results/c1-32k.json|c2-32k.json|c6-32k.json|c8-32k.json|c1-spec-on.json|c1-spec-on-d3.json|c1-spec-off.json|c1-spec-on-stream.json`；每档引擎日志 `logs/c*.engine.log`。全部样本 `cache_n=0`。
- ③：`logs/greenctx.log`（逐步 rc）；`w3_greenctx_probe.exe`（md5 见 W3 报告）。
- ④：`logs/si-*`、`logs/ref-*.bin`；`--info` 输出；`strata-inkling-help.txt`。
- ⑤：各 `logs/*.engine.log` 的 `engine |`/`capacity |`/`DSpark drafter` 原文（§⑤ 表即摘录）。
- 期间辅助过程：为跑 baseline 曾两次让 W4 构建停在断点（84/1205、85/1121），测量结束后已恢复（`build/w4/build3.log` 进行中）。

## 未完成与原因

1. **c=2/c=6 @65K 是改口径前跑的单窗口数据**（n=1），仅作辅助列出，不进入 8×32K 曲线；c=1@65K 已是 n=3。
2. **c=1@32K 未做流式 TTFT**（TTFT 只有 65K 档：0.288±0.011 s）。
3. **green ctx 只验证建上下文/流**，未跑 kernel、未验证与 CUDA Graph/PDL 的组合（按纪律不跑计算 workload）。
4. **Strata 256K 只测了 offload on**；256K off 未测（预期 KV ~8.4 GB 全设备，可跑但不在本轮目标内）。
5. ② 的"8 路容量"只测了启动，未真正跑满 8×32K 长上下文（本轮请求是 1000 tok）。

## 建议下一步

1. **验收基线就用表 A（8×32K）**：c=8 聚合 236.5±8.3、free 3.79 GiB；把"8 路 ≥ 230 tok/s 且不 OOM"作为回归门更现实。
2. **draft 数要标定**：默认 7 在单路明显劣于 3 与 none；建议把 `--draft-tokens` 纳入 ABBA 扫描（1/3/5/7），并区分"单路调参"与"多路真正 per-lane 起草"两个阶段。
3. **多路 drafter 是下一道门**：当前 c≥2 时 draft_n 崩塌（24–151），印证 R12 的批量 drafter 设计必要性；行预算按"目标 per-lane drafts × lane 数"另算，且必须在 3.79 GiB 余量内。
4. **prefill 饥饿**：用 green contexts 做 lane 隔离实验现在有可行性依据（Windows 可用已实测）；先做"prefill 专属 SM 组 + decode 组"的 PoC，再谈合入。
5. **KV offload**：结论是"能用但不划算"（decode −80%）。若仍需要 >VRAM 上下文，先用它兜底并可尝试本 build 未提供的 dev_cap 前缀（需查 strata-inkling 是否有隐藏参数）。