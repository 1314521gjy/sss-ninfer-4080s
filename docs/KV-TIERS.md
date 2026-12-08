# Qwen4 KV 三形态：streaming / kvmem / combined

2026-12-08 实测于 RTX 4080 SUPER 32 GB、Qwen4-35B-A3B GSQ-RCO-IQ3_S（rk4v4）、
`long_niah_128k.json`（130,059 token）、c1、DFlash2 K=7。引擎构建 `untagged+e4ba5beec-dirty`
（12-07，nvcc 13.3.33，sm_89）。原始日志与 JSON 在
`e:\推理引擎优化\docs\research\kv-tier-seal-20261208\results-m0\`。

> **口径警告（2026-12-08 下午复测）**：用户说的“之前都是四百左右”是 **8K 场景**，正确：
> IQ3_S、bf16、8K、LRU prompt（52 token）、1000 token、DFlash2 K=7 实测
> **401.5 / 404.3 / 377.5 tok/s**，与历史 403.6–407.0 一致；这条全 VRAM 路径本轮没有改。
> 下面 131K/262K/NIAH 的数字是**长上下文场景**，不能与 8K 的 400 直接比。
> 历史 375.4 是 PowerShell 发送的 prompt，返回 mojibake（`# C++ å½æ°åæ...`），prompt 很可能
> 也被同样的编码破坏；且是第 2–5 轮均值、256 token 输出。用 Python 正确 UTF-8 重发同一
> `text_code_review.json`：全 VRAM 第 2–5 轮均值 **315.7 tok/s**（输出 136 token），
> `--kv-resident 98304` **274.1**。短 prompt 下 streaming 反而慢 13%。
> NIAH 128K 稳态：全 VRAM **175.4**，98304 **191.7（+9.3%）**——streaming 只在长上下文划算。
> 短任务请用 `configs/qwen4-35b-a3b-iq3s-optimal.ini`（全 VRAM）。

> 口径：这组数字是同一构建、同一轮 CPU 有编译负载时跑的；绝对值会漂，**同一张表内的相对关系**
> 才是指标。历史 UD-Q4_K_M 的 403–407 tok/s 不适用，勿混比。

## 1. 三种形态

| 形态 | 配置 | 作用 |
|---|---|---|
| streaming | `configs/qwen4-35b-a3b-iq3s-streaming.ini` | 只开 L0 设备块池 + L1 pinned host，无磁盘、无会话 |
| kvmem | `configs/qwen4-35b-a3b-iq3s-kvmem.ini` | 只开 context-cache 的 host/disk 会话层，整序列镜像可跨重启恢复 |
| combined | `configs/qwen4-35b-a3b-iq3s-combined.ini` | streaming + kvmem，生产推荐 |

三者互不替代：streaming 管热 decode；kvmem 管换会话/冷启动；combined 同时要。

## 2. streaming：131K 槽位扫描

`--kv-dtype rk4v4 --kv-resident N --max-context 131072`，输出 64 token：

| `--kv-resident` | 设备 KV 块 | decode tok/s | prefill tok/s | 空闲显存 MiB |
|---:|---:|---:|---:|---:|
| 0（全 VRAM） | 全量 | 139.2 | 3,583 | 26,300 |
| 32,768 | 175 MiB | 155.5 | 3,580 | 25,835 |
| 49,152 | 262 MiB | 182.9 | 3,641 | 25,931 |
| 65,536 | 350 MiB | 183.9 | 3,786 | 26,015 |
| 81,920 | 438 MiB | 197.0 | 4,032 | 26,092 |
| **98,304** | 525 MiB | **200.2** | 4,024 | 26,174 |

结论：**不是越小越慢的单调反向**。在这个构建上，75% 位置驻留比全 VRAM 快 43.8%，
比 32,768 快 28.7%。合理解释是 streamed pool 更小、更连续，QSA 每 query 读的 512 块
更容易命中 L2；不是 PCIe 带宽问题（全 miss 也只需约 7 GB/s）。

配方：131K 优先 `--kv-resident 98304`；显存紧再按 81920 → 65536 → 49152 → 32768 降。
c8 不要用 host tier：QSA 选块读量约 55 GB/s（rk4v4），超过 PCIe。

262K 容量（同一 130,059-token prompt）另测：

| `--kv-resident` | 设备 KV | decode tok/s | 空闲显存 MiB |
|---:|---:|---:|---:|
| 65,536 | 350 MiB | 190.9 | 26,699 |
| **131,072** | 700 MiB | **194.8** | 27,063 |
| 196,608 | 1,050 MiB | 162.0 | 27,402 |

262K 下 50% 驻留最好，75% 反而掉速。统一规则：**让空闲显存保持在约 5.3–5.7 GiB**，
不要机械按 context 的固定比例设 resident。

## 3. kvmem：会话冷层

`--disk-kv-path DIR --disk-kv-gib 8 --host-kv-mib 2048 --host-state-slots 1`。
第一次长 prompt 完成后 `POST /shutdown` 干净停机，`ContextImageStore::spill_to_disk()`
把整序列镜像（paged KV + pooled keys + ssm/conv + MTP）写入磁盘；重启后
`--disk-kv-restore` 扫描并水合。

| 用例 | cache 命中 | TTFT | 总耗时 | 停机写盘 |
|---|---:|---:|---:|---:|
| 写入 | 0 | 31.8 s | 32.0 s | 2 images, 1,851.7 MiB |
| 恢复 | **130,052 / 130,059（100%）** | **1.48 s** | **1.87 s** | 1 image, 925.9 MiB |
| 对照（空盘） | 0 | 32.2 s | 32.5 s | 2 images, 1,851.7 MiB |

**TTFT 约 21.7×**，恢复后只 prefill 7 token。`--host-kv-mib` 必须至少能放下一张镜像
（131K rk4v4 约 0.9 GiB），否则镜像进不了 host 页，也就不会写盘。

262K 容量（`--kv-resident 131072`）：恢复 TTFT 4.0 s vs 对照 26.9 s（约 6.7×），
cache 100%，贪心输出与全量 prefill 完全一致。恢复后的首段 decode 会低一截
（131K：154 vs 183；262K：97 vs 244），是设备块池/时钟预热，不是正确性问题。

## 4. combined：streaming + kvmem

`--kv-resident 98304` + 同一磁盘配置：

| 用例 | cache 命中 | TTFT | 总耗时 |
|---|---:|---:|---:|
| 写入 | 0 | 32.4 s | 32.6 s |
| 恢复 | **130,052 / 130,059（100%）** | **1.65 s** | **2.02 s** |
| 对照（空盘） | 0 | 32.9 s | 33.2 s |

恢复后首段 decode 约 143 tok/s，对照（刚 prefill 完、池子热）约 230 tok/s；
这是恢复后设备块池为空、需要重新 resolve 的正常现象。要抹平它，可在恢复后做一次
短 warmup，或把 `--kv-resident` 再调大；不要为此回退到全 VRAM。

## 5. 为什么不做 mean-K 选块

Qwen4 的 QSA indexer 本身就是 mean-pooled 检索：每个 4-token block 的 raw key 取均值，
经 groupnorm + RoPE 得到 pooled key，query 与它点积（`include/ninfer/ops/qsa_indexer.h:19-23`）。
KVMem 的 mean-K 是这个结构的低配特例（无 learned norm/projection）。在 Qwen4 上单独实现
mean-K 只会更差，所以 `kvmem` 形态保留的是它的**会话/冷层生命周期**，选块仍用 QSA。

## 6. 本机磁盘边界

`train/kv-bms/nvme_iops_bench.py`，无缓冲 overlapped 随机读：

| 块 | depth 128 | depth 512 |
|---|---:|---:|
| 4 KiB | 97k IOPS / 0.38 GB/s | 98k IOPS / 0.38 GB/s |
| 64 KiB | 4.1 GB/s | 4.6 GB/s |
| 128 KiB | 5.1 GB/s | 5.9 GB/s |

4 KiB 每 token 换页不可行（Qwen4 每 token 5120 个 QSA block，c1 40 tok/s 就要约 20 万 IOPS）。
冷层必须按 64-token/128 KiB 批量水合；1M int8 KV 约 10.3 GiB，按 5.1 GB/s 约 2 s。

## 7. 档位选择（按实际场景）

| 场景 | 推荐配置 | 关键理由 |
|---|---|---|
| 短上下文 ≤8K，c1/c8 | `qwen4-35b-a3b-iq3s-optimal.ini`，全 VRAM，bf16 | 8K 下 rk4v4 反而慢 9–18%；streaming 无容量压力，短 prompt 实测 −13% |
| 32K c8 | 全 VRAM + `--kv-dtype rk4v4` | c8 32K：rk4v4 595 vs bf16 531；host/SSD 在 c8 不可行 |
| 131K c1/c2，单会话长上下文 | `qwen4-35b-a3b-iq3s-streaming.ini`（rk4v4 + `--kv-resident 98304`） | NIAH 128K 稳态 191.7 vs 全 VRAM 175.4（+9.3%），省约 0.9 GiB |
| 131K/262K，多会话/换会话/冷启动 | `qwen4-35b-a3b-iq3s-kvmem.ini` 或 `combined.ini` | TTFT 32.2 s → 1.48 s（131K）、26.9 s → 4.0 s（262K），输出一致 |
| 262K c1 | 全 VRAM 或 combined + `--kv-resident 131072` | 194.8 vs 历史全 VRAM 202.4，省 1.16 GiB；196608 掉到 162 |
| 1M | 未验证；需 rk4v4 + host/SSD | 1M bf16 约 20 GiB、int8 约 10.3 GiB；本机未实跑 |
| 质量优先 | 全 VRAM + bf16 | rk4v4 PPL +0.15%（32K 语料）、NIAH 2/2，但 prefill −10% |
| 显存紧、短上下文 | 全 VRAM + rk4v4 | 省 1.85 GiB（131K），但 8K decode 变慢 |

操作注意：

1. `--kv-resident` 是**按 max-context 预分配**，不感知单次请求的实际 prompt 长度。混合短/长
   请求的服务建议开两个实例/端口：短请求走全 VRAM，长请求走 streaming/combined；或者按
   业务把长上下文请求路由到单独端口。
2. 磁盘冷层只在**干净停机**时 `spill_to_disk`：`POST /shutdown`（需 `--admin-token`）或
   Ctrl+Break；直接 kill 不会写最后一张镜像。
3. 恢复后首段 decode 有预热差（131K 154 vs 183；262K 97 vs 244），延迟敏感时先跑一次短
   warmup，不要用首段数字判断方案。
4. c8 一律全 VRAM + 4-bit；host/SSD 只服务 c1/c2 长上下文和会话水合。

## 8. 硬件下限：Qwen4-35B-A3B 在 8 GB 上跑 1M

只讨论 Qwen4 主线，不混其他模型。Qwen4 支持 `--expert-residency host|disk`，专家可以进
pinned host/工件文件；第一次探测带了 `--vision`，把视觉塔（约 0.83 GiB 权重 + 0.89 GiB
workspace）算进了 GPU。关掉视觉、`--prefill-chunk 128`、`--expert-cache-mib 0`、
`--expert-residency host`、`--max-context 1048576`、`--kv-resident 98304`：

| 配置 | 非专家权重 | 1M state | workspace | 设备 KV | 实测 GPU |
|---|---:|---:|---:|---:|---:|
| 带 vision，chunk 1024 | 4.21 GiB | 1.89 GiB | 5.45 GiB | 0.53 GiB | 13.9 GiB |
| 带 vision，chunk 128 | 4.21 GiB | 1.89 GiB | 2.30 GiB | 0.53 GiB | 10.28 GiB |
| **无 vision，chunk 128** | **3.38 GiB** | 1.89 GiB | 1.41 GiB | 0.53 GiB | **8.62 GiB**（含桌面/驱动 ~1.2 GiB） |

引擎自身分配约 **7.31 GiB**；8 GB 卡在无头/最小桌面时**可能**放下，普通 Windows 桌面
会贴边甚至 OOM。`--prefill-chunk` 最小 128，workspace 1.41 GiB 已是下限。

速度：host 专家 + chunk 128 的 1M 预填约 **68 分钟**（245 tok/s），130K decode 约
**40 tok/s**；质量未验证（QSA 每层只读 2048 token）。所以 8 GB 只能算“也许能跑起来”，
不是“不错的速度”。12 GB 更稳，16 GB 才有余量。

- 8 GB 必须关 vision（或 `--vision-residency cpu/overlay`）、chunk 128、host experts、
  expert cache 0、rk4v4 + host KV；先用真实 8 GB 卡验证能否启动。
- 要“不错的速度”，换 4B–8B 级、原生 1M 的小模型。
- KV 分层已解决 1M KV（host 5.6 GiB + 设备 525 MiB），8 GB 的瓶颈变成权重/state/workspace。

## 9. 小卡档：8/12/16 GB 实测（2026-12-08）

条件：IQ3_S、rk4v4、DFlash2 K=7、host experts、`--expert-cpu-threads 6`、
`--no-prefix-reuse`、无 vision；LRU 52-token prompt、输出 256；整卡 `nvidia-smi`
（含约 1.15 GiB 桌面）。

| 卡 | ctx | chunk | cache MiB | 整卡 MiB | decode tok/s | 配置 |
|---:|---:|---:|---:|---:|---:|---|
| 8 GB | 32K | 128 | 1,024 | 7,265 | **100.4** | `qwen4-35b-a3b-8gb.ini` |
| 8 GB | 16K | 128 | 1,536 | 7,708 | 101.2 | 8gb 改 ctx/cache |
| 8 GB | 8K | 128 | 1,792 | 7,866 | 115.0 | 8gb 改 ctx/cache |
| 12 GB | 32K | 128 | 4,096 | 10,359 | 226.8 | `qwen4-35b-a3b-12gb.ini` |
| 12 GB | 32K | 128 | 5,120 | 11,352 | **263.0** | 12gb 改 cache5120 |
| 16 GB | 32K | 128 | 7,168 | 13,408 | 344.1 | 16gb 改 cache7168 |
| 16 GB | 32K | 128 | 8,192 | 14,394 | **366.2** | `qwen4-35b-a3b-16gb.ini` |
| 8 GB | **1M** | 128 | 0 | **6,602** | 33.8（短 prompt） | `qwen4-35b-a3b-8gb-1m.ini` |

结论：

1. **8 GB 可以 32K + 100 tok/s**，关键是 `chunk 128`（比 512 省约 1.4 GiB workspace）
   和 host experts + 1 GiB 专家缓存。
2. 8K 可到 115 tok/s（cache1792，余量约 326 MiB，真机桌面高时降 cache）。
3. 12 GB 可到 226–263 tok/s；16 GB 目标 300+。
4. 1M 容量模式已经能在 8 GB 启动：ctx1M / chunk128 / `--kv-resident 32768` /
   expert-cache 0 / 无 spec / embedding host = **6,602 MiB**，短 prompt decode 33.8 tok/s，
   prefill 101.6 tok/s（1M 全量预填约 165 min）。它是容量模式，不是快档。
5. 小卡配方全部显式开关；8K device 全 VRAM 的 ~400 tok/s 默认不受影响。
