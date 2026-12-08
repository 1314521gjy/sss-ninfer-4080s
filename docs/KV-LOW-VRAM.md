# 显存受限时的 KV 档位：`rk4v4`

> **口径：本文全部实测基于主线 GSQ-RCO-IQ3_S。** README 性能表的 403.6–407.0 tok/s 是
> UD-Q4_K_M 历史基线，不可与本文的 299.1/375.4 等数字混比。

`--kv-dtype rk4v4` 是本发行版内置的 4-bit KV 档：K 走 Hadamard 旋转 + G64 RMS 定标 + 对称 16 级
Lloyd-Max 4-bit，V 走 packed INT4（G32 absmax）。它不改变模型权重，也不需要重新量化；显存紧张时
只改这一个参数。

## 用法

```powershell
.\ninfer-serve.exe models\Qwen4-35B-A3B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer `
  --kv-dtype rk4v4 `
  --ngram-table models\Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer `
  --gdn-state-fp16 --prefill-cublas --prefill-chunk 4096 ...
```

用配置文件时，把 `kv-dtype = bf16` 改成 `kv-dtype = rk4v4` 即可。UD-Q4_K_M 的默认配方
（`configs/qwen4-35b-a3b-optimal.ini`）本来就是 `rk4v4`；IQ3_S 的默认配方是 `bf16`，只有显存
不够时才切到 `rk4v4`。

## 实测代价与收益

### 无投机（`--spec none`）

平台：RTX 4080 SUPER 32 GB（sm_89），Qwen4-35B-A3B GSQ-RCO-IQ3_S（16.98 GiB），带 n-gram table，
单请求，`--spec none`，131K 上下文容量，prompt 88,024 token，输出 32 token。

| KV 档 | 显存 | prefill | decode |
|---|---:|---:|---:|
| `bf16` | 28,870 MiB | 7,067.5 tok/s | 154.8 tok/s |
| `rk8v4` | 27,330 MiB（−5.3%） | 6,335.9 tok/s（−10.4%） | 156.1 tok/s（+0.8%） |
| **`rk4v4`** | **27,019 MiB（−6.4%，−1.85 GiB）** | **6,317.8 tok/s（−10.6%）** | **157.1 tok/s（+1.5%）** |

32K 上下文是同一比例：`rk4v4` prefill 约 −10.1%，decode +1.9%，显存 −543 MiB。掉速只在 prefill，
不随上下文恶化；decode 因为 KV 读带宽减半反而略快。显存节省随上下文线性增长，131K 省 1.85 GiB。

### 最佳速度配置（dflash2 K=7）

投机开启后 decode 重新对 KV 字节敏感。同一台机器、131K、标准 `text_code_review` prompt、输出
256 token，`--spec dflash2 --draft-tokens 7 --draft-min-p 0.7 --lm-head-draft` + 65K proposal overlay：

| KV 档 | bits/val | decode | vs bf16 | 空闲显存 |
|---|---:|---:|---:|---:|
| `bf16` | 16.0 | 299.1 tok/s | — | 29,899 MiB |
| `int8`（k8v8） | 8.25 | 334.5 tok/s | +11.8% | 28,721 MiB |
| **`rk4v4`** | **4.375** | **375.4 tok/s** | **+25.5%** | **27,955 MiB** |

这是第 2–5 轮均值（第 1 轮含冷启，散布约 ±1.5%）。也就是说，`rk4v4` 不只是省显存：在投机开启的
最佳速度配置下，它把本机 code prompt 的单流 decode 从约 300 推到约 375 tok/s。长上下文（64K/128K）
的 decode 受 drafter 接受率和输出内容影响，不随位宽单调，不能直接套用这个比例。

### 收益随上下文变化（IQ3_S 主线，8K LRU，dflash2 K=7）

| 档 | c1 8K | c8 8K | c8 32K | c8 131K |
|---|---:|---:|---:|---:|
| bf16 | **417.7** | **602** | 531 | OOM（预计） |
| int8 | 440.3 | 608 | 505 | 未测 |
| rk4v4 | 381.3 | 494 | **595** | 518 → 229（VRAM 32,222 MiB） |

结论：**8K 不要用 `rk4v4`**（SIMT 路径反而慢 9–18%）；**32K 以上 c8 才出现并发收益**；
131K 能解锁 bf16 放不下的 c8，但已贴近 32 GB 上限，第二波会明显掉速。

### KV 放主机内存：`--kv-resident`（Qwen4）

Qwen4 执行器自带 pinned-host KV tier，不需要新代码：

```powershell
.\ninfer-serve.exe models\Qwen4-35B-A3B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer `
  --kv-dtype rk4v4 --kv-resident 32768 --max-context 131072 --kv-capacity 131072 ...
```

实测（130,059-token prompt，IQ3_S）：

| 模式 | prefill | decode | VRAM | host KV |
|---|---:|---:|---:|---:|
| 全 VRAM | 4550.1 | **197.2** | 28,072 MiB | 0 |
| `--kv-resident 32768` | 4146.3 | 174.3（−11.6%） | 27,612 MiB | 700 MiB |

262K 容量下省 1.16 GiB、decode −5.3%。结论：**容量越大越划算，适合 c1/c2 长上下文**；
c8 的 QSA 选块读量约 55 GB/s，超过 PCIe 有效 15 GB/s，host tier 不适合高并发热路径。
`--kv-host-mib` 是 Qwen3.5 的 Linux-only 路径，Qwen4 用 `--kv-resident`。

> **KVMem 不是这套。** KVMem 在独立引擎 `inkling-kvmem-019`，只支持
> `Qwen3_5ForCausalLM`（`--kvmem-capabilities` 的 `model_architectures`），Qwen4 跑
> `--kvmem --plan-budget` 会被拒绝。IQ3_S 的 KV 进内存只用 `--kv-resident`。
> Qwen4 的 streaming / 磁盘会话 / 组合三形态与 2026-12-08 实测见 [KV-TIERS.md](KV-TIERS.md)
> （131K `--kv-resident 98304` decode 200.2 vs 全 VRAM 139.2；磁盘恢复 TTFT 32.2 s → 1.48 s）。

## 质量

同一 docs/code 语料（109,470 token，带 n-gram table）：

| 上下文 / stride | bf16 PPL | rk4v4 PPL | 差 |
|---|---:|---:|---:|
| 32K / 16K | 3.421329 | 3.426509 | +0.15% |
| 65K / 32K | 1.552167 | 1.552087 | −0.005% |

88K NIAH（needle 在 30% 和 70% 深度）：bf16 与 `rk4v4` 都是 2/2 命中。结论：在这个语料与检索测试上
几乎无损；但语料是本地 docs/code、NIAH 只有 1 个 needle，真实 agent 负载仍建议抽测。

## 为什么 prefill 会慢 10%

`sparse_attention` 的 tensor-core kernel 在 Ampere 档只放行 16-bit 存储；`rk4v4` 在 prefill 走
SIMT 解码路径，因此多出约 10% 的 prefill 时间。decode 的 KV 读取量减半，抵消了这部分开销，所以
decode 略快。若更看重 prefill、且显存够，用 `bf16`；要折中可用 `rk8v4`（同样约 −10% prefill，
只省 5.3% 显存，但 K 仍是 8-bit，质量更保守）。

## 和原版 SealKV 不是同一个格式

`rk4v4` 采用 SealKV / SAW-INT4 这一**路线**，不是论文原版 `seal4` 的位流：

| | 原版 seal4 | 本仓库 `rk4v4` |
|---|---|---|
| K | CPTC L=10 trellis 码本 + Viterbi | Hadamard 旋转 + G64 RMS + Lloyd-Max **标量** 4-bit |
| V | 码本/trellis 体系 | 不旋转 + G32 absmax INT4 |
| BMS | 可选组件 | 未启用 |
| attention | fused dequant-attention + sink/window | 现有 sparse attention，未改窗口 |

原版 `seal4` 的 CPTC trellis 作者自报 prefill 掉 5%（4K）→ 35.5%（224K）→ 44.7%（500K）；
本仓库的 `rk4v4` 只掉约 10% prefill，是同类的 4-bit 显存收益，但没有 trellis 的解码开销。
