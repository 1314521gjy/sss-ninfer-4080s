# sss-ninfer-4080s

单机低延迟推理引擎发行版：Windows x64、CUDA 13.3、GGUF / llama.cpp 血统，主目标模型为 **Qwen4-35B-A3B**。

> **当前主线：GSQ-RCO-IQ3_S（3.4 bit）**，配方见 `configs/qwen4-35b-a3b-iq3s-optimal.ini`（bf16 KV + ngram table）。
> 本页性能表的 403.6–407.0 tok/s 是 **UD-Q4_K_M 历史基线**，不可与 IQ3_S 混用；IQ3_S 的数字以
> [docs/KV-LOW-VRAM.md](docs/KV-LOW-VRAM.md) 和 `configs/qwen4-35b-a3b-iq3s-optimal.ini` 为准。

- 源码：本仓库（Apache-2.0，派生自 NInfer 上游）
- 二进制：见 [Releases](https://github.com/1314521gjy/sss-ninfer-4080s/releases)
- 默认参数：已固化为实测最优配方（DFlash2 K=7 + 65K proposal head）
- 实测平台：RTX 4080 SUPER 32 GB（sm_89），对照卡数据见 [docs/GPU-TUNING.md](docs/GPU-TUNING.md)

## 功能

- **API 兼容**：OpenAI Chat Completions、OpenAI Responses、Anthropic Messages；支持流式、工具调用、结构化输出。
- **投机解码**：DFlash2、MTP、DSpark、DSpine；DFlash2 在 Flash-Next 架构上支持 1–7 个 draft，默认 7。
- **proposal head**：draft 阶段走工件内置 proposal head；可选 65K 精简 head overlay，进一步缩小 draft/verify 的词表范围。
- **MoE 三级驻留**：路由专家可放在 GPU 显存、pinned host 内存或工件文件（`--expert-residency device|host|disk`），并支持持久 GPU 专家缓存与 CPU 参与计算。
- **KV 压缩**：bf16、fp8、int8、rk4v4、rk8v4、nvfp4、k8v4 等；显存受限时用 `--kv-dtype rk4v4`，用法与实测见 [docs/KV-LOW-VRAM.md](docs/KV-LOW-VRAM.md)；Qwen3.5 家族在 Linux 可把 KV 扩到主机内存。Qwen4 的 streaming / 磁盘会话 / 组合三形态见 [docs/KV-TIERS.md](docs/KV-TIERS.md)。
- **CUDA Graph**：decode / verify / draft 默认使用 CUDA Graph；host/disk 专家在 Windows 上可显式开启。
- **多卡**：`--devices` 层流水线，或 `--tensor-parallel` 张量并行（按卡带宽与空闲显存自动分配）。
- **多模型路由**：`--models-dir` 按目录加载 `.ninfer` 工件，按需换入换出。
- **视觉与媒体**：`--vision` 支持图片/视频，视觉塔可选择驻留显存、host 或 CPU。
- **Windows 适配**：`--wddm-evictable-budget` 按专用显存预算，避免 WDDM 共享内存导致的隐性换页。
- **模型挂载**：模型参数也可以是 Hugging Face 的 `OWNER/REPO[:FILE]`，首次拉取后缓存。

## 支持模型

仓库自带各家族的启动配置（`configs/`）与转换工具（`tools/convert/`）。模型权重不随仓库分发，需自行准备 `.ninfer` 工件。

| 家族 | 代表模型 | 参考配置 |
|---|---|---|
| Qwen4 | **Qwen4-35B-A3B**（本发行版主目标，DFlash2 + 65K head） | `configs/qwen4-35b-a3b-optimal.ini` |
| Qwen3.8 Flash-Next | Qwen3.8-Flash-Next（Q2_0，MTP/DFlash2 + n-gram 表） | `configs/qwen3.8-flash-next-*.ini` |
| Qwen3.8 | Qwen3.8-27B、IQ3_S、MXFP8、abliterated 等 | `configs/qwen3.8-27b-*.ini` |
| Qwen3.6 | Qwen3.6-35B-A3B NVFP4 | `configs/qwen3.6-35b-a3b-nvfp4.ini` |
| Bonsai | Ternary Bonsai 2 / 2.5 27B | `configs/bonsai2*.ini`、`configs/looped-bonsai2.5-27b-mtp.ini` |
| Inkling 2 | Inkling-2-Mini（UD-IQ4_XS，含视觉塔） | `configs/inkling2-mini*.ini` |
| Gemma 4 | Gemma 4 26B-A4B、31B（QAT Q4_0 + MTP + 视觉） | `configs/gemma4-*.ini` |
| DeepSeek-V4.1 | DeepSeek-V4.1-Flash（IQ1_M / IQ2_XXS，host/disk 专家） | `configs/deepseek-v4.1-flash-*.ini` |
| Edge0 | Edge0-120B、145B（q3k / NVFP4） | `configs/edge0-*.ini` |
| Flint | Flint UD-Q4_K_XL | `configs/flint-*.ini` |

说明：能否运行取决于工件格式、量化类型与显存容量；上表只列仓库内已有配置或转换路径的家族。Qwen4-35B-A3B 的转换与 DFlash2 挂载见 [docs/USAGE.md](docs/USAGE.md)。

## 性能（本机实测，UD-Q4_K_M 历史基线）

> 本节是 **UD-Q4_K_M** 的冻结基线，**不是 IQ3_S 主线**。IQ3_S 的 prefill/decode 与 KV 档位见
> `configs/qwen4-35b-a3b-iq3s-optimal.ini` 和 [docs/KV-LOW-VRAM.md](docs/KV-LOW-VRAM.md)。

条件：Qwen4-35B-A3B UD-Q4_K_M + DFlash2 drafter + 65K proposal head，单请求，greedy，输出 1000 token，上下文 8192，RTX 4080 SUPER 32 GB。

| 场景 | 配置 | 速度 |
|---|---|---|
| 代码生成 | DFlash2 K=7，min-p 0.7 | **403.6–407.0 tok/s**（接受率 60.0%） |
| 代码生成对照 | DFlash2 K=6 | 386.5–387.1 tok/s（接受率 63.8%） |
| Agent / 工具调用 | DFlash2 K=7 | 348.6–350.8 tok/s（接受率 47.0%） |
| 高可预测内容（数字、表格） | K=6，min-p 0.7 | 454.9 tok/s（接受率 87.3%） |
| prefill（约 5002 token prompt） | `--prefill-cublas --prefill-chunk 4096` | 5963 tok/s |
| 小显存模式（专家 host + 6 GiB 缓存） | `--expert-residency host --expert-cache-mib 6144` | 108.2 tok/s（8 次均值） |

绝对速度会随 GPU 时钟、温度和后台进程漂移；比较配置时必须同会话 A/B，并同时看输出 sha 与接受率，不能拿跨时段单点绝对值对比。

## 快速开始

1. 安装 CUDA 13.3 运行时与 cuBLAS（Release 包不附带 CUDA DLL），确认 `cublas64_13.dll`、`cublasLt64_13.dll` 在 `PATH` 中。
2. 从 [Releases](https://github.com/1314521gjy/sss-ninfer-4080s/releases) 下载：
   - `ninfer-win-x64-cuda13.zip`（服务端、CLI、FFmpeg 运行库）
   - `Qwen4-35B-A3B-proposal-65k.ninfer`（可选，放到解压目录的 `overlays\` 下）
3. 准备模型工件（权重需自行转换，仓库不含权重），例如：
   `models\Qwen4-35B-A3B-UD-Q4_K_M-dflash2.ninfer`
4. 启动（默认即最优配方）：

```powershell
.\start-qwen4.ps1 -Model D:\models\Qwen4-35B-A3B-UD-Q4_K_M-dflash2.ninfer
```

5. 调用：

```powershell
curl.exe http://127.0.0.1:8080/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"用一句话解释 CUDA Graph"}],"max_tokens":256}'
```

启动脚本会自动识别 `overlays\Qwen4-35B-A3B-proposal-65k.ninfer`；不存在则退回工件内置 proposal head。完整参数、API 示例与转换步骤见 [docs/USAGE.md](docs/USAGE.md)。

## 默认最优参数

| 参数 | 值 |
|---|---|
| `--spec` | `dflash2` |
| `--draft-tokens` | `7` |
| `--draft-min-p` | `0.7` |
| `--lm-head-draft` | 开 |
| `--artifact-overlay` | `overlays/Qwen4-35B-A3B-proposal-65k.ninfer` |
| `--kv-dtype` | `rk4v4` |
| `--gdn-state-fp16` | 开 |
| `--prefill-cublas` | 开 |
| `--prefill-chunk` | `4096` |
| `--max-context` / `--kv-capacity` | `8192` |
| `--max-concurrency` | `1` |

不同显存的替换方案见 [docs/GPU-TUNING.md](docs/GPU-TUNING.md)，逐项参数说明见 [docs/PARAMETERS.md](docs/PARAMETERS.md)。

### GSQ-RCO-IQ3_S 工件的实测基线（2026-12-07）

上表是 UD-Q4_K_M 的配方。**GSQ-RCO-IQ3_S（3.4 bit）是另一个量化，配方不可互换**，其最优配置见 `configs/qwen4-35b-a3b-iq3s-optimal.ini`，两处差异：

- **`--kv-dtype bf16`**（而非 `rk4v4`）：同会话实测 prefill c1 5486 → **5855 tok/s（+4.3%~+9.1%）**，decode c2/c4/c8 ±1.1%（漂移内），显存 +0.13~0.28 GiB。机制是 `sparse_attention` 的 tensor-core kernel 在 Ampere 档只放行 16-bit 存储，rk4v4 只能跑 SIMT。**该对比只在 IQ3_S 上测过，UD-Q4_K_M 上未做同会话 A/B**，所以上表仍保留 `rk4v4`。
- **需要 `--ngram-table`**：IQ3_S 工件的 PLE 表经 `ple_inject` 注入每一层，占模型参数 39%，不是可选的加速器。

显存受限时把 `--kv-dtype` 切回 `rk4v4`：131K 上下文实测省 1.85 GiB，prefill 约 −10.6%，PPL +0.15%，
88K NIAH 2/2。无投机时 decode 约 +1.5%；**最佳速度配置（dflash2 K=7）下 code prompt 从 299.1 提到
375.4 tok/s（+25.5%）**。它不是原版 SealKV 的 `seal4` 位流，而是同类的旋转 4-bit KV；完整用法、数据
与边界见 [docs/KV-LOW-VRAM.md](docs/KV-LOW-VRAM.md)。

聚合吞吐（greedy，`temperature=0`，cache_n=0，code 语料，3×1000 token）：

| 档 | decode tok/s | prefill tok/s |
|---|---:|---:|
| c1 | 420 – 463（历史） | **5854.97** |
| c2 | **421.70** | 5393.76（rk4v4 口径） |
| c4 | 430.60（rk4v4 口径） | 5410.21（rk4v4 口径） |
| c8 | **561.46** | — |

约束：**不要设 `NINFER_ROUND_COLUMNS`**（默认 8 在 c2–c8 全部最优）；**prose 不要超过 c4**（c8 276.24 低于 c4 326.54）；**c3 是坏档**（375.71 低于 c2）。

## 目录

```
apps/            服务端与命令行入口
src/             引擎、模型实现与 CUDA 算子
include/         公共头文件
configs/         各模型启动配置（含 Qwen4 最优配方）
docs/            上游引擎文档 + 本发行版使用/参数/调优指南
scripts/         转换、挂载、基准脚本
tools/           转换器与工件工具
start-qwen4.ps1  Qwen4-35B-A3B 默认最优启动脚本
```

## 许可证与归属

- 本仓库以 Apache License 2.0 分发，见 [LICENSE](LICENSE)。
- 引擎派生自 NInfer 上游（`iamwavecut/ninfer-all`），原始版权头保留；第三方组件与许可证见 [NOTICE](NOTICE)。
- 模型权重、tokenizer 与预编译二进制不进入 Git 历史；二进制仅通过 Releases 分发。
- Release 中的 65K proposal head overlay 是 Qwen4-35B-A3B 输出头的行子集，仅用于复现本发行版的最优配置；其使用与再分发受基础模型许可证约束。
