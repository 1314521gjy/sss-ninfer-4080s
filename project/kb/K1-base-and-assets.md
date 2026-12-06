# K1・项目底座与本机资产台账

> 证据等级：文件头解析 + 命令输出（2026-11-24，R1 只读侦查）；未重跑模型。
> 来源：`E:/推理引擎/docs/inkling-engine/reports/R1-recon.md` §A、`HANDOFF.md`。

## 底座决定（长期有效）

- **底座 = `iamwavecut/ninfer-all` @ `603a99ca`，release `2026-11-24.1`，Apache-2.0。**
  - 理由：唯一完整支持 Inkling-2-Mini + DSpark 的 NInfer 线；已有 1–8 路连续批处理、OpenAI/Anthropic API、vision、Windows CUDA 12.9 sm89 构建。
- **Maya `v1.1.77`（MIT）仅作参考，不做底座。** 它是强单请求引擎，文档把 "several requests at once" 放在 Next；直接拿它做底座等于重写并行、服务协议与模型装载层。
- 原版 NInfer（无 Inkling/DSpark 路径）与 ninfer-3090/V100 fork（硬件专属）均不选。
- 上游状态（2026-11-24 GitHub API 核对）：
  - ninfer-all：master HEAD = `603a99ca`（2026-11-24 00:43Z）＝pin；最新 release `2026-11-24.1`（01:22Z）＝pin；**无更新版本**。
  - Maya：tags 最新 `v1.1.77`（commit `cfc825fb`，release 2026-11-24 07:57Z），main 头 = v1.1.77；**无更高版本**。

## 本机资产（绝对路径 + 字节数 + mtime）

| 资产 | 绝对路径 | 字节数 | mtime |
|---|---|---:|---|
| NInfer 模型（IQ4_XS, v3） | `E:/infer-build/dl/inkling2-mini-recovery/04-ninfer-v3-ud-iq4-xs/Inkling-2-Mini-UD-IQ4_XS-ninfer-v3.ninfer` | 16,595,277,824 | 2026-11-24 15:19 |
| 转换清单 | 同目录 `...ninfer.conversion.json` | 429,692 | 2026-11-24 14:13 |
| Strata 模型 SQ-20 | `E:/infer-build/dl/inkling2-mini-recovery/02-strata-sq20/Inkling-2-Mini-SQ-20.strata` | 19,346,685,952 | 2026-11-24 15:21 |
| Strata vision | 同目录 `Inkling-2-Mini-Vision.strata` | 636,526,592 | 2026-11-24 15:22 |
| HF tokenizer（全量） | `.../02-strata-sq20/tokenizer.json` | 26,178,678 | 2026-11-24 14:14 |
| NInfer tokenizer 导出 | `E:/infer-build/run/inkling-20261124/tokenizer/`（vocab.json / merges.txt / token_type.json / chat_template.jinja / 指针式 tokenizer.json） | — | 2026-11-24 15:38 |
| 预编译引擎包 | `E:/infer-build/engines/ninfer-all-2026-11-24.1/ninfer-windows-x64-cuda12.9-sm70-75-80-86-89-603a99caeeb7/`（`ninfer-serve.exe` 243,712 + `backends/cuda12/` 的 runtime/kernels DLL） | — | 2026-11-24 09:01 |
| Strata Inkling 参考引擎 | `E:/infer-build/fork-4080s-0166/build/src/inkling2/strata-inkling.exe` | 8,657,920 | 2026-11-23 15:23 |
| 交接包（源码/研究/基准） | `E:/infer-build/handoff/inkling-engine-handoff-20261124/` | — | 2026-11-24 16:47 |
| 原始基准运行目录 | `E:/infer-build/run/inkling-20261124/`（含 logs/JSON/tokenizer） | — | 2026-11-24 15:38–16:33 |

## 完整性校验方法与结果

- `.ninfer` v3 头部（Python 只读解析，不加载模型）：
  - magic `NINFER`、版本 3、头 JSON 282,592 B、`files[0].payload_bytes = 16,594,995,200`；
  - `max(object.offset + object.bytes) = 16,594,995,200`；
  - `32 + 282,592 + 16,594,995,200 = 16,595,277,824` **与实际文件大小完全相等** ⇒ 无截断、无半包、头部不越界。
  - 对象构成：1180 tensor + 5 resource；布局 `contiguous_le_v1` / `gguf_blocks_v1`。
- `conversion.json` sha256 = `b3c66715…`，与同目录 `SHA256SUMS` 记录一致。
- 主模型目录无 `.aria2`/`.part`/`.tmp`；唯一残留是 `_speedtest/vision-test.strata.aria2`（重复测试拷贝约 607 MiB，未动）。
- **未做** 16.6 GB 全量 sha256（避免大读放大）；发布/定版前补一次并与 `SHA256SUMS`（`d9698694…`）核对。

## 禁令与陷阱

- **禁止重新下载模型**；权重与预编译引擎不在交接包内，一律使用上表现有资产。
- 源码树有两份（`E:/infer-build/sources/ninfer-all-603a99ca-src/` 与 `handoff/.../sources/ninfer-all-603a99ca/`），各 3442 文件，抽查 `src/core/decode_graph.cpp` 逐字节一致。
- 引擎包是 **shared-runtime-v1**：exe 必须与 `backends/cuda12/` 的 `ninfer-runtime.dll`（264.9 MB）和 `ninfer_kernels.dll`（456.4 MB）同目录使用，不能只拷 exe。
- `strata-inkling.exe` 存在，但本机未找到其运行日志（`fork-4080s-0166/run/` 日志均为 Qwen3.8 Flash-Next），其 Inkling 运行能力**未验证**。