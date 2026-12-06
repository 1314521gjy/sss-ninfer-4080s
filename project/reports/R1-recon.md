STATUS: DONE

# R1 补充侦查报告

任务：A 资产/开工可行性 · B sm89 CUDA Graph · C DSpark 多路 · D 量化层/Maya 算子面 · E host KV · F 口径/上游

## 结论

1. **A 开工可行**：资产齐全且自洽——`.ninfer` 16.6 GB 头部声明的 offset/size 与文件大小逐字节吻合；预编译 `ninfer-serve.exe` 有成功运行日志（单路 146.6 tok/s、DSpark 57.8%）；tokenizer 导出目录在。Phase 0 基线可直接复现，**不需要重新下载**。编译侧缺 vcpkg 与 VS2022/MSVC14.44，但有本地已验证配方（CUDA 13.3 + VS18 + `-DNINFER_BUILD_MEDIA=OFF`）可绕开；CUDA 12.9 未安装。
2. **B 结论修正 HANDOFF**：sm89 **已经在用 CUDA Graph**（decode/verify/DSpark 三张图，启动日志 `CUDA graphs ready`）。sm90+ 专属的是 PDL；真正缺的是 kernel 融合/launch 数削减（Phase 2），不是图捕获（Phase 1）。Windows + host/disk 专家时图会被关闭。
3. **C 是策略不是结构**：DSpark 多路关闭有两道门——auto 启用要求 `max_concurrency==1`（engine.cpp:200-203）；显式 `--spec dspark` 时调度器仍要求 `decoding==1`（inkling2_core.cpp:2357）。executor 已支持多序列 draft 与异构宽度 verify，但 verify 行数上限 8（`kMaxVectorColumns`）→ 3 drafts 下最多 2 lane；per-lane 异构需改调度策略。
4. **D 量化面**：20/24 层 MoE 是 NVFP4；尾部 4 层为 Q5_K/Q4_K/IQ4_XS + Q5_0/IQ4_NL。Maya 三个 kernel 都**必须按 NInfer layout 改写**；其 `decode_value` 不支持 Q5_0/Q4_K/IQ4_NL（返回 0）→ 这 4 层**不可移植**。NInfer 已有 NVFP4 专家 matrix 核与 tensor-core attention，Phase 2 属微架构优化而非新能力。
5. **E host KV**：Inkling2 **没有 live host KV**，只有 VRAM KV + 前缀/上下文 host 镜像；`HostKVArena`/`DiskKvBridge` 仅服务 Qwen3.5。65K 单路 KV 仅 GB 级，Phase 4 对当前主场景无收益。
6. **F 口径**：HANDOFF 数字混合了“引擎自报”与“客户端墙钟”，且 warm-up 不对称、单路/多路 DSpark 状态不同；单样本方差约 ±7%。上游无更新版本（ninfer-all master=pin；Maya 最新 v1.1.77）。

## 证据

- 详见下方 A–F 各节，每条结论均带 `file:line` 或命令输出。
- 关键实证：`.ninfer` 头解析（magic `NINFER` v3、`max(offset+bytes)=payload=16,594,995,200`、`32+282,592+payload=16,595,277,824=文件大小`）；`ninfer-single.err.log`（`CUDA graphs ready 257 ms`、DSpark 564/976、`cache 0`）；`ninfer-c8.err.log`（8 sequences、无 DSpark 行、weights 15.0 GiB）；`bench-ninfer-2-6-8.json`（`draft_n=0`）；源码行号见 A–F。
- 上游：GitHub REST API 查询（`/commits`、`/releases`、`/compare/master...dev/qwen4-dense`、`/pulls`），未 clone、未下载 tarball。

## 未完成与原因

- 未启动引擎/未加载 GPU（只读侦查铁律）：因此“图实际 replay、per-lane DSpark 实测、host KV 收益”均为**代码+日志推断**，需 Worker 实测确认。
- 未做 16.6 GB 全量 sha256（避免大读放大；头部自洽 + conversion.json 已校 sha，建议定版前补一次）。
- `strata-inkling.exe` 存在但本机无其运行日志（该目录日志均为 Qwen3.8 Flash-Next），未验证其 Inkling 运行。
- Maya 侧只读关键 kernel/文档，未做全文件语法级审计；上游只查 master/主要分支与 open PR，未逐条审阅全部 PR。

## 建议下一步

1. **Phase 0**：用预编译引擎复现基线（每 level 先 1 次 warm-up、n≥3、同时记录引擎 timings 与墙钟、记录 `cache_n`/`reused`）；补 16.6 GB sha256。
2. **Phase 1 改判**：不要重造整段 graph；先做 warm_up 预捕获补齐与 sampling 入图试算；PDL 在 Ada 无解，不做。
3. **Phase 2 重估**：先测 NInfer 现有 NVFP4 专家（vector/matrix）在 b=1 的上限，再决定是否移植 Maya 的 A16 tensor-core 路线；先立 exactness 门（greedy sha）。
4. **Phase 5**：先做 2-lane DSpark 原型（`round_drafts` 改“候选数”+ `drafting` 限 1 条），ABBA 看净 wall；8 lane 需先解决 verify 8 行上限。
5. **Phase 4**：先做 256K 长上下文只读 ROI，再决定是否移植；可参考 Maya open PR #1208 的 INT8 streaming KV 方向（不在 v1.1.77）。
6. **编译环境**：安装 vcpkg 或采用 `-DNINFER_BUILD_MEDIA=OFF` 本地配方；在 603a99ca 上验证 CUDA 13.3 + VS18 组合，必要时补 VS2022 14.44/CUDA 12.9。

---

## A. 本机资产与开工可行性

### A-1 资产清单（绝对路径 + 字节数 + 修改时间）

| 资产 | 绝对路径 | 字节数 | mtime |
|---|---|---:|---|
| NInfer 模型（IQ4_XS, v3） | `E:/infer-build/dl/inkling2-mini-recovery/04-ninfer-v3-ud-iq4-xs/Inkling-2-Mini-UD-IQ4_XS-ninfer-v3.ninfer` | 16,595,277,824 | 2026-11-24 15:19:03 |
| 转换清单 | `E:/infer-build/dl/inkling2-mini-recovery/04-ninfer-v3-ud-iq4-xs/Inkling-2-Mini-UD-IQ4_XS-ninfer-v3.ninfer.conversion.json` | 429,692 | 2026-11-24 14:13:56 |
| Strata 模型（SQ-20） | `E:/infer-build/dl/inkling2-mini-recovery/02-strata-sq20/Inkling-2-Mini-SQ-20.strata` | 19,346,685,952 | 2026-11-24 15:21:18 |
| Strata vision | `E:/infer-build/dl/inkling2-mini-recovery/02-strata-sq20/Inkling-2-Mini-Vision.strata` | 636,526,592 | 2026-11-24 15:22:13 |
| HF tokenizer（全量） | `E:/infer-build/dl/inkling2-mini-recovery/02-strata-sq20/tokenizer.json` | 26,178,678 | 2026-11-24 14:14:07 |
| NInfer tokenizer 导出目录 | `E:/infer-build/run/inkling-20261124/tokenizer/`（`vocab.json` 4,195,928；`merges.txt` 5,068,196；`token_type.json` 600,174；`chat_template.jinja` 6,868；`tokenizer.json` 262 为指针文件：`{"model":"gpt2","pre":"o200k","vocab_size":200058,"n_merges":424413,...}`） | — | 2026-11-24 15:38 |
| NInfer 引擎包（预编译） | `E:/infer-build/engines/ninfer-all-2026-11-24.1/ninfer-windows-x64-cuda12.9-sm70-75-80-86-89-603a99caeeb7/`，`ninfer-serve.exe` 243,712（shared-runtime 薄壳），`backends/cuda12/ninfer-runtime.dll` 264,925,184，`backends/cuda12/ninfer_kernels.dll` 456,374,784 | — | exe 2026-11-24 09:01:57 |
| Strata Inkling 参考引擎 | `E:/infer-build/fork-4080s-0166/build/src/inkling2/strata-inkling.exe` | 8,657,920 | 2026-11-23 15:23:25 |
| 基准脚本/结果（快照） | `E:/infer-build/handoff/inkling-engine-handoff-20261124/benchmarks/inkling-20261124/`（HANDOFF 表来源） | — | 2026-11-24 16:47 |
| 基准脚本/结果（原始运行目录） | `E:/infer-build/run/inkling-20261124/`（含 `ninfer-single.err.log`、`ninfer-baseline.json`、`ninfer-single.ini`、`tokenizer/`） | — | 2026-11-24 15:38–16:33 |

- 引擎包 `BUILD-INFO.json`：`source_revision=603a99caeeb7a258bf02fc5f029fb808bf01625c`、`version=2026-11-24.1`、`cuda=12.9`、`architectures=[70,75,80,86,89]`、`layout=shared-runtime-v1`、`kernel_dll=true`。
- 源码树两份且逐字节一致：`E:/infer-build/sources/ninfer-all-603a99ca-src/` 与 `.../handoff/.../sources/ninfer-all-603a99ca/`（各 3442 个文件；`cmp` 抽查 `src/core/decode_graph.cpp` 相同）。

### A-2 完整性校验

- `.ninfer` v3 头部解析（Python 只读，未加载模型）：magic `NINFER`、版本 3、头 JSON 282,592 B；`files[0].payload_bytes=16,594,995,200`；1185 个对象中 `max(offset+bytes)=16,594,995,200`；`32 + 282,592 + 16,594,995,200 = 16,595,277,824` **与文件实际大小完全相等** ⇒ 无截断、无半包、头部声明不越界。
- 对象构成：1180 个 `tensor` + 5 个 `resource`（tokenizer 等内嵌资源）；布局 `contiguous_le_v1` / `gguf_blocks_v1`。
- 模型目录内无 `.aria2` / `.part` / `.tmp`；唯一残留是本目录之外的测试副本 `E:/infer-build/dl/inkling2-mini-recovery/_speedtest/vision-test.strata.aria2`（对应 `vision-test.strata` 636,526,592 B，属重复测试拷贝，约 607 MiB，可清但**未动**）。
- `conversion.json` 的 sha256 = `b3c66715d3b3300b870cee5c8c289ca337062f7ae530bf7be33e83b8ca7902bc`，与同目录 `SHA256SUMS` 记录一致 ⇒ 下载完整。
- **未做** 16.6 GB 全量 sha256（避免大读放大）；建议发布/定版前补一次并与 `SHA256SUMS`（`d9698694…`）核对。

### A-3 构建环境盘点

| 组件 | 发现 | 证据 |
|---|---|---|
| CUDA 12.8.61 | `C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8` | `nvcc --version` |
| CUDA 13.3.33 | `E:/cuda-13.3` | `E:/cuda-13.3/bin/nvcc --version` |
| CUDA 12.9 | **未安装**（引擎包是 12.9 编译的） | `ls` 仅见 v12.8；`/e/cuda-*` 仅 13.3 |
| MSVC | 14.51.36231（VS 18 BuildTools） | `vswhere.exe -products *` → `...\18\BuildTools`；`VC/Tools/MSVC/14.51.36231` |
| VS 2022 / MSVC 14.44 | **不存在**（`...\Microsoft Visual Studio\2022\` 为空目录） | `ls -la` 输出 total 0 |
| CMake | 4.3.1-msvc1（VS18 自带） | `...\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe --version` |
| Ninja | 1.13.2（VS18 自带） | 同路径 `Ninja/ninja.exe --version` |
| vcpkg | **未安装/未找到**（无 `C:/vcpkg`、`E:/vcpkg`、任何 `vcpkg_installed` 树） | `ls`/`find -maxdepth 3` 无结果 |
| sccache | `E:/tools/sccache/sccache.exe`，缓存目录 `E:/sccache-cache`（142 MB） | 存在性检查 |
| 磁盘 | E: 451 GB 可用 / C: 262 GB 可用 | `df -h` |
| 既有 NInfer 构建树 | `flashnext/b89`、`tolerant-b89`、`kv-stream-cfgcheck`、`devq/smcount-verify/*`：均为 **旧 commit**（如 `ninfer-c81c88f6…`、`gtree-43c39c6`），无 603a99ca 的增量缓存 | `CMakeCache.txt` 的 `CMAKE_HOME_DIRECTORY` |

- 本地**已验证可用的 sm89 组合**（旧树实测配方，`E:/infer-build/flashnext/cfg89.cmd`）：VS18 BuildTools（MSVC 14.51）+ CUDA 13.3 + Ninja + sccache，`-DNINFER_BUILD_MEDIA=OFF`（**绕开 vcpkg/FFmpeg/curl**）。旧树 `flashnext/b89` 于 2026-10-05 成功产出 `apps/ninfer-serve.exe`（133,218,304 B）。
- 与官方文档的偏差：`docs/build-windows.md` 要求 sm89 用 VS2022/MSVC 14.44 + CUDA 12.8；同时说明 **CUDA 12.8 拒绝 MSVC v145（VS2026）**。本机只能走 CUDA 13.3 + VS18 这条“文档允许于 120a/field-report 89 构建”的组合，新树 603a99ca 上**未验证**。

### A-4 缺口清单（跑通 Phase 0 基线复现还缺什么）

1. **无 603a99ca 构建树**：源码全在，但需全新 configure + 全量编译（无增量缓存）。Phase 0 **基线复现不需要自己编译**——预编译引擎包可直接跑（见 A-2 日志证据），编译只影响 Phase 1+ 改码。
2. **vcpkg 缺失**：manifest 依赖 `curl`/`ffmpeg`/`pkgconf` 无法解析。两条路：a) 装 vcpkg + 网络装依赖；b) 复用本地 `-DNINFER_BUILD_MEDIA=OFF` 配方（代价：FFmpeg 媒体解码关闭，是否影响 vision 图片路径**未验证**，需在 Phase 1 前单测）。
3. **CUDA 12.9 未装**：若要与预编译包严格同工具链需补；否则用 13.3（有旧树先例，但新树未验证）。
4. **Strata Inkling 参考引擎未验运行**：`strata-inkling.exe` 与 `.strata` 模型都在，但本机未找到该二进制的运行日志（`fork-4080s-0166/run/` 里的日志全是 Qwen3.8 Flash-Next 的）。若要用 Strata 做对照，需另批 GPU 窗口实测。
5. **全量 sha 未做**（见 A-2）；`_speedtest` 残留副本可清理（约 607 MiB，未动）。

---

## B. sm89 上 CUDA Graph 的真实现状

### B-1 结论

- **今天 sm89 已经在走 CUDA Graph**，并非“sm90+ 专属”：图捕获是通用代码，无架构门；sm90+ 专属的只有 **programmatic dependent launch（PDL）**。sm89 上图照常 capture/replay，但图内 kernel 是普通依赖（等前一个 kernel 完整结束），吃不到 PDL 的提前放行。
- **Windows + host/disk 专家**时图会被关闭（两处显式 gating）。当前基线（专家 device 驻留，ini 未写 `expert-residency`）不受影响；启动日志 `CUDA graphs ready | 257 ms` 与代码路径一致。
- 因此 Phase 1 的“batch=1 + 固定 draft window 整段 graph”**已经存在**：decode(b)、verify(rows)、DSpark draft(k) 各有一张图。HANDOFF 的“NInfer 只有 sm90+ 用 PDL，4080S 吃不到，这是最值得移植的”应修正为：**图已有，缺的是 PDL（Ada 无解）与 kernel 融合/launch 数削减**。

### B-2 开关与门槛（file:line）

| 事项 | 位置 |
|---|---|
| 图默认开 | `include/ninfer/engine_options.h:711`（`use_cuda_graph = true`） |
| causal scoring 强制关 | `src/runtime/engine/model_instance.cpp:287-296` |
| 传入 executor | `src/runtime/engine/inkling2_core.cpp:234` |
| 捕获/实例化/更新/发射 | `src/core/decode_graph.cpp:60-82` / `:104-118` / `:120-142` / `:150-155`；发射即 `cudaGraphLaunch`（`src/core/device_wait.cu:489-492`） |
| decode 图 key=b | `src/models/inkling2/executor.cpp:2946` |
| verify 图 key=16+rows | `src/models/inkling2/executor.cpp:2990` |
| DSpark draft 图 key=48+k | `src/models/inkling2/executor.cpp:1204` |
| run_graph 本体（未开图解 eager；首跑预热、二跑 capture） | `src/models/inkling2/executor.cpp:2901-2924` |
| **PDL 是 sm90+ 专属** | `src/core/pdl_arch.cuh:50-72`（`major >= 9` 在 `:67`）、`:73-79`（ArchScope＋捕获中才 dependent）、`:82-100`（launch 加 programmatic 属性）；`griddepcontrol` 指令仅在 `__CUDA_ARCH__>=900` 编译（`:31-47`） |
| **Windows + host/disk 专家 ⇒ 关图** | `src/models/inkling2/executor.cpp:1286-1290`；`src/runtime/engine/model_instance.cpp:813-819`；`serialized_copy_queue()` 在 `_WIN32` 恒 true（`src/core/mapped_host_copy.cu:32-34`） |
| 启动时序 | `src/runtime/engine/inkling2_core.cpp:300-304`（`StartupPhase::CudaGraphPrepare` 包 `warm_up()`）；`warm_up` 在 `executor.cpp:3042-3082`：decode b=1..min(seq,8)（`:3064-3071`）、verify rows=draft+1（`:3072-3081`）、spark k（`:3055-3060`） |

### B-3 捕获路径上的阻断/约束（逐条）

1. **硬阻断**：Windows 下只要有 host/disk 专家源，图被关（两条 gating 同上）。4090/4080 默认 device 驻留不触发。
2. **stage() 的 host 同步与 H2D**：`executor.cpp:1875-1899`，`staged->synchronize()` 在 `:1877`。它在 `run_graph` **之外**（`decode()` 先 stage 再跑图，`:2945-2946`），故不阻断捕获；但每步串行一次 CPU↔GPU，若要把输入搬运并入图需改 pinned 环形缓冲。
3. **图内跨流事件等待**：专家猜测预取路径 `executor.cpp:2863-2867` 在捕获体内 `cudaEventRecord(guess_done, guess_stream)` + `cudaStreamWaitEvent(stream, guess_done)`（仅 `guess_budget>0 && t==1`）。属捕获敏感点（外部事件依赖），4080S 是否进入该路径需实测。
4. **图内 memcpy**：DSpark 路径有 D2D（`:2855-2858`、`:1149`）与 D2H 到 pinned host（`:1179-1180`），目标均合法；改成可页内存即会阻断捕获。
5. **形状固定**：key 由 b/rows/k 决定；`decode` 限 `b<=8`（`:2928-2929`），`verify` 限 `rows<=8`（`:2969`；`kMaxVectorColumns=8` 见 `src/ops/linear/gguf/ggml_bridge.h:60`）。warm_up 只预捕获 `rows=draft+1`（单序列）与 `b=1..min(seq,8)`；其它 verify 行数会在首个真实请求时现场 capture（延迟尖峰，不是阻断）。
6. **图体内 `workspace->reset()`**：`executor.cpp:2877`（decode_body）、`:2760`（forward），要求 arena 指针跨 replay 稳定；同 key 同形状成立。
7. **`pdl::ArchScope` 在图体内**：`executor.cpp:2918`；sm89 上 no-op。

### B-4 Phase 1 最小改动面

- **“batch=1 + 固定 window 整段 graph”已实现**（decode b=1 / verify k+1 / DSpark k 三张图）。按 HANDOFF 原案“新增整段 graph”等于重复造轮子。
- 值得做的三件小事（按收益/风险排序）：
  1. **warm_up 预捕获补齐**（`executor.cpp:3072-3081`）：把 scheduler 可能产生的 verify 行数全谱（1..min(8, seq×(draft+1))）预热，消除首请求 capture 尖峰；只动一个函数。
  2. **sampling 并入图**：当前 sampling 在图外 head_stream（`inkling2_core.cpp:815-825` 仅为 host 专家时避免驱动锁而预载 kernel；`ops::sampling` 在图外）。batch=1 固定形状可加一张 sampling graph；跨 runtime/executor，中等改动。
  3. **stage 移入图**（`:1875-1899`）：pinned 环形 + 去掉每步 `synchronize`；少一次 CPU 往返，需保证 memcpy 源地址稳定。
- **不要做**：sm89 上启用 PDL（无硬件指令）；Phase 1 不应期待图捕获本身带来两位数提升——真正的对标杠杆是 **kernel 融合/减少节点数**（Maya 日志称单 token launch 1,404→757），属 Phase 2。

---

## C. DSpark 为什么在多路时关闭

### C-1 结论

两道门，均为**策略**，不是 KV/verify 布局的正确性约束：

1. **自动启用门**：`src/runtime/engine/engine.cpp:190-212` `with_family_speculation()` —— Inkling2 且未显式 `--spec` 时，只有 `max_concurrency == 1` 且 artifact 含 `dspark` 才启用 DSpark（条件在 `:200-203`）；默认 3 drafts / floor 0.5（`include/ninfer/engine_options.h:102-103` `kAutomaticDSparkTokens=3`、`kAutomaticDSparkMinP=0.5F`）。→ 8 路服务用 auto 时**根本没启用 DSpark**（c=8 日志无 “DSpark drafter” 行；单路基线同文件有）。
2. **调度门**：即使显式 `--spec dspark --max-concurrency 8`，`src/runtime/engine/inkling2_core.cpp:2356-2359` `round_drafts()` 在 `spark_drafts != 0` 时 `return decoding == 1 ? drafts : 0U;`（`:2355` 注释“DSpark drafter drafts for one request at a time”）。`steps==0` ⇒ 所有请求进 `batch` 走 `plain_step`（`:2439`、`:2532`）。

### C-2 结构性还是策略性

- **策略性**（executor 已支持多序列）：
  - `Executor::Impl::draft` 对 spark 逐序列调用 `spark_draft`（`executor.cpp:3015-3026`）；
  - `verify` 支持 per-row widths（`:2952-2992`）；`speculative_round` 已按行打包 widths（`inkling2_core.cpp:2661-2730` 的 `starts/widths` 构造）。
- **但存在结构天花板**：verify 行数上限 `gguf::kMaxVectorColumns = 8`（`src/ops/linear/gguf/ggml_bridge.h:60`；`executor.cpp:2969` 拒绝 `rows > 8`）。DSpark 每 lane 3 drafts ⇒ 每 lane 4 行 ⇒ **最多 2 lane 同时投机**；8 路全开需换非 vector verify 路径（split/matrix），属结构性工作。decode 本身亦限 `b<=8`（`:2928-2929`）。
- 注释里的成本模型引自 Gemma 4/3090（`inkling2_core.cpp:2351-2354`），**未见 Inkling-2-Mini 在 4080S 上的多路投机实测**。

### C-3 per-lane 异构（1 条 lane 投机、其余 plain）

- 当前**不支持**：`steps` 是整步全局量，多 lane 时为 0；`spark_gate` 仅在 `decoding == 1` 计时（`:2451`）；`spark_controller` 只处理“lone drafting + 空 batch/speculative”（`:2482`）；`gated` 观察同样假设 `batch+speculative==1`（`:2540`）。
- **管线具备**：同一步内 `plain_step(batch)` 与 `speculative_round(speculative)` 已可并存（`:2532-2533`）。最小改法：`round_drafts` 改看“可投机候选数”而非总 decoding 数，并把 `drafting` 收窄到 1 条（`:2439-2466`），同时复核上述三处 lone-request 假设。
- 代价：1 lane×4 行 verify + 7 lane plain decode = 每步两次 GPU pass（当前 plain/speculative 也分两次），叠加专家路由行数变化；必须 ABBA 看净 wall，不能只看接受率。

---

## D. 量化层分布与 Maya 算子可移植面

### D-1 本机 artifact 逐层量化（只读解析 `.ninfer` 头，非推测）

来源：头 JSON 的 `bindings` → `objects[].format`（`weight/NNNNNN` 的 `format` 字段），已核对 24 层。

| 层 | attn q | attn k | attn gate | attn rel | attn o | MoE gate_up | MoE down | loop |
|---|---|---|---|---|---|---|---|---|
| 0 | q8_0 | q8_0 | q8_0 | q8_0 | q8_0 | nvfp4 | nvfp4 | - |
| 1 | q6_k | q8_0 | q8_0 | q8_0 | q8_0 | nvfp4 | nvfp4 | - |
| 2 | q8_0 | q8_0 | q8_0 | q6_k | q8_0 | nvfp4 | nvfp4 | - |
| 3-4 | q8_0 | q8_0 | q8_0 | q8_0 | q8_0 | nvfp4 | nvfp4 | - |
| 5 | q8_0 | q8_0 | q8_0 | q6_k | q8_0 | nvfp4 | nvfp4 | - |
| 6 | q8_0 | q8_0 | q8_0 | q8_0 | q8_0 | nvfp4 | nvfp4 | Y |
| 7 | q8_0 | q8_0 | q8_0 | q6_k | q8_0 | nvfp4 | nvfp4 | Y |
| 8-12 | q8_0 | q8_0 | q8_0 | q8_0 | q8_0 | nvfp4 | nvfp4 | Y |
| 13 | q8_0 | q8_0 | q8_0 | q6_k | q8_0 | nvfp4 | nvfp4 | Y |
| 14-17 | q8_0 | q8_0 | q8_0 | q8_0 | q8_0 | nvfp4 | nvfp4 | Y |
| 18 | q6_k | q8_0 | q8_0 | q8_0 | q8_0 | nvfp4 | nvfp4 | - |
| 19 | q6_k | q8_0 | q8_0 | q8_0 | q8_0 | nvfp4 | nvfp4 | - |
| 20 | q6_k | q6_k | q6_k | q8_0 | q8_0 | **q5_k** | **q5_0** | - |
| 21 | q6_k | q6_k | q8_0 | q8_0 | q8_0 | **q5_k** | **q5_0** | - |
| 22 | **q5_k** | q6_k | q6_k | q8_0 | q8_0 | **q4_k** | **q5_0** | - |
| 23 | q6_k | q6_k | q6_k | q6_k | q8_0 | **iq4_xs** | **iq4_nl** | - |

- 汇总：`gguf_nvfp4` 40 个张量（20 层 × gate_up+down）、`gguf_q8_0` 255、`gguf_q6_k` 17、`gguf_q5_k` 3、`gguf_q5_0` 3、`gguf_q4_k` 1、`gguf_iq4_xs` 1、`gguf_iq4_nl` 1、`fp32` 856、`bf16` 3（dspark 的 markov 张量）。
- DSpark：3 层，attention/MLP 全 `q8_0`，`markov_embed/out` 为 bf16，其余 fp32；`block_size=8`、3 层（头 `components.dspark.config`）。
- 关键事实：**20/24 层 MoE 是 NVFP4**（与 `docs/inkling2.md:33-35` 一致）；尾部 4 层是 Q5_K/Q4_K/IQ4_XS 的 gate_up 与 Q5_0/IQ4_NL 的 down。
- gate_up 是单个 `[E*2304, 2304]` 张量（每专家 2×1152 行）、down `[E*2304, 1152]`；每专家 scale 另存 `fp32[128]`（`moe/gate_up_scale` / `down_scale`）。

### D-2 对照 Maya 三个 kernel

Maya 侧事实：
- Maya **直接读 unsloth GGUF**（`docs/INKLING2.md:124`），块编码与 ggml 相同（NVFP4 64 值/36B、Q8_0 32/34B、Q6_K 256/210B、Q5_K 256/176B、IQ4_XS 256/136B、IQ3_XXS 256/98B），与 NInfer `gguf_blocks_v1` 的块编码同源。
- Maya 的专家表布局：`blob[]` 每专家指针 + `eb0/off_down` 偏移；`w13` 行 **gate 偶、up 奇**（`tools/inkling2_gguf.py:22-23`）。
- Maya 的专家 kernel 激活是 **FP16**（`x16`，`ik2_kernels.cu:7652-7665`）；NVFP4 在寄存器按 UE4M3 子块 scale 解成 FP16 进 mma（`:2907-2964`、`:3022-3035`）。
- Maya 的 `decode_value` **只支持** NVFP4/Q8_0/Q6_K/IQ3_XXS/IQ4_XS/Q5_K，其它返回 `0.0f`（`ik2_kernels.cu:2833-2890`）→ **Q5_0、Q4_K、IQ4_NL 不受支持**。
- Maya 的 attention：`attn_decode_mma_kernel` 以模板 `KVT` 实例化 F16（`uint16_t`）与 FP8（`uint8_t`，**单一 `v_inv_scale` + `qk_scale`** 标量缩放，`ik2_kernels.cu:7817-7862`）。

NInfer 侧事实：
- 权重“保持 GGUF 块、逐行导入，不重量化”（`docs/inkling2.md:32-35`）；MoE gateway 用 `moe/gate_up` 单张量 + 每专家 fp32 scale。
- decode（≤8 行，含 verify）走 **vector 核 + q8_1 激活**；prompt chunk 走 integer matrix 核，NVFP4 专家矩阵核有 `cp.async` 分段（`docs/inkling2.md:42-48`）；SiTU 直接写 down 的 q8_1 输入（`:59-60`）。
- decode/verify attention **已在 tensor core 上**（F16 高位+2^12 余量拆分，FP32 scores/softmax；`docs/inkling2.md:89-99`）。
- KV 默认 **MXFP8**：E4M3 + 每 32 值一个 2 的幂 scale（`docs/inkling2.md:270-278`），F16 可选；`fp8`/`nvfp4` 等 KV 格式未构建（`:157-160`）。

### D-3 三分类表

| Maya kernel | 分类 | 理由（证据） |
|---|---|---|
| `attn_decode_mma`（F16 KV） | **必须按 NInfer layout 改写**（算法可参考） | NInfer 已有 tensor-core decode/verify attention（`docs/inkling2.md:89-99`），但 KV 是 MXFP8 平面/环/checkpoint，query 融合 gate/relative、sink、短卷积都在同一 epilogue；Maya 的 F16 `KVT` 布局（`kc + head*128`）与 NInfer `kv_planes` 不同。可参考的只是无 shared-memory、16-key tile、Flash-Decode split 的组织方式。 |
| `attn_decode_mma`（FP8 KV） | **不可直接移植**（对默认 MXFP8） | Maya 的 FP8 是**标量缩放**（`v_inv_scale`，`:7817-7862`）；NInfer MXFP8 是**每 32 值块缩放**（`docs/inkling2.md:270-278`）。解码公式不同，二进制替换必然错数。 |
| `experts_gate_up_swiglu_mma` | **必须按 NInfer layout 改写**；尾部 4 层**不可移植** | NVFP4/Q5_K 块解码两侧同源，但（a）激活 A16 vs NInfer A8/q8_1；（b）行布局 Maya gate/up 奇偶交错，NInfer 单张量 `[E*2304,2304]`；（c）scale 数组与 SiTU/cap 的接线不同。且 `decode_value` 不支持 **Q4_K/Q5_0/IQ4_NL**（`:2833-2890`），层 20-23 的 down 与层 22 gate_up 无可用路径。 |
| `experts_down_mma` | **必须按 NInfer layout 改写**；同上 4 层**不可移植** | 同 gate_up；额外差异：NInfer 的 down 输入是 SiTU 直接产出的 q8_1（`docs/inkling2.md:59-60`），Maya 是 FP16 `h`；换核即改数值路线。 |

### D-4 结论（对 Phase 2 的影响）

- **Maya 三个 kernel 不是“NInfer 没有的能力”**：NInfer 已有 NVFP4 专家矩阵核（cp.async）、tensor-core decode/verify attention、每专家 scale、sink/relative/短卷积融合。Maya 的净增量是**微架构级**（寄存器解码、无 smem、launch 融合、A16 route），而不是新功能。
- 移植的硬门槛是**exactness**：NInfer 的 verify 行必须与 decode 行逐位一致（`docs/inkling2.md:97-99` 明说），Maya 的求和顺序不同；替换后必须过 greedy sha/双精度对照，否则 Phase 2 收益不可发货。
- **本机 artifact 的 4 个尾部层**（20-23）含 Maya 不支持的格式，任何“整层替换”方案都需保留 NInfer 现有路径作为 fallback，或先补 Q5_0/Q4_K/IQ4_NL 解码。

---

## E. host KV 现状与接入点

### E-1 NInfer 的 host KV 基础设施（存在，但只服务 Qwen3.5/Flash-Next）

| 组件 | 作用 | 位置 |
|---|---|---|
| `HostKVArena` | 页化 pinned host KV 竞技场：按 `KVPageGeometry` 注册布局、分配/子分配/recipe 重排 | `src/core/host_kv_arena.h:18-34`（布局）、`:197-278`（类）；实现 `host_kv_arena.cpp`（30.7 KB） |
| `host_kv_clamp.h` | WDDM 预算钳制：pinned host 映射进 GPU 地址空间并计入显存，保留 1 GiB 后取一半 | `src/core/host_kv_clamp.h:7-24` |
| `DiskKvBridge` | 磁盘 L3 前缀页存储（spill/restore，按 token 前沿 digest 寻址） | `src/core/disk_kv_bridge.h:1-40` |
| 实际调用方 | **仅** `src/models/qwen3_5/program/*`：`program_impl.cpp:667`（构造 arena）、`:694`、`:1227-1229`；`storage/context.cpp:550`；`transactions/commit.cpp:1206`（`HostKVExtentStore`）；`prefix/hybrid_host_layout.h:3`；`paged_kv_cache.cpp:5` | `grep` 全库 |

**`src/models/inkling2/` 与 `src/runtime/engine/inkling2_core.cpp` 对上述组件零引用。**

### E-2 Inkling2 的真实 KV 路径：全 VRAM + 前缀镜像

- Live KV 全部在显存：`KvArea`（`GrowableRegion`，`.device = device`）——`executor.cpp:104-120`；full 层为每序列 × kv_heads × slots 的代码/缩放平面（MXFP8 时 K/V 各 codes+scales 两块），sliding 层为 ring + checkpoint（DeviceBuffer）——`executor.cpp:438-480`、`:950-962`；history/staging 也是 DeviceBuffer（`:457-461`）。
- Host 侧只有四类：
  1. **前缀/上下文镜像**：`save_image/load_image` 把设备 KV 拷进/拷出 runtime 提供的 host `pages`（`cudaMemcpyAsync` D2H/H2D）——`executor.cpp:3167-3246`；runtime 用 `ContextImageStore<SequenceImage>`（`inkling2_core.cpp:637`），`SequenceImage` 仅存 position（`executor.h:111-113`）。启动日志 “context cache | host images 8.00 GiB | disk tier off” 即此层。
  2. DSpark 小 pinned host 缓冲（drafts/confidence）：`executor.cpp:970`、`:1178-1180`。
  3. token 的 pinned staging：`:510`、`:1875-1899`。
  4. vision 的 host 端 embeddings：`executor.h:115-120`。
- 结论：**Inkling2 没有 live host KV / KV streaming**，只有“VRAM KV + prefix/context 的 host 镜像”；HANDOFF 的判断成立。

### E-3 对照 Maya 的 KV streaming（`ik2_main.cu`，注意不是 `ik2_off.cu`）

Maya 设计（`docs/INKLING2.md:304-313`、`src/ik2/ik2_main.cu:415-443`、`:1467-1487`、`:6422-6499`）：
- `--kv-streaming auto|on|off`、`--kv-resident N`：把 full-attention visit 的**整段上下文** K/V 放 pinned host RAM（mapped for GPU），N 个 visit 留 VRAM。
- 三个搬运面：prompt chunk 把 host visit 的行拷进 VRAM **staging pair**（借用 “swing” visit 的 VRAM）；token 用 **DMA 拷贝流** 把行搬进 2 槽 VRAM ring（`kKvRing=2`）先于注意力 kernel；verify 窗口直接走 PCIe 原地读。
- 流式时 **关闭 CUDA Graph**（`:3380`）；auto 只在“KV 放不进显存”时启用（24GB 卡 ~352K 以上）。
- 前提是 Maya 的 KV 是**每 visit 一段连续 [pos][KV*D]** 数组，天然可分离。

NInfer 侧接入点与缺失段：
- 可复用：`HostKVArena`（页布局/分配/recipe）、`HostKVExtentStore`（qwen3_5 已有 extent 方案）、`host_kv_clamp`（WDDM 预算）、`TransferWork` 计划器、以及 context image 现有的 D2H/H2D 拷贝代码。
- 缺失：
  1. **KV 非页化**：Inkling 的 `KvArea` 是每序列连续区域 + GrowableRegion，没有 `KVPageGeometry` 页表；需先页化或套 extent 存储（qwen3_5 的 `HostKVExtentStore` 是现成参照）。
  2. **核只吃设备指针**：`kv_planes.cu`/`kv_codec.cuh` 的注意力路径没有 host 指针或 staged-ring 读分支（Maya 有 `off_src`/ring 对应物）。
  3. **无拷贝流水线**：没有 copy stream + ring + event 的预取结构，也没有“验证窗口直读 PCIe”的实现。
  4. **无策略/预算层**：没有 `--kv-streaming/--kv-resident` 选项，也没有“RAM 是否装得下”的 sizing（Maya `host_ram_avail()` 的对应物）。
  5. **图固定指针**：NInfer decode/verify 图要求稳定地址；流式 KV 需按 Maya 方式对 streamed visit 禁用图（NInfer 已有 Windows host-expert 的 eager fallback 先例可循）。

### E-4 对 Phase 4 的排序建议

- 本机 4080S 32GB、单路 65K 时 KV 仅 GB 级（启动日志 `mxfp8 KV 1754 MiB`），host KV 对当前主场景**没有收益**；只有在 256K+ 长上下文或 8 路大上下文时才需要。
- 因此 Phase 4 应排在 Phase 1/2 之后，与 HANDOFF 一致；首步建议只做**只读 ROI 测量**（长上下文下 VRAM 缺口 vs PCIe 带宽），再决定是否移植。

---

## F. 基准口径核对 + 上游核对

### F-1 四个脚本的口径矩阵

| 脚本 | 引擎 | 请求方式 | decode 口径 | prefill 口径 | warm-up | 缓存规避 |
|---|---|---|---|---|---|---|
| `ninfer_baseline.py` | NInfer | 非流式，1000 out，temp 0 | 引擎 `timings.predicted_per_second` | 引擎 `timings.prompt_per_second` | **无** | 每次 uuid nonce |
| `bench_ninfer_concurrency.py` | NInfer | 非流式，c=2/6/8 | 聚合=Σcompletion/wall；每请求=引擎 `predicted_per_second` 中位 | 引擎 `prompt_per_second` 中位 | **无** | 每请求 uuid nonce |
| `bench_1000.py` | Strata | 流式，levels 1/8/16/32/64 | 每请求=completion/(total−TTFT)（**墙钟**）；聚合=Σcompletion/wall（含 prefill） | TTFT 推算（墙钟） | **有 1 次**（line 150） | 每请求 uuid nonce |
| `measure_single.py` | Strata | 流式，单请求 | 引擎 `/metrics` delta：output_tokens/decode_ms | 引擎 metrics prompt_ms；另给 TTFT 口径 | **无** | 无 nonce（单次） |

### F-2 缓存与热机

- **同 prompt 第二次会不会虚高**：本套 NInfer 运行日志每个请求都是 `cache 0 (0.0%)`（`ninfer-single.err.log` 的 req#1/#2/#3），`ninfer-baseline.json` 的 `timings.cache_n=0` → **没有前缀缓存命中**；脚本再用 uuid nonce 保证不命中。若以后做“完全相同 prompt 连跑”，必须记录 `cache_n`（NInfer）/ `reused`（Strata），非零时该样本作废。
- **热机不对称**：NInfer 两个脚本都无 warm-up；Strata `bench_1000.py` 有 1 次 warm-up（line 150），`measure_single.py` 没有。
- NInfer 启动时已做 CUDA Graph capture（日志 `CUDA graphs ready | 257 ms`），请求内无首次捕获成本；但专家 L2/GPU 频率仍随负载漂移。
- **方差实例**：同一配置、同一 prompt，`ninfer-single.err.log` 的 req#2=136.0 tok/s、req#3=146.6 tok/s（−7.2%）；HANDOFF 只取 146.6 单样本。

### F-3 HANDOFF 表格里不可直接比的数字

- **单路 decode**：NInfer 146.6 = 引擎 `predicted_per_second`（predicted_ms 6814.5）；Strata 125.2 = 引擎 `/metrics` 的 decode_ms —— 两者都是引擎自报，但**不同引擎、不同量化**（IQ4_XS vs SQ-20），只能当量级参考。
- **单路 prefill**：NInfer 3878.9 = 引擎 `prompt_per_second`（prompt_ms 262.2）；Strata 1728 = 引擎 prompt_ms（TTFT 口径为 1682）——Strata 是 16 槽配置 + FP8 KV。
- **并发**：NInfer 259.7 与 Strata 209.4/247.6 都是**客户端 wall（含 prefill/TTFT）**；但 NInfer 无 warm-up、非流式、8 槽；Strata 有 warm-up、流式、16 槽、FP8 KV。
- **每请求 decode**：NInfer 35.7 是**引擎自报**；Strata 32.1 是**客户端 wall（total−TTFT）**——两种口径被放进同一张表。
- **单路 vs 多路**：NInfer 单路 DSpark 开（564/976 接受，weights 15.4 GiB）；8 路 DSpark 关（`draft_n=0`，weights 15.0 GiB，drafter 未加载）→ 不是同配置的并行扩展曲线。
- 结论：HANDOFF 的“NInfer 8 路约 260，略高于 Strata 16 路”只能作同机不同引擎的粗参照，不能当质量对齐或严格吞吐对比。

### F-4 上游核对（GitHub REST API，未 clone、未下载 tarball）

- **iamwavecut/ninfer-all**：master HEAD = `603a99ca`（2026-11-24 00:43Z）＝本 pin；最新 release `2026-11-24.1`（01:22Z）＝本 pin → **没有更新的 commit/release**。
  - 另一分支 `dev/qwen4-dense`（head `384e26a3`，11-23 22:33Z）相对 master ahead 22 / behind 8；22 个提交全是 Qwen4 dense 与 Turing prompt attention，无 Inkling/sm89 graph 修复。
  - 唯一相关 open PR #441（tensor-core prompt attention for Inkling 2，prefill 656→3,584 @4090）是 **draft**，基于旧提交（base `c3e6ea1`，mergeable=False）；其描述称 master 已加入近场 tensor-core 路径（`c74acb8`）→ 不构成升级依据。
- **mw00/project-maya**：tags 最新 `v1.1.77`（commit `cfc825fb`，release 2026-11-24 07:57Z），main 头 = v1.1.77 → **没有更高版本**。
  - 相关但**未合并**的 open PR：#1208（INT8 Q8_32 streaming KV、Quest 64K–256K 稀疏注意力，已在 Inkling-2-Mini IQ4_XS 的 3060/3070 上验证）→ Phase 4 有参考价值；#1217 是 Hy4 混合量化专家，非 ik2。
  - 因此本文的 Maya 事实均以 v1.1.77 源码/文档为准；#1208 的能力不属于 v1.1.77。