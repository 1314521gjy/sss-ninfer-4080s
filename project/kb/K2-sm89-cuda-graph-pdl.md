# K2・sm89 CUDA Graph 现状与 PDL 边界（重要：修正前期结论）

> 证据等级：源码路径 + 启动日志（R1）；**未做运行时 replay trace**。
> 来源：R1-recon.md §B；`sources/ninfer-all-603a99ca/`。

## 核心修正

- **sm89 早已在走 CUDA Graph**，不存在"4080S 吃不到图"。
  - decode：`run_graph(uint32_t(b), decode_body)` — `src/models/inkling2/executor.cpp:2946`
  - verify：`run_graph(16 + rows, ...)` — `:2990`
  - DSpark draft：`run_graph(48 + k, spark_pass)` — `:1204`
  - 图捕获/实例化/更新/发射：`src/core/decode_graph.cpp:60-82 / :104-118 / :120-142 / :150-155`；发射即 `cudaGraphLaunch`（`src/core/device_wait.cu:489-492`）。
  - run_graph 本体：`executor.cpp:2901-2924`（未开图则 eager；首次只 warm，第二次捕获）。
- 启动日志（`run/inkling-20261124/ninfer-single.err.log`）：
  - `preparing CUDA graphs` → `CUDA graphs ready | 257 ms`；
  - `engine ready | ... | CUDA sync auto`。
  - 启动时序：`StartupPhase::CudaGraphPrepare` 包住 `warm_up()` — `src/runtime/engine/inkling2_core.cpp:300-304`；`warm_up` 在 `executor.cpp:3042-3082` 预热：decode b=1..min(seq,8)（`:3064-3071`）、verify rows=draft+1（`:3072-3081`）、spark k（`:3055-3060`）。
- **HANDOFF 的 Phase 1 前提（"要移植整段 token graph"）是错的**：整段 graph 已存在。真正的杠杆是 **kernel 融合 / launch 数削减**（Maya 自述单 token launch 1,404→757），以及 sampling/输入搬运是否入图。

## sm90+ 专属的只有 PDL（Ada 无硬件指令）

- `src/core/pdl_arch.cuh:50-72`：`arch_device()` 判 `major >= 9`（`:67`）；
- `:73-79`：只有 ArchScope + 捕获中才成为 programmatic dependent；
- `:82-100`：给 launch 加 `cudaLaunchAttributeProgrammaticStreamSerialization`；
- kernel 侧 `griddepcontrol` 只在 `__CUDA_ARCH__ >= 900` 编译（`:31-47`）。
- ⇒ **不要在 sm89 上尝试开启 PDL**；sm89 的图内 kernel 之间仍是普通依赖（等前一个 kernel 完整结束）。

## 什么时候没有图（关图条件）

1. **Windows/WSL2 + host 或 disk 专家**：
   - `src/models/inkling2/executor.cpp:1286-1290`；
   - `src/runtime/engine/model_instance.cpp:813-819`；
   - `serialized_copy_queue()` 在 `_WIN32` 恒 true（`src/core/mapped_host_copy.cu:32-34`）。
   - 当前基线（专家 device 驻留，ini 未写 `expert-residency`）不触发。
2. **causal scoring**：`model_instance.cpp:287-296` 强制 `use_cuda_graph=false`。
- 默认开关：`include/ninfer/engine_options.h:711`（`use_cuda_graph = true`）；传入 executor：`inkling2_core.cpp:234`。

## 捕获路径的阻断/约束清单

1. host/disk 专家 ⇒ 直接关图（上节，唯一硬阻断）。
2. `stage()` 的 host 同步 + H2D：`executor.cpp:1875-1899`，`staged->synchronize()` 在 `:1877`。它在 `run_graph` 之外（`decode()` 先 stage 再跑图，`:2945-2946`），不阻断捕获；但每步串行一次 CPU↔GPU。
3. 图内跨流事件等待（专家猜测预取）：`executor.cpp:2863-2867`（`cudaEventRecord(guess_done, guess_stream)` + `cudaStreamWaitEvent(stream, guess_done)`，仅 `guess_budget>0 && t==1`）——捕获敏感点，4080S 是否进入需实测。
4. 图内 memcpy：DSpark 有 D2D（`:2855-2858`、`:1149`）与 D2H 到 pinned host（`:1179-1180`），目标均合法；若改成可页内存会阻断。
5. 形状固定：decode 限 `b<=8`（`:2928-2929`），verify 限 `rows<=8`（`:2969`，`kMaxVectorColumns=8` 见 `src/ops/linear/gguf/ggml_bridge.h:60`）。warm_up 只预捕获 `rows=draft+1`（单序列）与 `b=1..min(seq,8)`；其它 verify 行数会在首个真实请求时现场 capture（延迟尖峰，不是阻断）。
6. 图体内 `workspace->reset()`：`executor.cpp:2877`（decode_body）/ `:2760`（forward）；同 key 同形状下 arena 指针稳定。
7. `pdl::ArchScope` 在图体内（`:2918`），sm89 上 no-op。
8. prefill 的 `forward()` 不走图（`executor.cpp:2728-2796`，直接 eager）；sampling 也在图外 head_stream（`inkling2_core.cpp:815-825` 预载 kernel，仅为 host 专家时避免驱动锁）。

## 三个候选小改动（Phase 1 真正剩下的）

| 改动 | 位置 | 收益 | 代价/风险 |
|---|---|---|---|
| warm_up 预捕获补齐 | `executor.cpp:3072-3081` | 消除首请求 capture 延迟尖峰 | 只动一个函数；需枚举 scheduler 可能产生的 verify 行数（≤8） |
| sampling 入图 | `inkling2_core.cpp:815-825` + `ops::sampling` | 去掉每步图外 launch | 跨 runtime/executor 重构，中等 |
| stage 移入图 | `executor.cpp:1875-1899` | 去掉每步 CPU 往返 | 需 pinned 环形缓冲 + 地址稳定；correctness 风险 |

## 边界

- 本卡证据是"代码路径 + 启动日志"；**未在 4080S 上抓 runtime graph replay trace**。后续 worker 可用 nsys/NVTX 复核。
- 不要在 Phase 1 期待两位数收益；真正的算子级收益在 Phase 2（融合核）。