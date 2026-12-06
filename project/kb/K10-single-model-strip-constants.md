# K10・单模型剥离面与常量折叠清单

> 证据等级：代码量/包含关系统计 + `.ninfer` 头解析（R3 只读）；未做构建实验。
> 来源：`reports/R3-targets-local.md` §T3；源码根 `sources/ninfer-all-603a99ca/`。

## 1) 代码量（行数含 .cpp/.h/.cu/.cuh）

| 目录 | 行数 / 文件 | 定位 |
|---|---:|---|
| `src/models/qwen3_5/` | 72,978 / 162 | **共享基础设施 + Qwen 专用混合体**：program 39,869、frontend 15,302、execution 10,213、load 2,918、state 1,464。**不能整目录删** |
| `src/models/qwen4_exp/` | 17,533 / 29 | Qwen3.8-Flash-Next |
| `src/models/inkling2/` | 9,988 / 20 | 本项目模型（config/model/executor/kernels/kv_*/cpu_experts/vision） |
| `src/models/deepseek_v41/` | 9,094 / 17 | DeepSeek-V4.1-Flash |
| `src/models/gemma4/` | 8,397 / 23 | Gemma 4 |
| `src/models/flint/` | 4,785 / 12 | Flint |
| `src/models/dspine/` | 1,665 / 8 | DSpine drafter（本 artifact 用 DSpark，不用它） |

- Inkling 专属 runtime：`src/runtime/engine/inkling2_core.cpp` 3,435 行。
- 家族工厂：`engine.cpp:525-610`（variant 持有 8 种 core；按 `is_*_artifact` 分支）。

## 2) 三分类

### ① 可删（仅服务其他模型）

| 目标 | 证据/备注 |
|---|---|
| `src/models/qwen4_exp/`、`deepseek_v41/`、`gemma4/`、`flint/` 及其 runtime core | `engine.cpp:547/560/573/586/599` 五个家族分支可缩成只留 Inkling；对应 `tests/models/*` 一并裁 |
| `src/models/dspine/` + Inkling core 的 DSpine 分支 | Inkling 支持 `--spec dspine`（`inkling2_core.cpp:120-180`、`:594-720`），但本 artifact 只有 DSpark；**产品决定不做 DSpine 才可删** |
| qwen3_5 的 `program/`（39.9k）、`execution/` 的 Qwen 专用部分、`state/`（1.5k） | **不能整目录删**：`program/runtime_types.h`、`execution/parameters.h`、`expert_runtime.h` 被 `model_instance.h:4-7` 使用，需先拆共享头 |

### ② 可改造复用（不要一删了之）

| 组件 | 现状 | 复用方向 |
|---|---|---|
| `HostKVArena`（`core/host_kv_arena.h:18-278`） | 仅 qwen3_5 使用 | host KV / 页化（目标 2 / Phase 4） |
| `host_kv_clamp.h:7-24` | 仅 qwen3_5 | WDDM 下 pinned host 预算 |
| `DiskKvBridge`/`disk_kv_store`/`direct_storage_reader` | 仅 qwen3_5 | 磁盘 L3 前缀层 |
| `paged_kv_cache`/`paged_kv_view`/`paged_kv_storage` | qwen3_5/qwen4_exp | KV 页化改造参照 |
| `evictable_kv_pool`/`evictable_weight_pool` | qwen3_5 | VRAM 分层/驱逐 |
| `kv_loan`/`kv_expert_loan`/`cyclic_kv_cache`/`linear_attention_state`/`gdn_replay_records` | qwen3_5 | 设计参照（架构不同，不直接套） |
| `stage_plan`/`stage_link`/`transfer_work`/`host_pages`/`host_worker_pool`/`zero_pages` | qwen3_5/qwen4_exp | 多阶段/主机页/传输计划 |
| `context_image_store` + `ContextImageStore<SequenceImage>` | Inkling 已在用 | 前缀复用/长上下镜像 |

> "仅 qwen3_5 使用"来自**直接 include 统计**（例：`host_kv_arena.h` inkling=0、qwen35=5），不含传递依赖；含义是"当前只有别人用"，**不是"可以删"**。

### ③ 必须留（Inkling 必需）

- `src/models/inkling2/*`（20 文件、9,988 行）。
- `src/runtime/engine/inkling2_core.{cpp,h}`。
- 通用 runtime：`model_instance.*`、`engine.cpp`、`admission_policy`、`kv_capacity`、`device_profile*`、`host_memory`、`context_cache/*`、`worker_*`、`session_*`、`public_types`。
- qwen3_5 共享层：`model.h`（artifact Model）、`load*`/`load/bindings.h`、`frontend/*`（tokenizer/processor/prepared_prompt/steering/graft）、`program/runtime_types.h`、`execution/parameters.h` + `expert_runtime.h`、`expert_admission.h`、`measurement.*`。证据：`model_instance.h:4-7`、`inkling2_core.cpp:14-15/217`、`inkling model.cpp:8-9`。
- ops（直接 include）：`ops/common`、`ops/kv_cache`、`ops/linear/gguf`、`ops/moe_experts`（sampling 走 runtime 调用）。
- core：arena/device/expert_delivery/pinned_memory/mapped_host_copy/device_wait/device_launch/startup/growable_region 等。

## 3) 12 组可常量折叠硬形状（值来自 `.ninfer` 头解析）

| # | 常量 | 值 | 折叠收益类型 |
|---:|---|---|---|
| 1 | 层数 / visits | 24 层 → **48 visits** | 减分支 + 减 launch：静态 visit schedule |
| 2 | full 层 + block + loop | full `{5,11,17,23}`；block=6；core `6..18 ×3 passes`；gate_rank=64 | 按层型编译期选 kernel，去 `full_attention[i]` 判断 |
| 3 | hidden | 2304 | 常量索引/stride；去动态计算 |
| 4 | MoE width | 1152 | 静态 tile/循环 |
| 5 | heads | q24 / kv8（GQA=3）/ head_dim=128 | 已存在 group==3 tensor-core 路径（`kernels.cu:3191-3203`），可编译期固定，去 1..4 检查 |
| 6 | experts | 128 / top8（总 3072）/ caps 4,25 / route 8 / softcap 30 | 静态 routing 容量/workspace；去边界检查 |
| 7 | vocab | 201024 padded / 200058 unpadded | head 分块常量；去 padding 分支 |
| 8 | 相对特征 | d_rel=16 | 静态小循环/表 |
| 9 | 注意力范围 | extent=1024 / sliding_window=1024 | 静态 tile/掩码 |
| 10 | 短卷积 | taps=4 | unroll；去 loop 边界 |
| 11 | DSpark | 3 层 / block=8 / markov_rank=256 / heads 24-8-128 / target visits `{5,23,41,48}` | drafter 静态 schedule；减分支/减 host 同步（配合批量化） |
| 12 | vision（若保留） | 23 层 / hidden 1024 / heads 16 / patch 20 / merge 2 / proj 4096 / 4096 tokens（位置上限 1M，服务 65K） | 静态 vision 核；KV slot 常量（若固定档位） |

- 收益类型汇总：**减分支**（层型/KV/量化/traits）、**减 launch**（静态计划/融合）、**减寄存器/索引**（固定形状）、**减体积**（裁模型/ops/量化类型）、**编译期 tile 选择**。
- 这些是候选收益，**未做量化测量**；需专用 profile 构建后 A/B。

## 4) 通用性税（11 项，具体位置）

1. **架构分发**：`engine.cpp:53`（家族清单）、`:132/196/572`（Inkling 特判）、`:525-610`（8 路 variant）；`model_instance.cpp:694`。
2. **Model/front-end 泛型**：`model_instance.h:3-8` 把 qwen3_5 的 `model.h`、`execution/parameters.h`、`frontend/steering.h`、`program/runtime_types.h` 作为公共类型；`frontend/` 15.3k 行被所有 core 共用（`inkling2_core.cpp:14-15/217`）。
3. **动态形状**：`src/models/inkling2/config.h:30-90` 全是运行期字段；executor 每次 plan/launch 读取（`:382-480/1520-1600/1650-1706/2370-2440`）。
4. **层型/loop**：`config.h:41-44` 的 `vector<bool> full_attention`、`:79-86` 的 `core/visits()`；executor 每 visit 判 `p.full`（`:2409`）。
5. **KV 格式分支**：`kv_format.cpp` 支持 mxfp8/int8/rk8v4/rk4v4/f16（`docs/inkling2.md:157-160`）；executor `:380-480`；`kv_codec.cuh`/`kv_planes.cu`。
6. **量化格式分支**：`GgmlType` 20 种（`ggml_bridge.h:22-45`）；`gguf_linear.cpp`/moe launcher 按类型 switch；本 artifact 只用 8 种（NVFP4/Q8_0/Q6_K/Q5_K/Q5_0/Q4_K/IQ4_XS/IQ4_NL）。
7. **投机三条路径**：Inkling core 同时保留 DSpark/DSpine/lookup（`:120-180`、`:594-720`），本产品只用 DSpark。
8. **专家驻留/EP/CPU**：executor 支持 device/host/disk、expert-parallel、CPU 专家（`plan_delivery`、`expert_peers`、`cpu_experts`、`guess_*`）；本机只用 device。
9. **KV 增长/弹性**：`GrowableRegion`/`growing`（`:104-120`、`:1368-1393`）；固定 65K 可去动态增长。
10. **API/工具/vision/grammar**：由 qwen3_5 frontend 提供（tool calls、structured output、vision 媒体预处理、chat template），删除即回归。
11. **上下文缓存**：泛型 `context_cache/*` + `ContextImageStore`；Inkling 只用 image store，hybrid 资源管理器为 qwen 服务。

## 5) 回归面与风险

- **回归面**：API/tool calls/vision/prefix reuse 全由共享 `qwen3_5/frontend` + `context_cache` 提供；裁共享层会直接回归。
- **删除模型**波及：`engine.cpp` variant/分支、`model_instance` 构造、CMake `sources.cmake`、`tests/models/*`、`tests/ops/*`。
- **构建裁剪入口**：`src/models/*/sources.cmake`；`ops/*` 各自 CMakeLists；`ninfer_kernels.dll` 的量化类型裁剪收益大，但需核对保留 kernel 符号与 device image。
- **常量折叠**破坏通用构建/测试；建议专用 profile（宏/独立 target），保留通用 target 作回归。
- **许可证/NOTICE**：NInfer Apache-2.0、Maya MIT、ggml MIT，裁剪时保留归属。
- **不要误删**：`HostKVArena`/`DiskKvBridge`/`paged_kv_cache` 等虽当前只有 qwen3_5 用，但正是目标 2 与 Phase 4 的可复用基础设施。

## 6) 未完成项

- **ops 依赖闭包未做**：只统计了直接 include（`gdn_*`/`sparse_moe` 等在 Inkling 处为 0），未计算 ops 之间的交叉依赖；**裁剪前必须补一次图分析**。
- "仅 qwen3_5 使用" ≠ "可以删"：需确认 Inkling 无传递依赖 + 未来复用计划。
- 未做构建裁剪实验：删除后的编译时间/二进制体积/测试回归都未实测。

## 7) 剥离优先级（四步）

1. **构建裁剪（低风险）**：删 `qwen4_exp`/`deepseek_v41`/`gemma4`/`flint` + 对应 runtime core + tests；engine 工厂只留 Inkling。
2. **规格固定（中风险）**：把 `TextConfig` 中 12 组形状编译期化，先做 visits/layer-types/heads/experts；专用 profile target，保留通用 target。
3. **裁 Inkling 内部未用路径（中高风险）**：DSpine、lookup、host/disk 专家、EP、KV 非 mxfp8 格式；保留 device 驻留 + mxfp8。
4. **qwen3_5 共享层内联（高风险、收益小）**：只有追求极致体积再做；必须保持 API/vision/prefix 行为。