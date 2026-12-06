STATUS: DONE

# R6 ops/core 依赖闭包分析

任务：补完 R3 挂起的裁剪前置——从 Inkling 真实根集做传递依赖闭包（模拟删除 qwen4_exp/deepseek_v41/gemma4/flint 及其 runtime core），产出可删/不可删/存疑清单、隐式依赖与裁剪顺序。
源码根：`E:/infer-build/handoff/inkling-engine-handoff-20261124/sources/ninfer-all-603a99ca/`

## 结论

1. **方法**：见"证据 1"。两层分析：①头文件 include 闭包（engine.cpp 虚拟剥掉四个家族 core 的 include）；②删除后"保留源码"扫描（含公共头 → ops 目录的显式映射）；③对 ops 做迭代删除（去掉一个目录后重扫，直到不动点）。**共两个场景**：
   - **A（任务基线）**：只删四个模型 + 四个 runtime core，qwen3_5 全量保留。
   - **B（更贴近"只服务 Inkling"）**：在 A 之上再把 qwen3_5 裁到 Inkling 闭包用到的共享文件（26 个）。
2. **A 结果（可删 ops）**：`hyper_connection`、`kv_stream`、`moe_route`、`ple_inject`、`qsa_indexer`、`sparse_attention`、`wrapper`。其余 23 个 ops 目录保留；**core 一个都不可删**（113 项全部被 Inkling 闭包或保留的 qwen3_5 引用）。
3. **B 结果（额外可删）**：`context_kv_materialize`、`dynamic_grouped_conv`、`gdn_gating_proj`、`linear_topk`；core 仅 `host_kv_clamp.h`（26 行，header-only）变为无引用——**建议仍保留**（host KV 复用件）。
4. **关键纠正（R3 判定错误/不完整）**：
   - `sparse_moe` **不是可删**：`qwen3_5/execution/expert_runtime.h → ops/sparse_moe/streamed_cpu.h`，且 `expert_runtime.cpp`、`ffn.cpp`、`ops/wrapper/sparse_moe.cpp` 都引用它。
   - `gdn_input_proj` **不可删**（A/B 都留）：`src/calibration/device_calibration.cu` + `ops/linear` + SM8X 兼容 stub 都引用它。
   - `models/dspine`（1,665 行）+ `ops/dspine` **当前必须留**：`inkling2/executor.cpp:16`、`inkling2/model.h:16` 直接 include `models/dspine`；`models/dspine/drafter.cpp` 经公共头 `ninfer/ops/dspine.h` 使用 `ops/dspine`。只有先删掉 Inkling 的 DSpine 支持，才能删这二者。
   - `ops/kernel` 在闭包内（`kv_cache` codec 链），R3 未提及；`launcher` 通过公共头（sampling/rmsnorm/rope…）被保留代码使用，不是仅 wrapper。
   - **calibration 是最大的 ops 耦合源**：`device_calibration.cu` 直接引入 `attn_input_proj`、`gdn_input_proj`、`gated_delta_net(=linear_attention)`、`linear`、`linear_add`、`linear_swiglu`、`rmsnorm(=launcher)`、`softmax_attention`。
5. **量级**：A 可减约 **65,256 行**（四个模型 39,809 + 四个 runtime core 13,944 + 可删 ops 11,503，含 wrapper 7,472）；B 再减 7,372 行 ops（≈72,628 行）。**不承诺编译时间/体积/性能收益**（未实测）。
6. **裁剪的真正前置**：光删四个模型几乎减不掉 ops；要减 ops 必须先处理 qwen3_5 专用代码、calibration、SM8X 兼容 stub、DSpine 四个耦合源。

## 证据

### 1) 工具与可重跑命令

- 脚本：`E:/推理引擎/docs/inkling-engine/tools/closure_analysis.py`（一次性图遍历；只读源码，只写本目录的 `closure.json`、`ops_table.md`）。
- 重跑：`python E:/推理引擎/docs/inkling-engine/tools/closure_analysis.py`
- 输出：`closure.json`（closure、ops/core 判定、CMake/test/bench 配对、迭代删除结果、公共头 provenance）；`ops_table.md`（下表）。

**根集（33 项）**：`src/models/inkling2/*` 全部、`inkling2_core.{cpp,h}`、`model_instance.{cpp,h}`、`engine.cpp`，以及共享 qwen3_5 头（`model.h`、`load.h`、`frontend/frontend.h`、`program/runtime_types.h`、`execution/parameters.h`、`execution/expert_runtime.h`、`expert_admission.h`、`measurement.h`）。

**factory 处理**：脚本对 `engine.cpp` 生成"虚拟删除"文本——剥掉 `runtime/engine/{qwen4_exp,deepseek_v41,gemma4,flint}_core.h` 及 `models/<family>/` 的 include（`virtual_text()`，脚本内可见）；工厂代码分支本身不影响 include 闭包，但真删时需按"证据 5"改代码。**不是**拿现状 engine.cpp 直接跑。

**保守假设**：include 写成相对/工程路径都能解析（`src/`、`include/`、`third_party/`、`apps/`、`tools/`）；`#if` 内的 include 也按无条件处理（过近似，只会多留、不会误删）。闭包内条件 include 为 0；全 src 仅 5 处（见证据 5）。

### 2) Inkling 头文件闭包规模

- 文件数 **216**；按区域：core 45、runtime 47、include 24、ops 33（common 13、kernel 1、kv_cache 9、linear 6、moe_experts 1、sparse_moe 1…）、artifact 7、text 4、inkling2 20、qwen3_5 26、models 根文件 6、models/dspine 4。
- **qwen3_5 在闭包内 26 个文件**（共享基础设施）；**models/dspine 4 个**（Inkling 的 DSpine 选项）。
- 未解析的引号 include：0。

### 3) ops 逐目录判定

> A = 删四个模型后；B = 再裁 qwen3_5 专用代码后。"可删"指 include/公共 API 层无保留引用，**仍需过 CMake/链接/测试三关**。

| 目录 | Inkling 闭包 | 引入者/依赖链 | A 删四模型 | B 再裁 qwen3_5 | CMake | tests/bench |
|---|---|---|---|---|---|---|
| attn_input_proj | 否 | public API: `calibration/device_calibration.cu` | 保留 | 保留 | sources.cmake | 9/3 |
| candidate_selector | 否 | public API: `models/dspine/drafter.cpp` | 保留 | 保留 | sources.cmake | 2/1 |
| common | 是 | closure: model_instance.cpp → ops/common/device_route.h | 保留 | 保留 | basic_sources | 20/3 |
| context_kv_materialize | 否 | public API: `qwen3_5/execution/draft.cpp` | 保留 | **可删** | sources.cmake | 1/1 |
| dspine | 否 | public API: `models/dspine/drafter.cpp` | 保留 | 保留 | sources.cmake | 1/0 |
| dynamic_grouped_conv | 否 | public API: `qwen3_5/execution/draft.cpp` | 保留 | **可删** | sources.cmake | 3/2 |
| gdn_gating_proj | 否 | public API: `qwen3_5/execution/gdn.cpp` | 保留 | **可删** | sources.cmake | 1/1 |
| gdn_input_proj | 否 | public API: `calibration/device_calibration.cu` | 保留 | 保留 | sources.cmake | 11/3 |
| hyper_connection | 否 | 无保留引用 | **可删** | **可删** | basic_sources | 3/1 |
| kernel | 是 | closure: kv_cache codec → paged_kv_address.cuh | 保留 | 保留 | none | 0/1 |
| kv_cache | 是 | closure: inkling2/kv_codec.cuh → kv_cache/row128_codec.cuh | 保留 | 保留 | sources.cmake | 15/0 |
| kv_stream | 否 | 无保留引用（只被 sparse_attention 引用，同删） | **可删** | **可删** | basic_sources | 1/0 |
| launcher | 否 | public API: calibration + 保留代码的 sampling/rmsnorm/rope 等 | 保留 | 保留 | basic_sources | 0/2 |
| linear | 是 | closure: inkling2/cpu_experts.cpp → ops/linear/gguf/ggml_bridge.h | 保留 | 保留 | sources.cmake | 65/4 |
| linear_add | 否 | public API: calibration（+SM8X stubs/ops linear） | 保留 | 保留 | sources.cmake | 13/9 |
| linear_attention | 否 | public API: calibration 的 gated_delta_net | 保留 | 保留 | sources.cmake | 0/1 |
| linear_pair | 否 | public API: `models/dspine/drafter.cpp` | 保留 | 保留 | sources.cmake | 3/2 |
| linear_swiglu | 否 | public API: calibration（+SM8X stubs） | 保留 | 保留 | sources.cmake | 16/8 |
| linear_topk | 否 | public API: `qwen3_5/execution/draft.cpp` | 保留 | **可删** | sources.cmake | 1/1 |
| moe_experts | 是 | closure: inkling2/cpu_experts.h → gguf_expert_cpu.h | 保留 | 保留 | basic_sources | 8/2 |
| moe_route | 否 | 无保留引用 | **可删** | **可删** | basic_sources | 2/0 |
| ple_inject | 否 | 无保留引用 | **可删** | **可删** | basic_sources | 2/0 |
| qsa_indexer | 否 | 无保留引用 | **可删** | **可删** | basic_sources | 2/1 |
| rmsnorm_rope | 否 | public API: `models/dspine/drafter.cpp` | 保留 | 保留 | sources.cmake | 2/1 |
| softmax_attention | 否 | public API: calibration | 保留 | 保留 | sources.cmake | 8/4 |
| sparse_attention | 否 | 无保留引用（kv_stream 依赖它，成对删） | **可删** | **可删** | basic_sources | 3/0 |
| sparse_moe | 是 | closure: qwen3_5/expert_runtime.h → streamed_cpu.h | 保留 | 保留 | sources.cmake | 4/1 |
| wrapper | 否 | 无保留 include；basic_sources 编译但无 kept 调用 | **可删** | **可删** | basic_sources | 0/0 |

- 迭代删除轮次：A 一轮（7 个目录同时可去）；B 一轮（11 个同时可去）。`gdn_gating_proj` 在 A 保留的唯一原因是 qwen3_5 `execution/gdn.cpp` 的公共 API 引用。

### 4) core 结论

- `src/core` 是**一个 CMake 静态库**（`ninfer_core`，113 个文件，`src/core/CMakeLists.txt` 的 `add_library(ninfer_core ...)`），不是 per-dir 目标；**include 闭包决定不了 .cpp/.cu 的删除**，删任何实现都要改 CMake 并过链接。
- Inkling 闭包直接使用 **45 个 core 头**；A 场景下 **113 项全部被引用**（Inkling 闭包或保留的 qwen3_5），**没有可删 core 文件**。
- B 场景仅 `src/core/host_kv_clamp.h`（26 行，header-only）失去引用；但它正是 host KV 的 WDDM 预算件，**建议保留**。
- 当前"只被 qwen3_5 使用、但应改造复用"的 core 头：`host_kv_arena.h`、`host_kv_clamp.h`、`disk_kv_bridge.h`、`disk_kv_store.h`、`paged_kv_cache.h`、`evictable_kv_pool/weight_pool.h`、`kv_loan.h`、`kv_expert_loan.h`、`gdn_replay_records.h`、`linear_attention_state.h`、`direct_storage_reader.h`、`file_read_queue.h`、`host_worker_pool.h`、`stage_plan/stage_link.h`、`transfer_work.h` 等（直接 include 统计：inkling=0，qwen3_5/qwen4_exp>0）。**不是可删清单**。

### 5) 非 include 的隐式依赖

**CMake（成对改动）**
- 模型：`src/models/CMakeLists.txt:20-23` 的 `include(qwen4_exp/loading_sources.cmake)`、`gemma4/sources.cmake`、`flint/sources.cmake`、`deepseek_v41/sources.cmake`；保留 16-19（qwen3_5）、24（inkling2）、25（dspine，若保留 DSpine）。
- runtime core：`src/runtime/CMakeLists.txt:51-59` 的 `ninfer_engine` 源列表，删除 `engine/qwen4_exp_core.cpp:52`、`gemma4_core.cpp:53`、`flint_core.cpp:54`、`deepseek_v41_core.cpp:56`，保留 `inkling2_core.cpp:55`。
- ops A 可删：`src/ops/basic_sources.cmake:75`（hyper_connection）、`:76-77`（ple_inject 两个）、`:78`（qsa_indexer）、`:79`（sparse_attention）、`:80`（kv_stream）、`:81`（moe_route）；wrapper 为 `:49-93` 的全部 `wrapper/*.cpp` 行。
- ops B 可删：`src/ops/CMakeLists.txt:29`（context_kv_materialize）、`:31`（dynamic_grouped_conv）、`:32`（gdn_gating_proj）、`:40`（linear_topk）的 `include(.../sources.cmake)`。
- `NINFER_COMPAT_PATH` 分支（非 Blackwell）会额外编译 `ops/nvfp4_sm86_stubs.cpp`、`ops/fp8_sm86_stubs.cpp`，它们包含 `attn_input_proj`/`gdn_input_proj`/`linear_add`/`linear_swiglu` 的公共头——这是这些目录在 A/B 保留的又一原因。

**工厂/注册表**
- `src/runtime/engine/engine.cpp`：`18-22` 四个 core include；`52-54` 家族判定串；`136-137`、`151`、`158`、`212-213` 家族条件；`525-536` `std::variant`/using 别名；`546-607` 五个家族构造分支；`794`/`803` frontend/capacity 三元；`817` `unique_ptr<...Instance>` 成员；`1308`/`1317`/`1325`/`1360` 引擎状态条件。
- `src/models/registry.h:9` 的 `enum class Architecture` 含全部家族；`src/models/registry.cpp:21-33` 的 `architecture_name` switch 需同步删家族。
- `apps/ngram_profile/main.cpp` 出现家族名（若保留 apps 需处理）。

**kernel DLL 符号**
- `src/ops/CMakeLists.txt:124-135`：`ninfer_kernels` 由 `ninfer_ggml_quants` 对象 + `WINDOWS_EXPORT_ALL_SYMBOLS` 组成，导出用 `ninfer_export_archive_instantiations(... "launch_small_t_i8_[a-z0-9]+" ...)` 从 `ninfer_small_t_i8` 归档按**正则**导出；**没有按模型名或量化类型的注册表**。
- 结论：删四个模型不影响 kernel DLL 符号；删 ops 目录才可能断符号，必须靠链接检查（没有源码级"符号表"可核对）。

**tests / bench（成对删）**
- `tests/models/{qwen4_exp,deepseek_v41,gemma4,flint}/` 整目录；grep 家族名命中文件数：qwen4_exp 31、deepseek_v41 8、gemma4 12、flint 9（含 tests 内互相引用，宜按目录删）。
- A 候选 ops 的 tests：`test_hyper_connection.cpp`、`test_kv_stream.cpp`、`test_moe_route.cpp`、`test_sparse_moe_route_network.cu`、`test_ple_inject.cpp`、`test_qsa_indexer.cpp`、`test_sparse_attention.cpp`；wrapper 无测试。
- B 候选 tests：`test_context_kv_materialize.cpp`、`test_dynamic_grouped_conv_prepare.cpp`、`test_linear_dynamic_grouped_conv_add.cpp`、`test_gdn_gating_proj.cpp`、`test_linear_topk.cu`。
- bench：候选目录均有 bench/ops 引用（如 `hyper_connection_bench.cu`、`qsa_indexer_bench.cu`、`rmsnorm_rope_bench.cu`），可选配对删。

**条件编译**
- 全 src 仅 5 处引号 include 在 `#if` 内：`core/expert_direct.cpp:34`、`ops/linear/q8/shapes/n2048_k16384.cu:4`、`ops/linear_attention/gated_delta_net/common.cuh:17-19`；**均不在 Inkling 闭包**。
- 脚本对条件 include 一律按生效处理（保守）；闭包内条件 include 为 0。

### 6) R3 纠正（逐条）

| R3 说法 | R6 结论 | 证据 |
|---|---|---|
| `sparse_moe` 可能可删 | **必须留** | `qwen3_5/execution/expert_runtime.h → ops/sparse_moe/streamed_cpu.h`；`expert_runtime.cpp`、`ffn.cpp`、`wrapper/sparse_moe.cpp` 引用 |
| `gdn_*` 可删 | **gdn_input_proj 留；gdn_gating_proj 仅 B 可删** | calibration 引 gdn_input_proj；gdn_gating_proj 仅 qwen3_5 execution/gdn.cpp + wrapper |
| `models/dspine` 1.7k 可删 | **当前必须留**（Inkling 支持 DSpine） | `inkling2/executor.cpp:16`、`inkling2/model.h:16` include models/dspine；`drafter.cpp` 用公共 `ninfer/ops/dspine.h` |
| `launcher` 只服务 wrapper | **必须留** | 保留代码公共头：sampling/rmsnorm/rope/logprob_topk 等均映射到 ops/launcher |
| 未提及 `ops/kernel` | **在闭包内，必须留** | kv_cache codec 链 → `ops/kernel/paged_kv_address.cuh` |
| 未提及 calibration 耦合 | **最大耦合源** | `device_calibration.cu` 引入 8 个 ops 公共头 |

### 7) 代码量（行数，含 .h/.cpp/.cu/.cuh）

- 四个模型：qwen4_exp 17,533 + deepseek_v41 9,094 + gemma4 8,397 + flint 4,785 = **39,809**。
- 四个 runtime core：3,830 + 3,595 + 3,405 + 3,114 = **13,944**。
- A 可删 ops：wrapper 7,472 + sparse_attention 1,039 + hyper_connection 1,051 + qsa_indexer 802 + ple_inject 406 + kv_stream 410 + moe_route 323 = **11,503**。
- B 额外 ops：linear_topk 3,766 + gdn_gating_proj 2,112 + context_kv_materialize 771 + dynamic_grouped_conv 723 = **7,372**。
- 合计：A ≈ **65,256** 行；B ≈ **72,628** 行（不含配对删除的 tests/bench；不含 core，core 无可删）。

## 未完成与原因

- **公共头 → ops 目录的映射是人工整理的表**（`PUBLIC_TO_DIR`，脚本内），不是自动推导；本次未映射项为 0，但可能漏别名。
- **未做链接级验证**：所有"可删"只过了 include/公共 API/CMake 清单/测试配对；symbol 引用、静态注册、模板实例化必须靠实际构建/链接确认。
- **未编译、未跑测试**（只读约束）；因此所有行数是源码统计，**不代表编译时间/二进制体积/性能**。
- **场景 B 的 qwen3_5 拆分较粗**：以"Inkling 闭包头文件"作为共享集合；真正的共享/专用拆分需逐文件审计 `loading/frontend/execution/program` 四个 sources.cmake。
- 未模拟"关掉 DSpine / 替换 calibration / 关 SM8X 兼容 stub"三个杠杆；它们会进一步放开 `candidate_selector`、`rmsnorm_rope`、`linear_pair`、`dspine`、`attn_input_proj`、`linear_attention` 等（需各自再跑闭包）。
- `NINFER_WINDOWS_KERNEL_DLL` 的导出是正则批量导出，源码层无法列出最终符号；只能链接验证。

## 建议下一步

1. **先做 A 场景裁剪（低风险）**：
   - 删四个模型目录 + 四个 runtime core（CMake 行见证据 5）+ `tests/models` 四目录；
   - 删 A 的 7 个 ops 目录 + `basic_sources.cmake:49-93(wrapper)/75-81` + 对应 tests/bench；
   - 改 engine 工厂/registry（证据 5 的行号）；
   - 以"全量构建 + 现有测试链接"作为门，不承诺时间/体积。
2. **再评估 B 场景**：需要先把 qwen3_5 的 `loading/frontend/execution/program` 四个 CMake 源清单拆成"共享/专用"，并确认 `program/runtime_types.h`、`execution/parameters.h`、`expert_runtime.h` 等共享头不连带专用实现；然后删 B 的 4 个 ops + `ops/CMakeLists.txt:29/31/32/40`。
3. **可选杠杆各立小任务**：
   - DSpine 关闭 → 复核 `models/dspine`、`ops/dspine`、`candidate_selector`、`rmsnorm_rope`、`linear_pair`；
   - calibration 改为预置 profile → 复核 `attn_input_proj`、`gdn_input_proj`、`linear_attention`、`softmax_attention`；
   - 关 SM8X 兼容 stub → 复核 `attn_input_proj`、`gdn_input_proj`、`linear_add`、`linear_swiglu`。
4. **core 暂不动**：`ninfer_core` 是单库，删文件收益小、链接风险高；`HostKVArena`/`DiskKvBridge`/`paged_kv_cache` 等保留作 host KV 复用。
5. 每次裁剪后重跑 `closure_analysis.py`，把 `closure.json` 作为新基线；不要手改旧结论。