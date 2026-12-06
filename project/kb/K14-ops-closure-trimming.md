# K14・剥离依赖闭包与裁剪前置

> 证据等级：R6 脚本遍历（只读源码）+ R3 纠正；**未编译、未链接、未跑测试**。
> 来源：`reports/R6-ops-closure.md`；脚本 `docs/inkling-engine/tools/closure_analysis.py`。

## 1) 方法（可重跑）

- 脚本：`docs/inkling-engine/tools/closure_analysis.py`；重跑：
  `python E:/推理引擎/docs/inkling-engine/tools/closure_analysis.py`
- 两层：
  1. **头文件 include 闭包**：根集 = `src/models/inkling2/*` + `inkling2_core.*` + `model_instance.*` + `engine.cpp` + 共享 qwen3_5 头；对 `engine.cpp` 做"虚拟删除"——剥掉四家族 core 的 include（不拿现状 engine.cpp 直接跑）。
  2. **保留源码扫描 + 迭代删除**：删四模型后扫描所有保留源码的 include；公共头 `ninfer/ops/X.h` 按人工表映射到 `src/ops/X`；对 ops 做"去掉一个目录→重扫→直到不动点"的迭代。
- 保守假设：`#if` 内 include 一律按生效处理（只会多留）；未解析引号 include 为 0。

## 2) 两场景结果

| 场景 | 删除内容 | 可删 ops | 可删 core | 代码量 |
|---|---|---|---|---|
| **A** | 四模型 + 四 runtime core | `hyper_connection`、`kv_stream`、`moe_route`、`ple_inject`、`qsa_indexer`、`sparse_attention`、`wrapper` | **0**（113 项全被引用） | ≈ **65,256 行** |
| **B** | A + qwen3_5 裁到 26 个共享文件 | 再加 `context_kv_materialize`、`dynamic_grouped_conv`、`gdn_gating_proj`、`linear_topk` | 仅 `host_kv_clamp.h`（26 行，建议保留） | ≈ **72,628 行** |

- core 是**单个 `ninfer_core` 静态库**（`src/core/CMakeLists.txt`，113 文件）；include 闭包决定不了 .cpp/.cu 的删除，删任何实现都要改 CMake + 链接验证。
- A 行数 = 四模型 39,809 + 四 core 13,944 + ops 11,503（含 wrapper 7,472）；B 再加 ops 7,372。

## 3) 对 R3 的六条纠正

1. **`sparse_moe` 不是可删**：`qwen3_5/execution/expert_runtime.h → ops/sparse_moe/streamed_cpu.h`；`expert_runtime.cpp`、`ffn.cpp`、`wrapper/sparse_moe.cpp` 引用。
2. **`gdn_input_proj` 不可删**：`calibration/device_calibration.cu` + `ops/linear` + SM8X 兼容 stub 都引用。
3. **`models/dspine` 必留**：`inkling2/executor.cpp:16`、`inkling2/model.h:16` 直接 include；`models/dspine/drafter.cpp` 经 `ninfer/ops/dspine.h` 用 `ops/dspine`。只有先删 Inkling 的 DSpine 支持才能删。
4. **`launcher` 必留**：不是仅 wrapper——保留代码的 sampling/rmsnorm/rope/logprob_topk 等公共头都映射到 ops/launcher。
5. **`ops/kernel` 在闭包内**：`kv_cache` codec 链 → `ops/kernel/paged_kv_address.cuh`。
6. **`calibration` 是最大 ops 耦合源**：`device_calibration.cu` 直接引入 8 个 ops 公共头（attn_input_proj、gdn_input_proj、gated_delta_net=linear_attention、linear、linear_add、linear_swiglu、rmsnorm=launcher、softmax_attention）。

## 4) 四个耦合源（不先处理，删四模型几乎减不掉 ops）

| 耦合源 | 锁住的 ops/模型 | 处理方式 |
|---|---|---|
| qwen3_5 专用代码（program/execution/state） | 大量 ops（context_kv_materialize、dynamic_grouped_conv、gdn_gating_proj、linear_topk 等） | 把 qwen3_5 CMake 源拆"共享/专用"，只留共享头 + Inkling 闭包文件（场景 B） |
| calibration（device profiles） | attn_input_proj、gdn_input_proj、linear_attention、softmax_attention、linear_add、linear_swiglu、launcher、linear | 改用预置 profile / 裁剪 calibration 的重编译路径 |
| SM8X 兼容 stub（`NINFER_COMPAT_PATH` 下 nvfp4/fp8 stubs） | attn_input_proj、gdn_input_proj、linear_add、linear_swiglu | 明确 sm89 目标后关 compat path（需确认无符号需求） |
| DSpine（Inkling 的 `--spec dspine` 选项） | models/dspine、ops/dspine、candidate_selector、rmsnorm_rope、linear_pair | 产品决定不做 DSpine 后，删分支 + 目录 |

## 5) kernel DLL 与符号

- `ninfer_kernels`（`src/ops/CMakeLists.txt:124-135`）由 `ninfer_ggml_quants` 对象 + `WINDOWS_EXPORT_ALL_SYMBOLS` 组成，导出用 `ninfer_export_archive_instantiations(... "launch_small_t_i8_[a-z0-9]+")` 按**正则**批量导出；**没有按模型名/量化类型的注册表**。
- ⇒ 删四个模型**不影响** kernel DLL 符号；删 ops 目录才可能断符号，**必须链接验证**，不能只看 include。

## 6) 裁剪顺序（安全度排序）

1. **A 场景**（低风险）：删四模型 + 四 runtime core + `tests/models` 四目录 + A 的 7 个 ops + 对应 CMake/test/bench 行；改 engine 工厂/registry。
2. **B 场景**（中风险）：拆 qwen3_5 共享/专用源清单，再删 4 个 ops + `ops/CMakeLists.txt` 对应 include；重新跑闭包脚本。
3. **可选杠杆**（各自单独立项 + 重跑闭包）：关 DSpine、换 calibration、关 SM8X compat stub。
4. **core 暂不动**：单库、删文件收益小、链接风险高；`HostKVArena`/`DiskKvBridge`/`paged_kv_cache` 等保留作 host KV 复用。

## 7) 主脑结论（必须保留）

- **剥离 ≠ 提速**：删掉的是**本来就不被调用的代码**，运行性能收益接近 0。
- 裁剪的真实价值：**维护面缩小、编译迭代更快、二进制更小**，以及**为特化扫清道路**。
- 性能来自：常量折叠、去动态分发、专用核、宿主开销消除（K13 的分层），**不来自删除**。
- **未实测：不承诺任何时间/体积数字。**

## 8) 未完成

- 链接级未验证（symbol/模板实例化/静态注册）。
- 公共头 → ops 目录映射是人工表（本次未映射项为 0，但可能漏别名）。
- B 场景的 qwen3_5 拆分较粗（以 Inkling 闭包文件为共享集合）。
- 未模拟 DSpine/calibration/compat stub 三个杠杆；它们会进一步放开 ops 清单。