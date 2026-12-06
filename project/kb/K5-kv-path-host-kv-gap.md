# K5・Inkling2 KV 路径与 host KV 缺口

> 证据等级：源码路径 + 启动日志（R1）；**未做 256K 长上下文实测**。
> 来源：R1-recon.md §E；`sources/ninfer-all-603a99ca/`、`sources/project-maya-v1.1.77/`。

## 现状：Inkling2 没有 live host KV

- Live KV 全部在显存：
  - `KvArea`（`GrowableRegion`，`.device = device`）— `src/models/inkling2/executor.cpp:104-120`；
  - full 层：每序列 × kv_heads × slots 的 codes/scales 平面（MXFP8 时 K/V 各两块）— `:438-480`；
  - sliding 层：ring + checkpoint（DeviceBuffer）— `:465-470`、`:950-962`；
  - history/staging 也是 DeviceBuffer — `:457-461`。
- Host 侧只有四类：
  1. **前缀/上下文镜像**：`save_image/load_image` 把设备 KV 拷进/拷出 runtime 提供的 host `pages`（`cudaMemcpyAsync` D2H/H2D）— `executor.cpp:3167-3246`；runtime 用 `ContextImageStore<SequenceImage>` — `src/runtime/engine/inkling2_core.cpp:637`；`SequenceImage` 仅存 position（`executor.h:111-113`）。启动日志 "context cache | host images 8.00 GiB | disk tier off" 即此层。
  2. DSpark 小 pinned host 缓冲（drafts/confidence）— `executor.cpp:970`、`:1178-1180`。
  3. token 的 pinned staging — `:510`、`:1875-1899`。
  4. vision 的 host 端 embeddings — `executor.h:115-120`。
- **`HostKVArena` / `DiskKvBridge` 仅服务 qwen3_5**：
  - `HostKVArena`：`src/core/host_kv_arena.h:18-34`（页布局）、`:197-278`（类）；
  - `host_kv_clamp.h:7-24`（WDDM 预算钳制）；
  - `DiskKvBridge`：`src/core/disk_kv_bridge.h:1-40`（磁盘 L3 前缀页存储）；
  - 调用方仅 `src/models/qwen3_5/program/*`：`program_impl.cpp:667`、`:694`、`:1227-1229`；`storage/context.cpp:550`；`transactions/commit.cpp:1206`；`prefix/host_layout.h:3`；`paged_kv_cache.cpp:5`。
  - **`src/models/inkling2/` 与 `inkling2_core.cpp` 对上述组件零引用。**

## 若要移植 host KV：五项缺失 + 可复用件

| 缺失 | 说明 | 可复用/参照 |
|---|---|---|
| 1. KV 非页化 | Inkling 的 `KvArea` 是每序列连续区域 + GrowableRegion，没有 `KVPageGeometry` 页表 | `HostKVArena` 的页布局/分配/recipe；qwen3_5 的 `HostKVExtentStore` |
| 2. 核只吃设备指针 | `kv_planes.cu`/`kv_codec.cuh` 无 host 指针或 staged-ring 读分支 | Maya 的 `off_src`/ring 思路 |
| 3. 无拷贝流水线 | 没有 copy stream + ring + event 的预取结构，也没有"验证窗口直读 PCIe" | Maya `ik2_main.cu:415-443`、`:1467-1487` |
| 4. 无策略/预算层 | 没有 `--kv-streaming/--kv-resident`，也没有"RAM 是否装得下"的 sizing | `host_kv_clamp` + `TransferWork` |
| 5. 图固定指针 | decode/verify 图要求稳定地址；流式 KV 需对 streamed visit 禁用图 | NInfer 已有 Windows host-expert 的 eager fallback 先例 |

## Maya 的流式 KV 设计（v1.1.77，`ik2_main.cu`，注意不是 `ik2_off.cu`）

- `--kv-streaming auto|on|off`、`--kv-resident N`：full-attention visit 的整段上下文 K/V 放 pinned host RAM（mapped），N 个 visit 留 VRAM（`src/ik2/ik2_main.cu:415-443`、`docs/INKLING2.md:304-313`）。
- 三个搬运面：prompt chunk 拷进 VRAM **staging pair**（借用 "swing" visit 的 VRAM）；token 用 **DMA 拷贝流** 把行搬进 2 槽 ring（`kKvRing=2`）先于注意力 kernel；verify 窗口直接 PCIe 原地读。
- **流式时关闭 CUDA Graph**（`:3380`）——与图路径天然冲突。
- auto 只在"KV 放不进显存"时启用（24 GB 卡约 352K 以上）。
- 前提：Maya KV 是每 visit 一段连续 `[pos][KV*D]` 数组，天然可分离。

## ROI 事实（本机）

- 65K 单路、MXFP8：启动日志 `mxfp8 KV 1754 MiB`；4080S 32GB 下 host KV 对当前主场景**无收益**。
- 只有 **256K+ 长上下文** 或 **8 路大上下文** 时才需要 host KV；因此 Phase 4 应排在 Phase 1/2 之后，首步做只读 ROI 测量（VRAM 缺口 vs PCIe 带宽）。
- Maya open PR #1208（INT8 Q8_32 streaming KV + Quest 64K–256K 稀疏注意力，已在 Inkling-2-Mini IQ4_XS 的 3060/3070 上验证）**未合并、不在 v1.1.77**，仅作方向参考。

## 陷阱

- 不要把 `host_kv_arena` 的存在误当成"Inkling 已有 host KV"；它只被 Qwen3.5 使用。
- 不要把 context-image 的 D2H/H2D 前缀镜像当成"流式 KV"；前者只在保存/恢复时整段拷贝。
- 流式 KV 与 CUDA Graph 互斥；任何方案要么按 visit 禁用图，要么把拷贝做进图（Maya 选择前者）。