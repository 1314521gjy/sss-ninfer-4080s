STATUS: DONE

# W2 · 私有仓库 inkling-engine + MoE 核落点 + ptxas 寄存器实测

窗口：云端 Worker（W2）。执行日期 2026-11-24。
硬约束遵守情况：全程**未跑任何 GPU workload**（未启引擎、未加载模型、未跑推理）；只用了 nvcc/ptxas/cuobjdump（编译期工具，不占卡）。未修改 `E:/infer-build/handoff/**` 与 `E:/infer-build/sources/**`（只读）。

---

## 子任务 1：私有仓库 `inkling-engine`

### 1.1 账号确认

本机 **没有 gh CLI**（`gh: command not found`；`C:/Program Files/GitHub CLI`、`E:/tools`、`where gh` 均无）。改用 GitHub API（Qoder 内置 GitHub MCP）确认账号：

```
mcp__GitHub__get_me →
{"login":"1314521gjy","id":299195089,"name":"沈三殊","created_at":"2026-07-02T15:51:33Z","owned_private_repos":3}
```

### 1.2 仓库

- 先查同名仓：`search_repositories(query="user:1314521gjy inkling-engine")` → `total_count: 0`；再列全部 11 个仓无同名 → 创建。
- 创建：`create_repository(name="inkling-engine", private=true, autoInit=false)` → `https://github.com/1314521gjy/inkling-engine`（id 1469983585）。
- 复核：`search_repositories("repo:1314521gjy/inkling-engine")` → `"private": true` ✔。

### 1.3 工作目录与内容（`E:/infer-build/inkling-engine/`，新建）

| 内容 | 来源 | 说明 |
|---|---|---|
| ninfer-all 源码（3442 文件） | `E:/infer-build/sources/ninfer-all-603a99ca-src/` | 与 handoff 副本**逐字节相同**（见证据 E1-1）；Apache-2.0 `LICENSE` 与全部原版权头保留 |
| NOTICE | 新建 | 记 iamwavecut/ninfer-all `603a99ca…` / release `2026-11-24.1` / Apache-2.0；Maya `mw00/project-maya` v1.1.77 / MIT（Copyright (c) 2026 Peasant Smith and the Project Maya contributors）；ggml / MIT（2023-2026 The ggml authors）；其余 bundled 三方库许可证位置 |
| Maya 参考摘录 `reference/maya/`（8 文件，1.1 MB） | `handoff/.../research/maya-ninfer-research/` | 仅摘录（maya-INKLING2.md、maya-ik2-*.cu、ninfer-inkling*.* 等），**未拷整个 Maya 源码树** |
| 项目文档 `project/`（OPS + kb 15 + reports + tools） | `E:/推理引擎/docs/inkling-engine/` | 见 §1.6 一处路径偏差说明 |
| README.md | 新建 | 项目目标（只服务 Inkling-2-Mini）、底座 provenance、许可证与仓库策略 |
| README.upstream.md | 上游 `README.md` 原件 | 根 README 被项目 README 占用，上游原文逐字节保留（64597 B） |

上游 provenance 已独立核实（不是照抄任务描述）：
```
mcp__GitHub__get_commit(iamwavecut/ninfer-all, 603a99caeeb7a258bf02fc5f029fb808bf01625c)
→ 2026-11-24T00:43:38Z, "Merge pull request #450 … Inkling 2: read llama.cpp's mainline DSpark drafter"
mcp__GitHub__get_latest_release(iamwavecut/ninfer-all)
→ tag "2026-11-24.1", name "NInfer 2026-11-24.1", body: "Native builds from 603a99ca…"
```

### 1.4 `.gitignore`

上游 `.gitignore` 保留，另追加项目段（全部为任务要求项）：`*.ninfer` `*.strata` `*.gguf` `*.safetensors` `*.exe` `*.dll` `*.lib` `*.aria2` `*.part` `tokenizer.json` `vocab.json` `merges.txt`（`__pycache__/`、`build/` 上游已有）。
**例外**：上游 `*.log` 规则会吞掉证据日志，追加 `!project/tools/*.log`。
`git check-ignore --no-index` 逐项验证 14 条全部 `IGNORED`（见证据 E1-4）。

### 1.5 push 前硬门（全部通过）

- 文件数 **3485**（3442 源码 + 33 项目文档 + README.md/NOTICE/README.upstream.md + reference/maya 8）。
- **最大 10 个文件**（字节，`git ls-files` + stat）：

| 大小 | 文件 |
|---|---|
| 11.37 MB | tools/freq_corpus/fixtures/ranking/ranking.train.counts.i64 |
| 11.37 MB | tools/freq_corpus/fixtures/ranking/ranking.heldout.counts.i64 |
| 11.37 MB | tools/freq_corpus/fixtures/ranking/accept.heldout.counts.i64 |
| 2.25 MB | third_party/utf8proc/utf8proc_data.c |
| 1.08 MB | examples/cli/messages/long_niah_256k.json |
| 0.91 MB | third_party/nlohmann/json.hpp |
| 0.75 MB | third_party/cpp-httplib/httplib.h |
| 0.54 MB | examples/cli/messages/long_niah_128k.json |
| 0.49 MB | src/models/expert_profiles/builtin.inc |
| 0.48 MB | src/runtime/engine/device_profiles.json |

  单文件最大 11.37 MB < 50 MB ✔（全部是上游数据/测试 fixture 与头文件，非权重）。
- **无权重/模型/二进制**：对全部 3485 个入仓文件做魔数扫描（首 8 字节），`MZ`/`ELF`/`GGUF` 命中 **0**；仅有 4 个上游媒体测试夹具（MP4 族：temporal_events.mp4 25.8 KB、h264-aac.mp4 4.9 KB、hevc.mov 3.4 KB、mpeg4.mp4 1.2 KB）。
- 扩展名全表无 `exe/dll/lib/bin/so/o/safetensors/ninfer/strata/gguf`。
- 项目文档密钥扫描（`ghp_`/`github_pat_`/`sk-`/`AKIA`/`xox`）**0 命中**。

### 1.6 入仓结果

- 首 commit：**`798f2225808da7667d500e87e9b8749d0805a8d9`**（message：`Initial import: NInfer inkling2 fork at 603a99ca plus project docs`）。
- push：`git push -u origin main` → `* [new branch] main -> main`；远端复核 `list_branches` → `main @ 798f2225808da7667d500e87e9b8749d0805a8d9` ✔。
- 体量：入仓工作树合计 **96,285,407 B（91.8 MiB）**；本地 `.git` **30 MB**（`du -sh .git`）。
- **披露的偏差（3 项）**：
  1. 项目文档放在顶层 **`project/`** 而不是字面 `docs/`：上游源码树已有 `docs/`（含 113 个上游文档），合并会污染"逐字节拷贝"的上游树。已用 md5 树比对确认 `docs/` 与上游快照**逐字节一致**（`DOCS PRISTINE`）。如需严格按原文可后续 `git mv project docs-project`。
  2. 根 `README.md` 用项目 README 覆盖，上游原文保留为 `README.upstream.md`（逐字节，64597 B）。
  3. 仓库内 `project/` 是**推送时刻快照**；本报告完成后会再同步一次（第二次 commit）。

---

## 子任务 2：定 MoE 核落点（只读）

### 2.1 artifact 头（只读文件头，未加载权重）

文件：`E:/infer-build/dl/inkling2-mini-recovery/04-ninfer-v3-ud-iq4-xs/Inkling-2-Mini-UD-IQ4_XS-ninfer-v3.ninfer`（16,595,277,824 B）。
布局：偏移 0 起 magic `NINFER`（`4e494e464552`），偏移 8 的 u32 LE = **282,592** = 头 JSON 长度，头 JSON 从偏移 32 开始。解析结果：

```
hidden_size = 2304
intermediate_size (MoE 宽度) = 1152   (config.cpp:99 直接读取 "intermediate_size" 作为 moe_intermediate_size)
num_hidden_layers = 24, n_routed_experts = 128, num_experts_per_tok = 8
```

MoE 权重张量（bindings `text/layers/<L>/moe/gate_up` 与 `/moe/down`，shape = [rows, k]）：

| 部分 | 形状 | 逐层格式统计 |
|---|---|---|
| gate_up | (294912, **2304**) | gguf_nvfp4 ×20，(q5_k ×2, q4_k ×1, iq4_xs ×1) |
| down | (294912, **1152**) | gguf_nvfp4 ×20，(q5_0 ×3, iq4_nl ×1) |

294912 = 128 专家 × 2304 行；gate_up 每专家 2304 行 = 2×1152（gate+up 并排父张量），与 `executor.cpp:1662` 的 `MoeTable gate_up{…, 2*width, hidden, …}` 一致；`down` 的 `k` = width = 1152（`executor.cpp:1664`）。

### 2.2 核选择判定（实测 = 代入真实 k 的常量条件）

选择条件 `src/ops/linear/gguf/ggml_bridge_vec.cuh:1596-1597`：
```cpp
if constexpr (kSpreadForm<type>) {                 // :778  type != Q2_K && != IQ2_XS
    if ((args.k / 32) % 32 != 0) {                 // :1597
        ... moe_rows_kernel / moe_rows1_kernel ...  // :1601-1605
```
- gate_up：k = 2304 → 2304/32 = 72 → 72 % 32 = **8 ≠ 0**
- down：k = 1152 → 1152/32 = 36 → 36 % 32 = **4 ≠ 0**

两种投影都**命中 `moe_rows_kernel`**（t == 1 时同支路的专用 `moe_rows1_kernel`，`:1600-1604`）。本 artifact 的 7 种专家量化类型（NVFP4/Q5_K/Q4_K/IQ4_XS/Q5_0/IQ4_NL）全部满足 `kSpreadForm`（排除项只有 Q2_K、IQ2_XS）。

结论：**inkling2 走的是 ≈7T 寄存器档的 `moe_rows_kernel`，不是 ≈14T 的 `moe_kernel`**；扩行改造落点 = `moe_rows_kernel`（`ggml_bridge_vec.cuh:1284-1458`，R=4 行/次、`acc[4][T]`）。
补充：`moe_vector_product` 恒以 `fused=false` 调用（`ggml_bridge.cu:987-1008`，第 1007 行 `moe_launcher(type)(args, max_active, chunk, false, stream)`；inkling2 调用点 `executor.cpp:1685/1691/2617/2620`）。Cooperative 只对 Q4_K/Q6_K 可能开启（`:2391-2410`），4080S profile 里 `gguf_moe_vector/q4_k = [[1,"cooperative"],[8,""]]`，即仅宽度 1 走 cooperative（且宽度 1 走 `moe_rows1_kernel`），宽度 2–8 为 scalar。

---

## 子任务 3：ptxas 真实寄存器实测

### 3.1 探针与方法

- 探针源码：`project/tools/w2_moe_regs_probe.cu`（仓库内同路径；另有一份 md5 相同的编译副本在 `E:/tmp-w2probe/probe.cu`）。
  内容 = `#include "ggml_bridge_vec.cuh"` + 对 `moe_rows_kernel`、`moe_rows1_kernel`、`moe_kernel` 的显式模板实例化（types × T × Cooperative），**无 main、不运行**。
- 编译（只编译，绝不执行产物）：nvcc 13.3.33，`-std=c++20 --extended-lambda -arch=sm_89 -Xcudafe=--diag_suppress=177`，`-ptx` 后用 `ptxas -arch=sm_89 -v`；再 `cuobjdump -res-usage` 交叉验证。参考命令（批处理，MSVC 14.51 VS18 vcvars64）：
  ```
  nvcc -std=c++20 --extended-lambda -arch=sm_89 -I src -I include
       -I third_party/ggml-quants/include -I third_party/ggml-quants/src -I src/ops/linear/gguf
       -ptx -o probe.ptx probe.cu
  ptxas -arch=sm_89 -v -o probe.cubin probe.ptx
  cuobjdump -res-usage probe.cubin
  ```
- 原始输出存档：`project/tools/w2_ptxas_sm89.log`（ptxas -v 全文）、`project/tools/w2_ptxas_table.txt`（解析表）。
- 保真度：PTX 中 34 个 kernel 均带 `.maxntid 128, 1, 1`（与 `__launch_bounds__(kVecWarps*32)` 一致）；生产未用 `-maxrregcount`、未开 fast-math，无 RDC —— 与探针一致。
- **smem：全部 0**。`moe_rows_kernel` 唯一的 `__shared__` 是可选解码表 `table[kTable]`，上述 7 种类型的 `kTableWords = 0`，该数组被编译器整段消除；`cuobjdump` 全部 `SHARED:0`。

### 3.2 主表：`moe_rows_kernel<type, T, Fused=false, Cooperative=false>`（inkling2 的真实路径）

| 类型 | T | registers/thread | stack frame | spill stores | spill loads | 寄存器限 blocks/SM※ |
|---|---|---|---|---|---|---|
| NVFP4 | 1 | 64 | 8 B | 4 B | 4 B | 8 |
| NVFP4 | 2 | 64 | 0 | 0 | 0 | 8 |
| NVFP4 | 4 | 96 | 0 | 0 | 0 | 5 |
| **NVFP4** | **8** | **144** | **0** | **0** | **0** | **3** |
| **NVFP4** | **16** | **246** | **0** | **0** | **0** | **2** |
| NVFP4 | 32 | 255 | 552 B | 744 B | 1780 B | 2 |
| Q8_0 | 1 | 64 | 8 B | 4 B | 4 B | 8 |
| Q8_0 | 2 | 64 | 0 | 0 | 0 | 8 |
| Q8_0 | 4 | 78 | 0 | 0 | 0 | 6 |
| **Q8_0** | **8** | **127** | **0** | **0** | **0** | **4** |
| **Q8_0** | **16** | **238** | **0** | **0** | **0** | **2** |
| Q8_0 | 32 | 255 | 528 B | 772 B | 1844 B | 2 |
| Q4_K | 8 | 128 | 8 B | 4 B | 4 B | 4 |
| Q4_K | 16 | 242 | 0 | 0 | 0 | 2 |
| Q5_K | 8 | 128 | 8 B | 8 B | 16 B | 4 |
| Q5_K | 16 | 242 | 0 | 0 | 0 | 2 |
| Q5_0 | 8 | 128 | 0 | 0 | 0 | 4 |
| Q5_0 | 16 | 242 | 0 | 0 | 0 | 2 |
| IQ4_XS | 8 | 128 | 8 B | 4 B | 4 B | 4 |
| IQ4_XS | 16 | 240 | 0 | 0 | 0 | 2 |
| IQ4_NL | 8 | 127 | 0 | 0 | 0 | 4 |
| IQ4_NL | 16 | 238 | 0 | 0 | 0 | 2 |

※ blocks/SM 为**推算**：Ada 每 SM 65536 个 32-bit 寄存器 ÷ (128 线程 × regs)，向下取整；未叠加 block/thread 上限（128 线程×12 = 1536 线程上限不会先触发）。

### 3.3 附表 A：`moe_rows1_kernel<type, Cooperative>`（t == 1 的实际路径）

| 类型 | Cooperative | regs | stack | spill st | spill ld |
|---|---|---|---|---|---|
| NVFP4 | false | 64 | 8 B | 4 B | 4 B |
| Q8_0 | false | 48 | 0 | 0 | 0 |
| Q4_K | false | 64 | 0 | 0 | 0 |
| Q4_K | **true** | 72 | 8 B | 8 B | 8 B |
| Q5_K | false | 70 | 0 | 0 | 0 |
| Q5_0 | false | 56 | 0 | 0 | 0 |
| IQ4_XS | false | 72 | 0 | 0 | 0 |
| IQ4_NL | false | 56 | 0 | 0 | 0 |

### 3.4 附表 B：对照组 `moe_kernel<type,T,false,false>`（inkling2 **不走**的 row-major 核）

| 类型 | T | regs | stack | spill st | spill ld |
|---|---|---|---|---|---|
| NVFP4 | 8 | 166 | 0 | 0 | 0 |
| NVFP4 | 16 | 255 | 24 B | 20 B | 36 B |
| Q8_0 | 8 | 164 | 0 | 0 | 0 |
| Q8_0 | 16 | 254 | 0 | 0 | 0 |

### 3.5 判断

1. **"T=8 已寄存器溢出"对 inkling2 不成立（该前提属别的核）**。`ggml_bridge_vec.cuh:2347-2348` 的注释位于 `moe_decode_up_launch`（`:2341`，qwen4_exp/DSpark decode 的 up 核，3 次 slice 全展开），其 chunk switch 最高只到 4、**没有 case 8**。inkling2 的真实核 `moe_rows_kernel` 在 T=8：NVFP4 **144 regs / 0 spill**，Q8_0 **127 / 0**，Q4_K/Q5_K/IQ4_XS 仅 4–16 B 的标量溢出（一个变量进出栈），Q5_0/IQ4_NL **0**。
2. **T=16 实测不溢出，溢出量 = 0**：7 种专家类型全部 238–246 regs、0 B stack、0 B spill。这是**实测**（探针显式实例化了 T=16 模板），不是外推。
3. T=16 的真实代价是**占用率**而非溢出：NVFP4 寄存器限 blocks/SM 由 3 降到 2（常驻 warp 12→8），Q8_0 由 4 降到 2（16→8）。对带宽流式核，这是延迟隐藏能力下降，必须用 ABBA 实测净收益（不属本任务）。
4. **寄存器墙在 T=32**：255 regs（封顶）+ 528–552 B stack + 744–772 B spill stores + 1780–1844 B spill loads。即"扩到 16 可行、扩到 32 硬撞墙"。
5. 旁证：若 inkling2 命中 `moe_kernel`，T=16 就已经溢出（NVFP4 20/36 B @255 regs）；因为实际命中 `moe_rows_kernel`，扩到 16 才是"零溢出"的。这与子任务 2 的落点判定互为印证。

---

## 结论

1. 私有仓 **`https://github.com/1314521gjy/inkling-engine`** 已建（private，账号 `1314521gjy`/299195089），首 commit **`798f2225808da7667d500e87e9b8749d0805a8d9`**，3485 文件、91.8 MiB，最大单文件 11.37 MB，无任何权重/PE/ELF/GGUF（仅 4 个 KB 级 MP4 测试夹具）。NOTICE/README/LICENSE/上游版权头齐全，provenance（commit 603a99ca + release 2026-11-24.1）已用 API 独立核实。
2. inkling2 的 MoE 两个投影 k = 2304（gate_up）与 1152（down），`(k/32)%32` = 8 与 4，均 ≠ 0 ⇒ **命中 `moe_rows_kernel`（≈7T 档），不是 `moe_kernel`（≈14T 档）**。扩行改造落点是 `moe_rows_kernel`（`ggml_bridge_vec.cuh:1284-1458`），host ABI/共享内存/`kDecodeTokens` 的"8"仍要一起改。
3. ptxas 实测（sm_89, CUDA 13.3.33）：`moe_rows_kernel` 在 T=8 **零溢出**（NVFP4 144 regs、Q8_0 127），T=16 **零溢出**（238–246 regs），T=32 撞墙（255 regs + 0.5 KB 栈 + 1.8 KB spill loads）。"T=8 已溢出"的注释属于 `moe_decode_up`（qwen4 路径），不适用于 inkling2。
4. 结论对路线的含义：扩到 16 行在寄存器层面**无需重构分块**即可放下；主要代价是 NVFP4 常驻 blocks/SM 3→2（warp 12→8）。若目标是 ≥32 行才必须改 `acc[R][T]` 分块。

## 证据

- **E1-1 源码树逐字节相同**（handoff vs sources）：两棵树各 3442 文件、94,618,110 B；`find -exec md5sum | sort -k2` 清单 `diff -q` 无差异 → `TREES IDENTICAL`，清单 md5 `828a1663e29da00253b10caa2cedc848`。
- **E1-2 仓库**：`create_repository` → `https://github.com/1314521gjy/inkling-engine`；`list_branches` → `main @ 798f2225808da7667d500e87e9b8749d0805a8d9`；`search_repositories("repo:1314521gjy/inkling-engine")` → `"private": true`。
- **E1-3 上游 provenance**：`get_commit(iamwavecut/ninfer-all, 603a99ca…)` → 2026-11-24T00:43:38Z，"Merge pull request #450 … Inkling 2: read llama.cpp's mainline DSpark drafter"；`get_latest_release` → tag `2026-11-24.1`，body 明写 builds from `603a99ca…`。
- **E1-4 .gitignore**：`git check-ignore --no-index` 对 `weight.ninfer/model.strata/m.gguf/w.safetensors/a.exe/b.dll/c.lib/d.aria2/e.part/__pycache__/x.pyc/build/x/tokenizer.json/vocab.json/merges.txt` 14 项全部 `IGNORED`。
- **E1-5 无二进制/权重**：全 3485 文件首 8 字节魔数扫描，`MZ/ELF/GGUF` 命中 0，仅 4 个 MP4 族媒体夹具（25.8/4.9/3.4/1.2 KB）。
- **E1-6 最大文件**：见 §1.5 表（`git ls-files` + `stat`），max 11.37 MB。
- **E2-1 artifact 头**：python 读 32 B 前缀 + 282,592 B JSON → `magic b'NINFER' header_bytes 282592`；`hidden_size 2304 / intermediate_size 1152 / 24 layers / 128 experts / top_k 8`；gate_up (294912,2304) 20×nvfp4 + 2×q5_k + q4_k + iq4_xs；down (294912,1152) 20×nvfp4 + 3×q5_0 + iq4_nl。
- **E2-2 核选择**：`ggml_bridge_vec.cuh:778`（kSpreadForm）、`:1596-1597`（`(args.k/32)%32 != 0`）、`:1600-1605`（moe_rows1 / moe_rows 分支）、`:1618-1633`（chunk ∈ {1,2,4,8}）；`executor.cpp:1662-1664`（MoeTable k = hidden / width）、`:1678`（chunk 阶梯）、`:1685/:1691/:2617/:2620`（moe_vector_product 调用）；`config.cpp:99`（intermediate_size → moe_intermediate_size）、`:141`（%32 校验）。
- **E3-1 ptxas**：`project/tools/w2_ptxas_sm89.log`（34 个 entry function 的 `Function properties … bytes stack frame, … bytes spill stores, … bytes spill loads` 与 `Used N registers` 原样输出）。关键行：`moe_rows_kernel<NVFP4,8>` = `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads / Used 144 registers`；`<NVFP4,16>` = `0/0/0, 246`；`<NVFP4,32>` = `552 bytes stack frame, 744/1780, 255`。
- **E3-2 cuobjdump 交叉验证**：`cuobjdump -res-usage probe.cubin` 逐 kernel `REG:<n> STACK:<n> SHARED:0` 与 ptxas 完全一致（例：`moe_kernel<Q8_0,16> REG:254`、`moe_rows_kernel<IQ4_XS,8> REG:128 STACK:8`）。
- **E3-3 PTX 约束保真**：`grep -c "maxntid 128" probe.ptx` = **34**，与 34 个显式实例化的 entry function 一一对应（`.maxntid 128, 1, 1` 来自 `__launch_bounds__(kVecWarps*32)`）。
- **E3-4 注释归属**：`ggml_bridge_vec.cuh:2341` `void moe_decode_up_launch(...)`；`:2347-2348` "Eight columns at once spill …"；同函数 chunk switch 仅 1/2/4（无 8）。inkling2 不调用它（`moe_decode_*` 属 qwen4_exp 路径，见 K15 §1）。
- **E3-5 生产配置一致性**：`ggml_bridge_vec.cuh:2391-2410`（fused=false 分支、Q4_K/Q6_K 才可能 cooperative）；`device_profiles.json` RTX 4080 SUPER 条目 `gguf_moe_vector/q4_k = [[1,"cooperative"],[8,""]]`（宽度 2–8 scalar）。

## 未完成与原因

1. **编译器版本差异**：本机新树配方只有 CUDA 13.3.33（K7），官方 release 用 12.9。寄存器数字是 **CUDA 13.3.33 实测**；ptxas 12.9 下可能有小幅差异（未测，不假设）。
2. **`project/` vs `docs/`**（§1.6 偏差 1）：为保住上游 `docs/` 逐字节一致，项目文档放顶层 `project/`；若主脑要求字面路径可一条 `git mv` 调整。
3. **T=16 的实际收益与占用率代价未测**：本任务只测编译期寄存器；运行期 A/B（尤其带宽受限核上 warp 12→8 的代价）需要 GPU 工作负载，本窗口被禁止，属后续任务。
4. **Q4_K cooperative 只在宽度 1 出现**，已测 `moe_rows1_kernel<Q4_K,true>`；宽度 2–8 依 profile 为 scalar，故 T=2/4/8 只测了 Cooperative=false（若将来校准表改写，需补测）。
5. 仓库内 `project/` 在首 commit 时是开工快照；本报告落盘后已再次整体同步并推送（第二次 commit，可在远端 `git log` 查看），此后不再自动跟随。该快照是共享文档目录的**镜像**，包含同期其他窗口的产出（OPS 的 KV 方向增补、R10、W1 报告），不代表本窗口施工。另一条路径 `docs/` 属上游，不含项目文档（见 §1.6 偏差 1）。
6. **白名单外的唯一落点（披露）**：编译需要一个 ASCII 路径的临时目录 `E:/tmp-w2probe/`（probe.cu 副本、probe.ptx 9.3 MB、probe.cubin、build.log、ptxas.log、build-ptx.bat、两个对比脚本）。该目录是本窗口新建的临时产物，未改动任何既有文件；证据已全部归档到 `project/tools/`，如需清理可直接删除该目录（仅是编译中间物）。此外为拿到 MSVC 头文件路径调用了 VS18 `vcvars64.bat`（只设环境变量，未安装/修改工具链）。

## 建议下一步

1. **扩行可行性结论可直接用**：目标 T=16 时寄存器层面零溢出，先做 host 侧改动（`kMaxVectorColumns`/`kDecodeTokens`/`MoeDecodeRecord`/scratch 与图 key），不需要先重构 `acc[R][T]`；T=16 的净收益用 ABBA 在 4080S 上验（关注 NVFP4 层 warp 12→8）。
2. **逐位对照实验**（K15 §7-1）：固定权重/激活，比 chunk=1 与 chunk=8（以及 16）的 FP32 输出是否逐位相同，作为扩行前置门。
3. 若后续要冲 ≥32 行，提前把 `acc[R][T]` 分块重构与 `a[T][8]` 循环内化列入设计（T=32 已实测 1.8 KB spill loads，不可直接放宽）。
4. 主脑可指派：把本报告与 `project/tools/w2_*`（探针 + ptxas 日志 + 表格）作为扩行任务的设计输入；需要字面 `docs/` 布局的话授权一次 `git mv` 即可。