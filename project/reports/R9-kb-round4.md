STATUS: DONE

# R9 知识入库（第四轮：K15 + 更新 K11）

目标库：notebook `01a20cc0-2c50-7e43-8940-6af8b53dd59c`（显示名 `lnkling专属引擎开发`），目录 `/架构知识卡`。

## 结论

- **K15 已新增**（R7 内核结构裁决），`status=ready`、`read_source` 回读完整（`truncated=false`）。
- **K11 已更新**：4 处“待 R7 核实/待核实”替换为 R7 裁决，末尾追加一行；其余内容逐字保留。`update_source_content` 返回 `contentUpdated=true`，随后回读确认替换与追加均生效、旧段未丢。
- 未改动 K1–K10、K12–K14；未写其他知识库（未碰「引擎优化」库）。
- 当前库内 `totalSize=16`：K1–K15 共 15 张卡 + 1 个目录。
- K15 严格保留证据等级：**无编译/无数值实测/无 GPU**；逐位一致只到“注释声称 + 结构推断”；`ggml_bridge_vec.cuh:774-778` 的 FMA 收缩风险原文保留；寄存器数量标“估算，未 ptxas 实测”；inkling2 命中 `moe_kernel` 还是 `moe_rows_kernel` 未定（需 artifact 头）。
- 检索冒烟：query「本机 MoE 核不是 per-token-warp 扩行贵 寄存器溢出」→ **K15 chunk 1 以 score 0.953 排名第一**，chunk 0 第二（0.940）。

## 证据

### 实际入库/更新卡片（标题 + Source ID + 回读结果）

| 卡 | 标题（库内） | Source ID | 状态 | 回读结果 |
|---|---|---|---|---|
| K15（新增） | K15・本机内核结构裁决（多路投机成本的真相） | `bcc698c4-5109-411d-b419-1d24df5d3072` | ready | `read_source` ok，`truncated=false`；含 Q1 裁决、8 的钉点、Q2/Q3 逐位结构、Q4 host 残余、Q5 confidence、Q6 expert-major、三个决定性实验、残余风险 |
| K11（更新） | K11・多路投机：成熟方案与前沿 | `0be160d0-a25f-4f20-8467-3643e15f278c` | ready | `read_source` ok，`truncated=false`；4 处替换 + 末行均在；`updatedAt=2026-11-24T10:07:44.46618Z` |

- K15 创建：2026-11-24 10:07:33（UTC），约 1s 内 ready。
- K11 更新：`baseUpdatedAt=2026-11-24T10:00:10.235494Z` 提交，返回 `contentUpdated=true`，约 30s 后 ready。
- `list_sources`（pageSize=50）返回 `totalSize=16`。

### K15 内容核对（关键点均在文中）

- **Q1**：本机 MoE 核 `block.y=专家 / warp=权重行 / T=token 列`；`int a[T][8]`/`float acc[R][T]` 随 T 线性；fork 自述 T=8 溢出并把 up 核 chunk 砍到 4（`ggml_bridge_vec.cuh:2347-2353`）；`third_party/.../ggml-cuda/` 无 `mmvq.cu`。
- **“8”的钉点**：`kDecodeTokens`、共享内存维度、host ABI `MoeDecodeRecord::pairs[8]`、`decode_pairs` 静默截断（`:1756-1767`）。
- **Q2/Q3**：GGUF dense `kVecWarps=4` 固定、K 切分与 T 无关；inkling2 无融合 epilogue（`executor.cpp:1774-1782`），decode/verify 只差 `chunk`→T；加权和 2^-32 定点顺序无关。
- **Q4**：无 ggml 图、host 直调序列被图捕获；graph reuse 已做完；宿主残余 = 两次 vector 分配 + O(b²) `std::count` + `stage()` 阻塞同步 + `std::map` 查找（`executor.cpp:2926-2947`、`:1875-1887`、`:299`）；verify 图 key=`16+总行数` 不含 lane 划分。
- **Q5**：confidence 原生可用（drafter argmax softmax 概率，`kernels.cu:2962-2974`；`--draft-min-p` 已用），是 per-lane×per-position host FP32 矩阵；但只是 drafter 自信度、与 target 接受率相关性未校准。
- **Q6**：expert-major 已实现；条件 `chunk >= t`；扩行而 chunk 封顶 8 会让热门专家多趟 pass、权重流量倍增。
- **残余风险**：FMA 收缩（`:774-778`）、寄存器估算、核落点未定、上游核未本地核对。

### K11 更新明细（仅 4 处替换 + 1 行追加）

1. 标题行：`待 R7 裁决/待核实` → `本机不同构——R7 裁决：本机 MoE 核不是 per-token-warp，扩行贵`。
2. dense 小结：`扩行前必须核对本机核（R3 只管源码面，R7 裁决）` → `本机已由 R7 裁决：GGUF dense 钉死 4 warp、K 切分与 T 无关（NVFP4 路径亦钉死 4 warp）；扩行的成本在 MoE 寄存器列维（见 K15）`。
3. MoE 小结：`（待核实：本机 Inkling MoE 是否就是该结构）` → `但 R7 裁决本机 MoE 不是该结构（block.y=专家/warp=权重行/T=token 列，扩行贵，见 K15）`。
4. 陷阱行：`本机同构性待 R7` → `R7 已证伪同构：本机 MoE 不是 per-token-warp（见 K15）`。
5. 末尾追加：`graph reuse 与 expert-major 在本机已实现（见 K15），不再是待做项；剩下的宿主开销是 O(b²)校验/堆分配/map 查找/stage 同步。`

- 其余段落（vLLM/SGLang/llama.cpp、前沿表、主脑定量账、其他陷阱）逐字保留；回读全文可见。

### 本地留稿（白名单内）

- `E:/推理引擎/docs/inkling-engine/kb/K15-kernel-structure-verdict.md`（新增）
- `E:/推理引擎/docs/inkling-engine/kb/K11-multilane-spec-frontier.md`（同步更新）

### 素材

- `reports/R7-kernel-parity.md`（1015 行；Q1–Q6 + 证据 + 未完成 + 建议），已主脑审核。
- 未做新网络调研；未编译、未启引擎、未占 GPU。

## 未完成与原因

- **K15 无实测**：任务/取证为纯只读；逐位一致、寄存器数量、MoE 核落点都需要后续小实验（K15 §7 三个实验），卡片已标“估算/未实测”。
- **FMA 收缩风险未排除**：`ggml_bridge_vec.cuh:774-778` 的编译器收缩行为只能靠 ptxas/数值对照确认；卡片保留为残余风险。
- **K11 只做定点更新**：未重写整卡；其余“待核实”措辞（如 confidence 相关性）属 K15 的未完成项，未在 K11 扩大改写（避免超范围）。
- 未更新 K8/K12/K13/K14 中与 R7 相关的少量表述（任务只授权 K11；K8 的“五重 8”与 K15 不冲突，K13 的 expert-major/graph reuse 描述由 K15 补充现状）。
- 未做跨卡一致性全面审计（只核对了 K11 替换点与 K15 引用）。

## 建议下一步

1. **K15 §7 三个实验**（按成本排序）：① chunk=1 vs 8 逐位小 test（决定分块路线生死）；② ptxas -v 量真实寄存器/spill；③ 读 artifact 头定 MoE 核落点。完成后更新 K15（不另开卡）。
2. confidence 校准：用现有 per-lane×per-position 矩阵，测“drafter 自信度 vs target 实际接受率”的相关性；结果决定行预算排序是否可用，回写 K15 §5。
3. 多路 drafter 批量化单独立项（每 lane 串行 + host 同步是独立瓶颈）。
4. 若 R8/K13 的宿主侧第一刀启动，按 K15 §4 的残余清单（O(b²)/堆分配/map/stage）逐项验收。
5. 后续若修改 K8/K13 中与 R7 相关的表述，需逐卡授权并记录 diff。