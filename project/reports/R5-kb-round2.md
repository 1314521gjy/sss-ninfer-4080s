STATUS: DONE

# R5 知识入库（第二轮：K8/K9/K10）

目标知识库：notebook `01a20cc0-2c50-7e43-8940-6af8b53dd59c`（显示名 `lnkling专属引擎开发`），目录 `架构知识卡`（ID `40fc402f-70b8-4d86-990d-c1cafcdbee1c`，path `/架构知识卡`）。

## 结论

- K8/K9/K10 三张卡已写入上述唯一知识库的 `/架构知识卡` 目录，**全部 `status=ready`、逐张 `read_source` 回读完整（`truncated=false`）**；未改动 K1–K7，未写任何其他知识库。
- **K8 已按要求原样收录主脑 architectural 异议并明确标注"未实测估算"**：含 `ceil(lanes×4/8)/2.1` 表（2/4/6/8 lane ≈ 0.48/0.95/1.43/1.90）、"≤4 lane 可能赚、8 lane 很可能净亏、交叉点约 4 lane"、"路线 (c) 只能当功能验证载体/低 lane 探针，不是 8 路性能终点"、"真正性能路线必须让 32 行在一次权重读内完成"。
- K9 写明根因是**单 stream 串行 + SJF + 32:1 decode 配额**（不是带宽争用/专家核差异），并收录口径陷阱（`prefill_seconds` 含等待；3878/8≈485–620 与实测 619 吻合）与旋钮事实（`--decode-rounds-per-prefill` 生效、`--prefill-chunk` 对 Inkling 完全无效）。
- K10 含代码量表（qwen3_5 72,978 行混合体不可整删）、三分类表（可删/可改造复用/必须留）、12 组硬形状折叠清单、11 项通用性税、回归面、ops 闭包未完成项、四步剥离优先级。
- 额外做了检索冒烟：查询"多路投机 8 lane 权重读次数 分块 verify"，**K8 的"主脑异议（未实测估算）"chunk 以 score 0.9005 排名第一**，K3 的 8 行天花板 chunk 第二（0.8676）。

## 证据

### 实际入库卡片（标题 + Source ID + 回读结果）

| 卡 | 标题（库内） | Source ID | 状态 | 回读结果 |
|---|---|---|---|---|
| K8 | K8・多路投机：五重 8 限制与三条突破路线 | `6db44357-7d5d-44ca-a7e5-67cfafa42b7f` | ready | `read_source` ok，`truncated=false`，含五重 8 表、三路线表、异议估算表 |
| K9 | K9・prefill/decode 抢占的真实机制与旋钮 | `021a193f-0585-482d-9241-0a8b138ba901` | ready | `read_source` ok，`truncated=false`，含根因/口径陷阱/旋钮表/最小改码 |
| K10 | K10・单模型剥离面与常量折叠清单 | `c7b6ef83-a5f4-41ee-a187-c4cc0fa2fd87` | ready | `read_source` ok，`truncated=false`，含 LOC/三分类/12 组形状/11 项通用性税/四步优先级 |

- `list_sources`（pageSize=50）返回 `totalSize=11`：K1–K7（仍 ready，未动）+ K8/K9/K10（ready）+ 目录「架构知识卡」。
- 写入时间：2026-11-24 09:47（UTC）；索引约 40s 内完成（pending → ready）。

### 本地留稿（白名单内）

- `E:/推理引擎/docs/inkling-engine/kb/K8-multilane-verify-routes.md`
- `E:/推理引擎/docs/inkling-engine/kb/K9-prefill-decode-contention.md`
- `E:/推理引擎/docs/inkling-engine/kb/K10-single-model-strip-constants.md`

### 关键内容核对

- **K8**：五重 8（`ggml_bridge.h:60`、`ggml_bridge_vec.cuh:814/834/1019-1032/1618-1633`、`kernels.cu:3153`、`base.h:12`）；直接改常量会抛 "columns must be 1..8"；三路线 exactness；drafter 无 batch（`executor.cpp:3015-3026/1178-1209`）；调度/KV 无全局行数假设；**异议段标题明确带"未实测估算"**。
- **K9**：根因 file:line（`inkling2_core.cpp:1483-1510/1474-1481/696-699/1530-1538`；`executor.cpp:240/327/3383`；`device.cu:249`）；口径陷阱（`:1776/1454/2093`）；`--prefill-chunk` 被 `inkling2_core.cpp:285-297` 覆盖。
- **K10**：代码量（bash 统计）；`.ninfer` 头解析值（24 层/48 visits/full `{5,11,17,23}`/hidden 2304/experts 128/top8/DSpark 3 层 block8 markov256 等）；`engine.cpp:525-610`；`model_instance.h:4-7`；ops 闭包未完成。
- 未启动 GPU/编译/引擎；未做网络文献调研。

## 未完成与原因

- **未做 embedding 全量抽检**：只做了一次 `retrieve` 冒烟（K8 命中）；其余卡片的检索质量未逐张验证（回读已覆盖内容完整性）。
- **K8 的带宽估算未实测**：卡片内已标"未实测估算"，需要 worker ABBA 净 wall 验证/推翻；本轮不能提供实测。
- **旧卡 K3 与新目标存在口径差异**：K3 写"8 路全开需换非通用路径（结构性工作）"，K8 写"必须攻克的靶子"；按任务要求未改旧卡，建议主脑决定是否给 K3 加一行指向 K8。
- 知识库显示名仍为 `lnkling专属引擎开发`（沿用 R2 的命名差异），未改名。
- 未做 ops 依赖闭包（K10 已记为未完成项）。

## 建议下一步

1. 主脑复核 K8/K9/K10，重点确认 K8 的"未实测估算"标注与三路线定性符合预期。
2. 若批准修改旧卡：在 K3 末尾加一行"突破路线见 K8"，消除"另立项"与新目标的矛盾。
3. Worker 按 K8 做 ABBA：优先测路线 (c) 在 2/4/8 lane 的净 wall 与提交 token 数，以验证/推翻主脑的交叉点≈4 lane 估算。
4. K10 的 ops 依赖闭包可单开一个只读小任务（构建裁剪前必须完成）。
5. 后续 K11+ 继续写同一目录 `/架构知识卡`，保持命名与证据等级标注习惯。