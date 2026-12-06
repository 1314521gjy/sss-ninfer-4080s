STATUS: DONE

# R8 知识入库（第三轮：K11–K14 + 修改 K3）

目标库：notebook `01a20cc0-2c50-7e43-8940-6af8b53dd59c`（显示名 `lnkling专属引擎开发`），目录 `/架构知识卡`（ID `40fc402f-70b8-4d86-990d-c1cafcdbee1c`）。

## 结论

- **K11/K12/K13/K14 已写入**同一目录，全部 `status=ready`、逐张 `read_source` 回读完整（`truncated=false`）；未写任何其他知识库（未碰「引擎优化」库）。
- **K3 已按要求修改**：仅在其正文末尾追加一行——「突破路线见 K8；外部成熟方案见 K11。“8 路全开另立项”已被用户新目标推翻，现为必攻靶子。」；其余内容逐字保留（用 `read_source` 返回的原文重建后追加）。回读确认末行存在、首段/中段一致、`status=ready`。
- 当前库内总数 `totalSize=15`：K1–K14 共 14 张卡 + 1 个目录；K1–K10 未被改动。
- 卡片遵守证据纪律：
  - **K11 明确标注**：上游 dense/MoE 两个核是**上游事实**，本机是否同构**待 R7 裁决（待核实）**；vLLM/SGLang 的“无损”是分布级；论文倍数带硬件/模型落差；主脑定量账标“未实测估算”。
  - **K12** 写清与 K9 的关系（今天无并发，先改调度再谈 SM 分区）；MPS Windows 封死、green contexts 需 5 分钟 API 探测、分区不切 DRAM 带宽。
  - **K13** 收益分层 + CUDA Graph 非终点 + NVFP4 在 sm89 只是存储 + TileLang 已支持 Windows/SM75+；论文 2.5× 明确不可外推。
  - **K14** 含 A/B 两场景、R3 六条纠正、四个耦合源、kernel DLL 正则导出事实，以及**主脑结论“剥离 ≠ 提速”**（未实测、不承诺时间/体积）。
- 额外检索冒烟：query「Adaptive Verification survival probability 全局预算 多路投机」→ **K11 chunk 2 以 score 0.932 排名第一**，主脑定量账 chunk 第二（0.800）。

## 证据

### 实际入库卡片（标题 + Source ID + 回读结果）

| 卡 | 标题（库内） | Source ID | 状态 | 回读结果 |
|---|---|---|---|---|
| K11 | K11・多路投机：成熟方案与前沿 | `0be160d0-a25f-4f20-8467-3643e15f278c` | ready | `read_source` ok，`truncated=false`，含“待 R7 裁决”“分布级无损”“主脑定量账未实测” |
| K12 | K12・单卡 prefill/decode 干扰治理 | `a0fbd876-5af9-40b9-8714-f3f50679804e` | ready | `read_source` ok，`truncated=false`，含 K9 关系/迭代交错/DuetServe/green contexts/POD 反例 |
| K13 | K13・单模型特化：收益分层与工具链 | `38cfbf48-b8d8-40b8-994e-6c11593c8c19` | ready | `read_source` ok，`truncated=false`，含三层收益/NVFP4 存储/TileLang/megakernel 三家/不推荐底座 |
| K14 | K14・剥离依赖闭包与裁剪前置 | `e3ed4708-cb92-4dc1-bbc1-e9e9580f947a` | ready | `read_source` ok，`truncated=false`，含 A/B 场景/六条纠正/四耦合源/剥离≠提速 |
| K3（修改） | K3・DSpark 多路门控与 verify 8 行天花板 | `b77458b3-d838-4db6-91f6-647cafb1d292` | ready | 回读末行为指定追加句；其余段落与原文一致；`updatedAt=2026-11-24T10:00:25.182323Z` |

- `list_sources`（pageSize=50）返回 `totalSize=15`（K1–K14 + 目录）。
- 写入/更新时间：K11–K14 于 2026-11-24 10:00（UTC）创建，约 1s 内 ready；K3 于 10:00:25 更新、约 25s 后 ready。
- 检索冒烟：`retrieve` 命中 K11（chunk 2，0.932；chunk 6，0.800）。

### K3 修改方式与核对

- 先 `get_source` 取 `baseUpdatedAt=2026-11-24T09:11:49.512034Z`，`read_source` 取全文；
- 用 `update_source_content` 提交“原文 + 末尾一行”，不传新 title；
- 返回 `ok:true, contentUpdated:true`；随后 `get_source=ready`、`read_source` 全文回读：首段（两道策略门）与末段（决策边界）一致，唯一新增为末行。
- 未改动 K1/K2/K4–K10。

### 本地留稿（白名单内）

- `E:/推理引擎/docs/inkling-engine/kb/K11-multilane-spec-frontier.md`
- `E:/推理引擎/docs/inkling-engine/kb/K12-prefill-decode-interference.md`
- `E:/推理引擎/docs/inkling-engine/kb/K13-single-model-specialization.md`
- `E:/推理引擎/docs/inkling-engine/kb/K14-ops-closure-trimming.md`

### 素材来源

- `reports/R4-frontier.md`（401 行；T1/T2/T3 + 证据节 + 未完成节）→ K11/K12/K13。
- `reports/R6-ops-closure.md`（156 行；脚本/场景/纠正/CMake/符号/顺序）→ K14。
- 未做新的网络调研；K11–K13 的论文/仓库引用均沿用 R4 已核实来源，卡片内保留硬件/模型落差与“未核实”标注。

## 未完成与原因

- **K11 的本机同构性未裁决**：上游 dense `calc_nwarps`/fusion 与 MoE `per-token-warp` 是否与 NInfer 本机核一致，R4/R3 均无法定论，卡片已标“待 R7”；R7 回来后应更新 K11（而非另开卡）。
- **K12 的 Windows green contexts 未探测**、带宽-SM 曲线未测；卡片标“需本机 5 分钟探测/本机重测”，未写成结论。
- **K13 的论文倍数未复现**；Event Tensor 仓库未核实（沿用 R4 的“未核实”）；megakernel 仅作中期跟踪。
- **K14 的链接级未验证**；公共头→ops 映射是人工表；B 场景 qwen3_5 拆分较粗；DSpine/calibration/compat stub 三个杠杆未模拟。
- K3 的“仅追加一行”通过全文回读比对确认，但接口不提供逐字 diff；若主脑需要，可再取 K3 与本地旧卡文本做程序化 diff。

## 建议下一步

1. R7 返回后，用其结论更新 K11 的“待核实”段（本机 dense/MoE 核归约与融合形态、DSpark confidence head 是否存在），不要新开重复卡。
2. 实施队做两个零风险探测后更新 K12：① Windows `cuDeviceGetDevResource/cuGreenCtxCreate` 5 分钟探测；② 4080S 带宽-SM 曲线 + prefill chunk 尺寸曲线。
3. K13 的第一刀按卡片执行：graph reuse/overlap/常量折叠清单化；TileLang 单 quant 类型 dequant 融合核 spike（以现核为 parity 参照）。
4. K14 的裁剪按 A→B 顺序；先过“全量构建 + 链接 + 现有测试”门，再谈二进制/编译收益；`HostKVArena` 等复用件保留。
5. 后续 K15+ 继续同一目录；旧卡修改需逐次授权并记录 diff 事实。