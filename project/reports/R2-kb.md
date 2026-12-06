STATUS: DONE

# R2 知识入库报告

任务：把 R1 中对架构有长期价值的结论，沉淀为 7 张知识卡（K1–K7）写入 Qoder 知识库「Inkling专属引擎开发」，并逐张回读验证。

## 结论

- 7 张卡**全部写入成功且已回读验证**（`status=ready`，`read_source` 返回完整内容，`truncated=false`），并额外通过一次 `retrieve` 检索验证（K2 命中，score 0.932）。
- 知识库定位：notebook ID `01a20cc0-2c50-7e43-8940-6af8b53dd59c`，写入前 0 条来源，与任务描述（2026-11-24 创建、0 条知识）一致。**未写入任何其他知识库**。
- 组织：在库内新建目录「架构知识卡」（ID `40fc402f-70b8-4d86-990d-c1cafcdbee1c`，path `/架构知识卡`），7 张卡全部位于该目录下。
- 本地留档：7 份同源 Markdown 在 `E:/推理引擎/docs/inkling-engine/kb/`（白名单内），便于后续修订与再上传。
- **需主脑确认一处命名差异**：该 notebook 在 UI/API 中显示为 **「lnkling专属引擎开发」**（首字符是小写 L，不是大写 I），与本任务目标「Inkling专属引擎开发」差一个字符；因它是唯一匹配候选（0 条知识、创建时间一致、ID 由宿主导航提供且可访问），已按此写入。若这是误建的空库、真正目标是另一个库，请主脑指示，7 张卡可整体迁移/删除。

## 证据

### 定位过程（未猜 ID、未新建库）

1. 调用 `qoder-qmind:qmind` 技能后，`list_notebooks`（relationship=all / owned，pageSize=50）均返回 `notebooks: []`（当前会话未绑定工作区知识库）。
2. 宿主上下文中给出的候选 notebook：`01a20cc0-2c50-7e43-8940-6af8b53dd59c`（显示名 `lnkling专属引擎开发`）。
3. 用 `list_sources` 对该 ID 做权限与内容核验：`totalSize=0`、`sources: []`，可访问 → 与“0 条知识、2026-11-24 创建”的目标相符。
4. 新建目录：`create_directory` → `{"id":"40fc402f-70b8-4d86-990d-c1cafcdbee1c","path":"/架构知识卡","isDir":true,"status":"ready"}`。
5. 上传 7 张：`add_source`（kind=file，path=`/架构知识卡`）全部返回 `ok:true` 且有 `id`（见下表）。
6. 等待索引后 `list_sources`：`totalSize=8`（7 文档 + 1 目录），7 张全部 `status=ready`。
7. 逐张 `read_source`：均返回正文（`truncated:false`），关键内容与本地稿一致（抽查锚点见下表）。
8. `retrieve`（query=`sm89 CUDA Graph PDL 边界`，target=该 notebook，topK=5）：返回 K2 的 3 个 chunk（score 0.932 / 0.881 / 0.821），检索可用。

### 实际入库卡片清单（标题 + ID + 回读结果）

| 卡 | 标题（库内） | Source ID | 状态 | 回读锚点（已见） |
|---|---|---|---|---|
| K1 | K1・项目底座与本机资产台账 | `43c53a59-4572-4d27-ac3a-54dcb209362f` | ready | 底座 pin `603a99ca`/`2026-11-24.1`；`.ninfer` 16,595,277,824 B；头部自洽 `32+282,592+payload` |
| K2 | K2・sm89 CUDA Graph 现状与 PDL 边界（修正前期结论） | `43403eb4-268d-4f77-ab64-4aefe95d9b18` | ready | “sm89 早已在走 CUDA Graph”；run_graph 2946/2990/1204；PDL `major>=9` |
| K3 | K3・DSpark 多路门控与 verify 8 行天花板 | `b77458b3-d838-4db6-91f6-647cafb1d292` | ready | `round_drafts` 2357；`kMaxVectorColumns=8`；最多 2 lane；57.8% 单路口径 |
| K4 | K4・Inkling-2-Mini 逐层量化地图与 Maya 算子可移植边界 | `5b47724a-249f-4eda-8621-7628bf5edeb1` | ready | 20/24 层 NVFP4；尾部 4 层表；`decode_value` 不支持 Q5_0/Q4_K/IQ4_NL；MXFP8 vs 标量 FP8；exactness 门 |
| K5 | K5・Inkling2 KV 路径与 host KV 缺口 | `2d926221-67e6-4ff6-b1d3-8502b52502a8` | ready | 无 live host KV；HostKVArena 仅 qwen3_5；五项缺失；65K=1754 MiB；流式 KV 关图；PR#1208 未合并 |
| K6 | K6・基准口径规范与已知陷阱（发货级判据） | `b1f70b8a-a5e7-4e25-a361-acba55bddd65` | ready | 四脚本口径矩阵；“不可混表”；cache_n/reused；−7.2% 方差；单路/多路 DSpark 状态不同 |
| K7 | K7・本机构建配方与工具链缺口 | `a12d89ff-0750-4d12-996d-8a85ae626a16` | ready | 工具链有/缺表；`-DNINFER_BUILD_MEDIA=OFF` 配方；VSLANG=1033；无 603a99ca 构建树 |

- 目录：`架构知识卡` / `40fc402f-70b8-4d86-990d-c1cafcdbee1c` / `/架构知识卡`。
- 本地原稿：`E:/推理引擎/docs/inkling-engine/kb/K1-base-and-assets.md` … `K7-build-toolchain.md`（7 个文件）。
- 内容原则：卡里只保留“结论 + 边界条件 + file:line + 陷阱”，去掉了 R1 的过程叙述；每张标注证据等级与“未实测”边界。

## 未完成与原因

- **知识库显示名与目标差一个字符**（`lnkling` vs `Inkling`）：`list_notebooks` 在当前会话返回空，无法做名称级二次确认；已用宿主提供的候选 ID + 空库事实匹配写入。需主脑确认是否为目标库。
- 未设置该知识库的 `summary/topics`（技能未提供更新接口；`list_notebooks` 中 summary 为空）。会影响未来跨库发现，不影响卡内检索。
- 未做 embedding 质量的全量抽检：只做了一次 `retrieve` 冒烟（K2）。其余卡片可后续按需检索验证。
- 未把 R1 报告本身作为来源上传（避免重复；卡已提炼）。如需要可另加“R1 原始报告”作为附录来源。

## 建议下一步

1. 主脑确认 notebook 标题拼写；若 `lnkling…` 是误建库，指示迁移/删除，我可把 7 张卡原样迁入正确库。
2. 给该知识库补 summary/topics（在 Qoder UI 内），提升跨库发现与路由命中。
3. 后续 Worker 产出新证据时，按“覆盖同名卡”的方式更新（例如 K2 补 runtime replay trace、K3 补 2-lane 实测、K5 补 256K ROI）。
4. 卡内容与 R1 报告保持同源；若 R1 有修订，应同步更新对应卡片并在报告中记录版本差异。