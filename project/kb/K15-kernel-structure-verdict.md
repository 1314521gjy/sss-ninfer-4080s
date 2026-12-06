# K15・本机内核结构裁决（多路投机成本的真相）

> 证据等级：R7 只读源码核查（**无编译、无数值实测、无 GPU**）；逐位一致性只到「注释声称 + 结构推断」级。
> 来源：`reports/R7-kernel-parity.md`；源码根 `sources/ninfer-all-603a99ca/`。

## 1) Q1 裁决：扩行是「贵」的那条路；外部 per-token-warp 前提在本 fork 不成立

- **本机 MoE 向量核结构**：`block.y = 专家/slot`、`warp = 权重输出行`、`T = token 列`；token 在**寄存器列维**，不在 warp 维。
  - `moe_kernel` 的 grid = `dim3(groups, max_active, 1)`，线程恒 128：`ggml_bridge_vec.cuh:1611-1615`；
  - `expert = p.active[blockIdx.y]`、`row0` 走权重行、`c0` 走该专家的 token 列：`:1156-1182`；
  - 文件头注释：warp 拥有两行、lane 切 K 维：`:3-7`。
  - 每线程寄存器数组：`int a[T][8]`、`float acc[kRows][T]`、`float d[T],sum[T]`（`:1184`、`:1190`、`:1198-1199`）——**随 T 线性增长**。
- **fork 自述 T=8 已溢出**：`ggml_bridge_vec.cuh:2347-2353`「Eight columns at once spill the unrolled loads out of registers: wider calls take four at a time」；`moe_decode_up_launch` 对 `chunk>=4` 一律实例化 T=4。原因是 up 核把 3 次 slice 迭代全部 unroll 且加载无条件（`:1878-1881`），T=8 时约 3×64=192 个 int 寄存器仅用于激活（估算，未 ptxas 实测）。
- **没有上游 `mmvq.cu`**：`third_party/ggml-quants/src/ggml-cuda/` 下无 `mmvq.cu`；整个向量核由 `src/ops/linear/gguf/ggml_bridge_vec.cuh` 取代。上游 `mul_mat_vec_q_moe` 的 per-token-warp 结构**在本 fork 不存在**（但上游描述本身未被证伪，只是不同构）。
- **范围修正**：inkling2 走 `gguf::moe_vector_product` → `moe_kernel` / `moe_rows_kernel`（`executor.cpp:1685/1691/2617/2620`）；`moe_decode_*` 家族是 qwen4_exp 路径（`moe_experts_gguf.cu`），**不是 inkling2**。T=8 溢出注释属同源旁证。

## 2) 「8」钉在哪些地方（不只是 launch_bounds）

- `kMaxVectorColumns = 8`（`ggml_bridge.h:59-60`）；`launch_columns`/`jobs_columns` 只实例化 1..8；`moe_launch_fused` chunk 只接受 1/2/4/8（`ggml_bridge_vec.cuh:1618-1633`）；`cooperative_loads` width>8=false（`:36-43`）。
- **共享内存维度**：`__shared__ int pairs[kDecodeTokens]`、`float group[kDecodeTokens][kUpRows]`、`qs[kDecodeTokens*kWidth]` 等（`:1804-1805`、`:1992-1996`）；`kDecodeTokens=8`（`:1646`）。
- **host ABI**：`MoeDecodeRecord { std::int32_t pairs[8], columns[8]; }`（`ggml_bridge_args.h:48-54`）→ 扩行要改结构体尺寸、所有 scratch 分配与图捕获。
- **静默截断**：`decode_pairs` 对 `at >= kDecodeTokens` 的 pair 直接不写，返回 `min(n,kDecodeTokens)`（`:1756-1767`）——**超过 8 个 pair 的专家会被悄悄丢弃**，不报错。
- 唯一「便宜」的例外：`moe_rows_kernel`（≈7T，`a[8]` 不随 T）只在 `(k/32)%32 != 0` 启用；`moe_decode_down_rows_kernel`（≈4T）只在单 token decode；都覆盖不了多行 verify 主路径。

## 3) Q2/Q3：逐位障碍**不存在**（结构层面）

- **GGUF dense**：`kVecWarps=4` 编译期常量，不随列数查表（`:29`、`:937-938`）；K 维切分是 lane 跨步，公式只依赖 K/lane，不含 T（`:851-857`）；归约只有 warp 内 butterfly（`:886-895`）——**按构造 T=1..8 每行结果逐位一致**（注释 `:783-787`）。
  - 超过 8 列换 matrix 家族，那里才有 `ggml_cuda_mmq_get_nthreads` 随 J 变（`ggml_bridge_mmq.cuh:267-280`、`mmq.cuh:310-312`）——这是上游 `calc_nwarps` 的等价物，**只在 matrix 路径**。
  - NVFP4 mmvq 路径（inkling2 不走）显式钉死 4 warp、shared 归约固定 `w=1..3`（`nvfp4_mmvq_host.h:45-50`、`nvfp4_mmvq_mma.cuh:142-173`）。
- **融合形态一致**：inkling2 **从不使用融合 epilogue**——dense 出口只设 `f32/column_stride`、`epilogue=Store`（`executor.cpp:1774-1782`）；MoE 的 GLU/scale/q8_1 在独立 `situ_q8` 核里、按 pair 分 block（`kernels.cu:2579-2593`）。decode 与 verify 的唯一差别是 `chunk`（→模板 T）（`executor.cpp:1677-1678`、`:2609`）。
- **加权求和顺序无关**：跨专家/跨 lane 的加权和是 2^-32 整数定点（`ggml_bridge.h:229-235`），整数加法可结合。
- **残余风险（必须保留）**：`ggml_bridge_vec.cuh:774-778` 自述部分 decoder 的 `dot()` 把乘加交给编译器，"which may contract them differently where they are inlined" → **不同 T 的模板实例可能触发不同 FMA 收缩**；逐位一致只能给到「注释声称+结构推断」，**必须 ptxas -v + 数值对照实测**。

## 4) Q4：host 不重建图；graph reuse 已「做完」

- **本 fork 没有 ggml 计算图**：全仓 grep `ggml_cgraph/ggml_new_graph/ggml_build_forward/ggml_graph_compute` 零命中；ggml 只作为量化格式与核来源。host 是手写算子直调序列，被 CUDA Graph 整段捕获——**等价且强于上游 graph reuse**。
- `run_graph` 三态：首次 `body()` warm → 第二次 capture + instantiate → 之后只 `launch`，`body` 不再执行（`executor.cpp:2901-2924`）。`body` 内的 shape 推导/workspace 分配/算子分发在回放时全部跳过。
- ⇒ **R4 推荐的「graph reuse 第一刀」在本机已经做完了**，不是待做项。
- **但图回放消不掉的每步 host 残余**：
  1. `decode()` 两次 `std::vector` 堆分配（`pos/seq`）+ **O(b²) `std::count` 去重校验**（`executor.cpp:2926-2947`；verify 同式 `:2976`）；
  2. `stage()` 里一次 **host 阻塞同步**（`staged->synchronize()`，`:1875-1887`）；
  3. `graphs` 是 `std::map` 红黑树，每步一次查找（`:299`）。
- **图 key 粒度利好**：verify key = `16 + 总行数`（`:2990-2991`），**不含 lane 划分**；同总行数、不同 lane 划分可共用同一张图，不重捕获（结构推断，未实测）。失效条件：`options.cuda_graphs=false`（Windows host/disk 专家等，`:1287-1290`）。

## 5) Q5：confidence 原生可用（但只是 drafter 自信度）

- DSpark 的 recurrent head 每步输出 `confidence[row-1] = 1/p.sum`，即 **drafter argmax token 在其 softmax 分布下的概率**，取值 (0,1]（`kernels.h:449-455`、`kernels.cu:2962-2974`）；logits 已经过软上限。
- 已被 `--draft-min-p` 消费：保留第一个低于地板的草稿、砍掉其后（`inkling2_core.cpp:2388-2399`；默认 0.5 来自 `engine.cpp:207-208`）。
- 对多路行预算：**已经是 per-lane × per-position 的 host FP32 矩阵**（`std::vector<float> confidence(rows.size()*steps)`，`inkling2_core.cpp:2384-2386`；设备侧 pinned D2H `executor.cpp:966-971`、`:1178-1181`），可直接排序截断。
- **限制**：它是 **drafter 的自信度，不是 target 接受率**；与真实接受率的相关性**未校准**；且 `Spark::drafts/confidence` 是单序列缓冲，多 lane 靠上层串行循环（`executor.cpp:3022-3026`），每 lane 一次图 + 一次 `copied->synchronize()`（`:1204-1206`）——**drafter 侧本身就是多路瓶颈**。

## 6) Q6：expert-major 已实现（条件：chunk ≥ t）

- 分组：计数排序（`ggml_bridge.cu:197-201`、`:254-260`）；inkling2 在 t≤8 用融合版 router+排序（`executor.cpp:2561-2566`、`kernels.cu:2554-2557`；上限 `kSortedRouteRows=8`/`kSortedRouteExperts=128`，`kernels.h:340-341`）。
- 读权重：**权重行外层 / token 列内层**（`ggml_bridge_vec.cuh:1156-1182`、`:1218-1228`），每 (行,slice) 解码一次喂 T 个 token 列 → **每专家权重一次 pass 只读一次**。
- **带宽陷阱**：内层 `c0 += T`；若专家 pair 数 > T 则多趟 pass、每趟重读全部权重行。当前 `chunk = t<=1?1:t<=2?2:t<=4?4:8`（`executor.cpp:1678`、`:2609`）保证 T≥t；**若扩行而 chunk 仍封顶 8，热门专家会 2–4 趟，权重 DRAM 流量按 pass 数倍增**。
- ⇒ **R4 推荐的「expert-major 公共最小机制」在本机也已实现**，不是待做项。
- 加权和用定点（`ggml_bridge.h:229-235`），顺序无关；单 token 的 row-major 核是 qwen4 路径，inkling2 不走（`ggml_bridge_vec.cuh:2152-2159`、`:2291-2297`）。

## 7) 三个最便宜的决定性实验（R7 建议）

1. **chunk=1 vs chunk=8 逐位对照**：固定权重/激活，同一组 token 分别逐行与一次 8 列跑 `moe_vector_product`，比对 FP32 输出是否逐位相同。**决定「拆 ≤8 行子调用」路线生死**；无需改核。
2. **ptxas -v 量真实寄存器/spill**：对 `moe_kernel<type,8>` 与 `moe_rows_kernel<type,8>`（inkling2 实际类型）编译出 register count / spill；只需编译，不跑模型。
3. **读 artifact 头定 MoE 核落点**：`hidden_size`/`moe_intermediate_size` 决定 `(k/32)%32` 是否为 0，从而确定命中 `moe_rows_kernel` 还是 `moe_kernel`（两者寄存器压力 ≈7T vs ≈14T，扩行难度不同）。

## 8) 对路线的直接含义

- **拆 ≤8 行子调用**：沿用现有已验证结构，是低成本路；但会牺牲 Q6 的「每专家权重一次 pass」性质——子调用之间热门专家重复读权重，**净收益必须 ABBA 实测**（与 K8 的主脑带宽异议一致）。
- **扩到 16/32**：不是改 launch_bounds，需要重构寄存器分块（`a[T][8]` → 循环内 `a[8]`、`acc[R][T]` 分块）+ 改共享内存维度 + 改 host ABI + 重做逐位验证。
- **图捕获**：已覆盖 host 直调序列；剩下的优化对象是 O(b²) 校验、堆分配、map 查找、stage 同步（K13 的宿主侧第一刀）。
- **行预算排序**：confidence 原生可用，但先做「drafter 自信度 vs target 接受率」的校准，否则排序依据不成立。

## 9) 未完成/残余风险

- **无任何数值/逐位实测**：所有「逐位一致」是注释声称 + 结构推断；FMA 收缩风险未排除。
- **寄存器数量是估算**，未 ptxas/cuobjdump。
- **inkling2 命中哪个 MoE 核未定**（需 artifact 头）。
- **上游 `mul_mat_vec_q_moe` 未在本地核对**（无 mmvq.cu），只证明「本 fork 不同构」，不是「上游不存在」。
- `device_route_schedule` 路由表未读，无法断言 T 变化时一定不切 Cooperative 变体（已确认 Cooperative 只改加载、不改算术）。
- confidence 与 target 接受率的相关性未校准；drafter 多路串行/每 lane host 同步是独立瓶颈。