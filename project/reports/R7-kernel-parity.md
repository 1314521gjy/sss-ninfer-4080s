STATUS: DONE

# R7 · 内核结构一致性核查（MoE 向量核是否 per-token-warp / 扩行成本裁决）

任务 ID：R7　范围：仅 Q1–Q6，纯只读源码核查，无编译/无 GPU/无网络。

源码根：`E:/infer-build/handoff/inkling-engine-handoff-20261124/sources/ninfer-all-603a99ca/`
（下文所有 `file:line` 均相对该根目录，除特别标注）

## 结论

**Q1 裁决：扩行是「贵」的那条路。外部调研的 per-token-warp 前提在本 fork 不成立。**
本 fork 的 MoE 向量核（`moe_kernel` / `moe_rows_kernel`）是「block.y=专家、warp=权重行、T=token 列」结构，token 在**寄存器列维**而非 warp 维，每线程持有 `int a[T][8]` / `float acc[R][T]`，随 T 线性增长；fork 自己的注释已记录 **T=8 时寄存器溢出**并把 up 核 chunk 硬砍到 4（`ggml_bridge_vec.cuh:2347-2353`）。
「8」还钉在 `kDecodeTokens`、共享内存维度、host ABI `MoeDecodeRecord::pairs[8]` 与 `decode_pairs` 的**静默截断**里，不只是 `launch_bounds`。
**因此多路投机的低成本路是「把 verify 拆成多个 ≤8 行子调用」，不是扩向量核行数**；且拆子调用会牺牲 Q6 的「专家权重只读一次」性质（见 Q6c 的带宽陷阱），成本估计需按此重写。
好消息：Q2/Q3 的逐位一致性障碍**不存在**（warp 数钉死、无 decode 专属融合），Q4 的 host 每步重建**不存在**，Q5 的 confidence **原生可用**，Q6 的 expert-major **已实现**。

## 证据

### Q1・我们的 MoE 向量核是不是 per-token-warp？——**不是。裁决：扩行是贵的那条路。**

**裁决（3 行版）**：本 fork 的 MoE 向量核**不是** per-token-warp。它是「**block.y = 专家 / slot，warp = 权重输出行，T = token 列**」的结构：一个 warp 拥有 2 行（或 4 行）权重，把该专家路由到的**最多 T 个 token 当作 T 个激活列**，每线程持有 `int a[T][8]` / `float acc[R][T]` 这类**随 T 线性增长**的寄存器数组。外部调研描述的 `mul_mat_vec_q_moe`（每 token 独占 warp、`tmp[2]`）**在本 fork 中不存在**——`third_party/ggml-quants/src/ggml-cuda/` 下**没有 `mmvq.cu`**，整个向量核被 `src/ops/linear/gguf/ggml_bridge_vec.cuh` 取代。因此「只改 launch_bounds + block y 维」的判断**不成立**；本机源码侧调研（`a[T][8]` 溢出）是对的。

#### 1a. grid/block 维度与「谁拥有一个 warp」

`moe_kernel` 的 block 是 `dim3(groups, max_active, 1)`，线程数恒为 `kVecWarps*32 = 128`：

`src/ops/linear/gguf/ggml_bridge_vec.cuh:1611-1615`
```cpp
    const int per_block = kVecWarps * (Fused ? 1 : 2);
    const int groups    = (args.rows + per_block - 1) / per_block;
    ninfer::pdl::launch_arch(dim3(groups, max_active, 1), kVecWarps * 32, 0, stream,
                             moe_kernel<type, T, Fused, Cooperative>, args);
    check(cudaGetLastError(), "moe product launch");
```

- `blockIdx.x` → **权重行组**（`args.rows` = 该投影的输出行数，如 640/2560）
- `blockIdx.y` → **第 y 个活跃专家**（不是 token！）
- `threadIdx.x>>5` → warp，每 warp 拿 `kRows=2` 行权重

`src/ops/linear/gguf/ggml_bridge_vec.cuh:1156-1170`
```cpp
    const int expert               = p.active[blockIdx.y];
    const int begin                = p.bounds[expert];
    const int end                  = p.bounds[expert + 1];
    const std::uint8_t* first      = p.first[expert];
    const std::uint8_t* second     = Fused ? p.second[expert] : nullptr;
    const int warp                 = threadIdx.x >> 5;
    const int lane                 = threadIdx.x & 31;
    const int k                    = p.k;
    const int slices               = k / 32;
    const int step                 = Fused ? 1 : kRows;
    const std::int64_t lane_offset = std::int64_t(lane / kPerBlock) * D::kBlockBytes;
    const int sub                  = lane % kPerBlock;

    for (int row0 = (blockIdx.x * kVecWarps + warp) * step; row0 < p.rows;
         row0 += gridDim.x * kVecWarps * step) {
```

文件头注释也明写 warp 拥有的是**行**、lane 切的是 **K 维**：

`src/ops/linear/gguf/ggml_bridge_vec.cuh:3-7`
```cpp
// The vector kernel: products of a GGUF matrix with one to eight q8 activation columns. A warp owns
// two rows; lane l takes the 32-value slices l, l + 32, ... of each. Every slice of a row is decoded
// once into eight int8x4 words in value order (word i holds values 4i..4i+3) plus the factors of its
// type, then dotted with that slice of every column. The activation is planar: int8 values
// [columns][K] and one (d, sum of x) half2 per 32 values [columns][K / 32], ggml's q8_1 numbers.
```

token 是**内层循环的列**，`T` 个一批：

`src/ops/linear/gguf/ggml_bridge_vec.cuh:1182-1195`
```cpp
        for (int c0 = begin; c0 < end; c0 += T) {
            const int n = min(T, end - c0);
            int pair[T], column[T];
#pragma unroll
            for (int j = 0; j < T; ++j) {
                pair[j]   = p.sorted[c0 + min(j, n - 1)];
                column[j] = pair[j] / p.column_group;
            }
            float acc[kRows][T];
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
#pragma unroll
                for (int j = 0; j < T; ++j) { acc[r][j] = 0.0f; }
            }
```

#### 1b. 归约：warp 内 butterfly + **跨 block 的 atomicAdd（定点）**

归约本体只在 warp 内（`__shfl_xor_sync`，offsets 16/8/4/2/1），**没有 shared memory 累加、没有跨 warp shuffle**：

`src/ops/linear/gguf/ggml_bridge_vec.cuh:1230-1241`
```cpp
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
#pragma unroll
                for (int j = 0; j < T; ++j) {
                    if (j >= n) { break; }
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        acc[r][j] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][j], o);
                    }
                }
            }
            if (lane != 0) { continue; }
```

但**跨专家（跨 block）的加权求和走 atomicAdd**，用 2^-32 定点保证与顺序无关：

`src/ops/linear/gguf/ggml_bridge_vec.cuh:1254-1266`
```cpp
                        float value           = acc[r][j];
                        if (p.gate != nullptr) { value *= vec_gate(p.gate[at], p.activation); }
                        if (p.weighted != nullptr) {
                            // 2^-32 fixed point, saturated far beyond any real activation.
                            atomicAdd(p.weighted + std::int64_t(pair[j] / p.per_token) * p.rows +
                                          row,
                                      static_cast<unsigned long long>(
                                          fixed_product(value, p.weights[pair[j]])));
                        } else if (p.out_f32 != nullptr) {
                            p.out_f32[at] = value;
                        } else {
                            p.out_bf16[at] = __float2bfloat16(value);
                        }
```

`__shared__` 只用于**只读量化表**（`table[kTable]`，:1150-1155）与 decode 路径的激活/中间量化平面，**不用于归约**。
`Cooperative` 模板参数只影响**权重加载**的 lane 间共享（`__shfl_xor_sync(...,1,8)` 取邻居 lane 的 uint4），不影响归约：`ggml_bridge_vec.cuh:421-427`、`:485-495`、`:275-284`。

> 注意区分：warp 内归约这一点**与上游 dense 核相同**，并不是 MoE 核独有的「per-token-warp」性质。上游 dense `mul_mat_vec_q` 同样是 warp 内 butterfly；差别在上游 MoE 核把 token 放到 warp 维，而**本 fork 把 token 放到寄存器列维**。

#### 1c. 每线程活跃寄存器集（随 T 线性增长的数组，逐个核点名）

| 核 | file:line | 随 T 增长的每线程数组 | 估算寄存器（推断） |
|---|---|---|---|
| `vec_rows`（dense） | `ggml_bridge_vec.cuh:814`、`:834-835`、`:862-863` | `float acc[2][T]`、`int a[T][8]`、`float d[T],sum[T]`、`float tail[T]` | ≈14T + Slice(22) |
| `moe_kernel` | `:1184`、`:1190`、`:1198-1199` | `int pair[T],column[T]`、`float acc[2][T]`、`int a[T][8]`、`float d[T],sum[T]` | ≈14T + Slice |
| `moe_rows_kernel` | `:1332`、`:1338`、`:1385` | `int pair[T],column[T]`、`float acc[4][T]`、`float tail[T]`（`a[8]` 在循环内，**不**随 T 增长） | ≈7T + 8 + Slice |
| `moe_decode_up_kernel` | `:1869`、`:1884-1885` | `float acc[2][2][T]`、`int a[T][8],qs_sum[T]`、`float d[T],sum[T]` | ≈15T × **3 次 unroll 展开** |
| `moe_decode_down_kernel` | `:2052`、`:2062-2063` | `float acc[4][2][T]`、`int a[T][8],qs_sum[T]`、`float d[T],sum[T]` | ≈19T + Slice |
| `moe_decode_down_rows_kernel` | `:2204`、`:2216` | `unsigned long long total[2][T]`（=4T 个 32bit 寄存器）；`acc[4][2]` 与 T 无关 | ≈4T + 常量 |

`moe_kernel` 的 `a[T][8]` 原文（这就是本机侧调研指认的那一处，**在 MoE 核里同样存在**）：

`src/ops/linear/gguf/ggml_bridge_vec.cuh:1196-1217`
```cpp
            for (int it = 0; lane + 32 * it < slices; ++it) {
                const int s = lane + 32 * it;
                int a[T][8];
                float d[T], sum[T];
#pragma unroll
                for (int j = 0; j < T; ++j) {
                    if (j >= n) { break; }
                    const float2 ds = __half22float2(p.ds[std::int64_t(column[j]) * slices + s]);
                    d[j]            = ds.x;
                    sum[j]          = ds.y;
                    const auto* q =
                        reinterpret_cast<const int4*>(p.qs + std::int64_t(column[j]) * k + 32 * s);
                    const int4 v0 = q[0], v1 = q[1];
                    a[j][0] = v0.x; a[j][1] = v0.y; a[j][2] = v0.z; a[j][3] = v0.w;
                    a[j][4] = v1.x; a[j][5] = v1.y; a[j][6] = v1.z; a[j][7] = v1.w;
                }
```

**决定性证据：fork 自己已经在 T=8 上观测到寄存器溢出，并把 up 核的 chunk 硬砍到 4。**

`src/ops/linear/gguf/ggml_bridge_vec.cuh:2347-2355`
```cpp
    // Eight columns at once spill the unrolled loads out of registers: wider calls take four at
    // a time.
    const auto launch = [&]<bool Cooperative>() {
        switch (chunk) {
        case 1: return vec::moe_decode_up_chunk<type, 1, Cooperative>(args, stream);
        case 2: return vec::moe_decode_up_chunk<type, 2, Cooperative>(args, stream);
        default: return vec::moe_decode_up_chunk<type, 4, Cooperative>(args, stream);
        }
    };
```

这条注释直接反驳「寄存器压力很小（每线程 tmp[2]）」的外部结论：本 fork 的 up 核在 **8 列时就已溢出**，`moe_decode_up_launch` 对任何 `chunk>=4` 一律实例化 `T=4`。原因是 `:1880-1881` 把 `kSliceIters = (2560/32+31)/32 = 3` 次 slice 迭代**全部 `#pragma unroll` 且加载无条件**（`:1878-1879` 注释明写「every load is unconditional … so nothing orders one pass's loads after another's products」），于是 3 份 `a[T][8]` 同时在飞：T=8 时约 3×64=192 个 int 寄存器仅用于激活。

#### 1d. 「8」不只是 launch_bounds，还是**共享内存维度 + host ABI 结构 + 静默截断**

1. `launch_bounds` 确实只有 128/512 线程（`kVecWarps=4` → `:29`；`kUpWarps=16` → `:1776`；`kDownWarps=8` → `:2157`），**这部分外部调研说对了**，sm89 每 block 1024 线程有余量。但线程数不是瓶颈。
2. **硬编码 token 上限 `kDecodeTokens = 8`**，且它决定共享内存数组维度：

`src/ops/linear/gguf/ggml_bridge_vec.cuh:1646-1647`
```cpp
inline constexpr int kDecodeTokens = 8;
inline constexpr int kDecodeK      = 2560;
```

`src/ops/linear/gguf/ggml_bridge_vec.cuh:1804-1805`
```cpp
    __shared__ int pairs[kDecodeTokens], columns[kDecodeTokens], count, expert_shared;
    __shared__ float group[kDecodeTokens][kUpRows];
```

`src/ops/linear/gguf/ggml_bridge_vec.cuh:1992-1996`
```cpp
    __shared__ __align__(16) std::int8_t qs[kDecodeTokens * kWidth];
    __shared__ half2 ds[kDecodeTokens * (kWidth / QK8_1)];
    __shared__ int qsum[kDecodeTokens * (kWidth / QK8_1)];
    __shared__ __align__(16) std::uint32_t table[kTable];
    __shared__ int pairs[kDecodeTokens], slots_of[kDecodeTokens], count, expert_shared, source;
```

3. **超过 8 个 pair 的专家会被静默丢弃**（不是报错）：

`src/ops/linear/gguf/ggml_bridge_vec.cuh:1756-1767`
```cpp
    for (int base = slot; base < slots; base += 32) {
        const int q          = base + lane;
        const bool mine      = q < slots && (ids != nullptr ? ids[q] : 0) == e;
        const unsigned found = __ballot_sync(0xFFFFFFFFu, mine);
        const int at         = n + __popc(found & ((1u << lane) - 1u));
        if (mine && at < kDecodeTokens) {
            pairs[at]   = q;
            columns[at] = q / per_token;
        }
        n += __popc(found);
    }
    return min(n, kDecodeTokens);
```

4. **host 侧 ABI 结构体里也是 `[8]`**，扩行要改结构体尺寸 → 所有 scratch 分配/图捕获跟着改：

`src/ops/linear/gguf/ggml_bridge_args.h:48-54`
```cpp
struct MoeDecodeRecord {
    // The slot's expert and the id set it came from (0: ids_a, 1: ids_b), with that expert's
    // pairs in ascending order and their tokens; n == 0 when the slot is negative in its set or
    // repeats an earlier slot's expert.
    std::int32_t expert = -1, n = 0, source = 0, reserved = 0;
    std::int32_t pairs[8] = {}, columns[8] = {};
};
```

5. `moe_launch_fused` 的 chunk 只接受 1/2/4/8，`launch_columns`/`jobs_columns` 只接受 1..8，`cooperative_loads` 对 `width>8` 直接返回 false：

`src/ops/linear/gguf/ggml_bridge_vec.cuh:1618-1633`
```cpp
template <ggml_type type, bool Fused, bool Cooperative = false>
void moe_launch_fused(const MoeVecArgs& args, int max_active, int chunk, cudaStream_t stream) {
    switch (chunk) {
    case 1:
        return moe_launch_chunk<type, 1, Fused, Cooperative>(args, max_active, stream);
    case 2:
        return moe_launch_chunk<type, 2, Fused, Cooperative>(args, max_active, stream);
    case 4:
        return moe_launch_chunk<type, 4, Fused, Cooperative>(args, max_active, stream);
    case 8:
        return moe_launch_chunk<type, 8, Fused, Cooperative>(args, max_active, stream);
    default:
        break;
    }
    throw std::invalid_argument("gguf moe product: chunk must be 1, 2, 4 or 8");
}
```

`src/ops/linear/gguf/ggml_bridge_vec.cuh:36-43`
```cpp
bool cooperative_loads(int width) {
    if (width < 1 || width > 8) { return false; }
    if constexpr (Family != VectorFamily::Dense) {
        if (width != 1 && width != 2 && width != 4 && width != 8) { return false; }
        if constexpr (Family == VectorFamily::MoeUp) {
            if (width > 4) { return false; }
        }
    }
```

#### 1e. Q1 结论

**扩行 = 大改，不是改 launch_bounds。** 依据（全部代码明写，除寄存器数字为推断）：
- 结构上 token 在**寄存器列维**而非 warp 维（`:1182-1198`、`:1867-1898`、`:2050-2076`）；
- `a[T][8]` / `acc[R][T]` 随 T 线性增长，且 up 核把 3 次 slice 迭代全展开、加载无条件 → **T=8 已实测溢出**（`:2347-2348` 注释 + `:2353` 强制 T=4）；
- 8 还钉在 `kDecodeTokens`（`:1646`）、共享内存维度（`:1804-1805`、`:1992-1996`）、host ABI `MoeDecodeRecord::pairs[8]`（`ggml_bridge_args.h:53`）、以及 `decode_pairs` 的**静默截断**（`:1761`、`:1767`）里；
- 唯一「便宜」的例外是 `moe_rows_kernel`（`a[8]` 不随 T 增长，≈7T）与 `moe_decode_down_rows_kernel`（≈4T），但前者只在 `(k/32)%32 != 0` 时启用（`:1596-1609`），后者只在 `T==1 && records && !y` 即**单 token decode** 时启用（`:2291-2297`），都覆盖不了多行 verify 的主路径。

**对架构路线的含义**：把 verify 拆成多个 ≤8 行子调用（chunk 化）是**沿用现有已验证结构**的低成本路；扩到 16/32 需要重构寄存器分块（把 `a[T][8]` 改成循环内 `a[8]`、把 `acc[R][T]` 分块）+ 改共享内存维度 + 改 host ABI + 重新做逐位一致性验证。

#### 1f. 重要范围修正：inkling2 走的是 `moe_kernel`，**不是** `moe_decode_*` 融合核

锚点提到的 `:1635-1646`「decode 核与 moe_kernel 逐位一致」注释属于 `moe_decode_up/down/prep` 家族。核查调用方后确认：**inkling2 不用这一家族**。

- inkling2 的 MoE 只调 `gguf::moe_vector_product`：`src/models/inkling2/executor.cpp:1685`、`:1691`、`:2617`、`:2620`（全仓 grep 无 `moe_decode_*` 调用）。
- `moe_decode_up/down/prep` 的调用方是 `src/ops/moe_experts/moe_experts_gguf.cu:654/665/706/738/861/893`，而该 op 层的使用者是 **qwen4_exp**（`src/models/qwen4_exp/executor.cpp`），不是 inkling2。

所以 Q1 的裁决对 inkling2 的**主路径**依据是 `moe_kernel`（`:1142`，`a[T][8]` 在 `:1198`）与 `moe_rows_kernel`（`:1285`，`acc[4][T]` 在 `:1338`）；`moe_decode_up_kernel` 的「T=8 已溢出」注释是**同源的旁证**（同一套 `a[T][8]` 写法），不是 inkling2 直接路径。两者结论一致。

---

### Q2・dense 向量核的归约配置是否随行数变化？——**GGUF 路径：钉死 4 warp，不随列数变；NVFP4 路径：显式钉死 ncols_dst=1 的 4 warp 配置。**

#### 2a. GGUF dense（inkling2 走这条）：没有 `calc_nwarps` 等价物，warp 数与 K 切分都与 T 无关

`kVecWarps` 是**编译期常量 4**，不查表、不看列数：

`src/ops/linear/gguf/ggml_bridge_vec.cuh:29`
```cpp
inline constexpr int kVecWarps = 4;
```

`src/ops/linear/gguf/ggml_bridge_vec.cuh:937-938`
```cpp
template <ggml_type type, int T, bool Fused, int KS, bool Cooperative = false>
__launch_bounds__(kVecWarps * 32) __global__ void kernel(VecArgs p) {
```

launch 是**一维 grid**（只有行组维，没有 token 维），线程数恒 128：

`src/ops/linear/gguf/ggml_bridge_vec.cuh:994-1000`
```cpp
    const int per_block = kVecWarps * (Fused ? 1 : 2);
    const int groups    = (args.rows + per_block - 1) / per_block;
    const int blocks    = std::min(groups, resident * device_facts().sm_count);
    VecArgs a           = args;
    a.prefetch          = prefetch_dependent(stream);
    ninfer::pdl::launch_arch(blocks, kVecWarps * 32, 0, stream,
                             kernel<type, T, Fused, KS, Cooperative>, a);
```

K 维切分是**lane 跨步**（lane l 取 slice l, l+32, …），`full`/`rem`/`items` 只由 K 决定，**式子里没有 T**：

`src/ops/linear/gguf/ggml_bridge_vec.cuh:851-857`
```cpp
        } else if constexpr (kSpreadForm<type>) {
            const int full = slices / 32, rem = slices % 32, items = kRows * rem;
            for (int it = 0; it < full; ++it) { slice(it); }
            // At most two rounds: kRows * rem < 64.
            for (int round = 0; 32 * round < items; ++round) {
                const int item = lane + 32 * round;
                float tail[T];
```

归约只有 warp 内 butterfly，**无跨 warp shared 累加**：

`src/ops/linear/gguf/ggml_bridge_vec.cuh:886-895`
```cpp
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
#pragma unroll
            for (int j = 0; j < T; ++j) {
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    acc[r][j] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][j], o);
                }
            }
        }
```

**推断（非代码明写）**：因为每个 `(row, column)` 的部分和序列 = 「lane 自己的 slice 顺序」+「tail 轮次顺序」+「固定 butterfly」，三者都只依赖 K 与 lane，不依赖 T，所以 dense 向量核在 T=1..8 之间**每行结果按构造逐位一致**。代码明写的支持性注释在 `:783-787`（"A lane's sum adds the same products in the same order, so every row's sum keeps its bits."）。

**两个必须记住的边界**：
1. **超过 8 列就换核家族**，不再是同一套归约。`kMaxVectorColumns = 8`（`src/ops/linear/gguf/ggml_bridge.h:59-60`），更宽走 matrix/mmq，而 mmq 的线程数**确实查表随 J 变**：
   `src/ops/linear/gguf/ggml_bridge_mmq.cuh:267-280`
   ```cpp
   __launch_bounds__(ggml_cuda_mmq_get_nthreads(type, J, false),
                     ggml_cuda_mmq_get_occupancy(type, J, false)) static __global__
       void moe_mul_mat_q(...) {
       ...
       constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(type, J, false) / warp_size;
   ```
   `third_party/ggml-quants/src/ggml-cuda/mmq.cuh:310-312`
   ```cpp
   static constexpr __device__ int ggml_cuda_mmq_get_nthreads(ggml_type type, int J, bool fallback, ggml_prec prec_src1 = GGML_PREC_Q8) {
       return ggml_cuda_mmq_get_config(type, J, fallback, prec_src1).nthreads;
   }
   ```
   → 这正是上游 `calc_nwarps` 的等价物，**只在 matrix 路径存在**，向量路径没有。
2. `Cooperative` 模板开关**确实随列数变**（`cooperative_loads` 查 `device_route_schedule(key, width)`，`:44-52`），但它只改**权重加载方式**，解码出的 `Slice` 完全相同，因此按构造不影响算术：
   `src/ops/linear/gguf/ggml_bridge_vec.cuh:419-435`
   ```cpp
        const uint4* qs     = reinterpret_cast<const uint4*>(b + 16 + 32 * (u / 2));
        uint4 a0, a1;
        if constexpr (Cooperative) {
            const unsigned mask = 0xFFu << (threadIdx.x & 24);
            const uint4 own = qs[u & 1];
            const uint4 peer = make_uint4(__shfl_xor_sync(mask, own.x, 1, 8),
                                          __shfl_xor_sync(mask, own.y, 1, 8),
                                          __shfl_xor_sync(mask, own.z, 1, 8),
                                          __shfl_xor_sync(mask, own.w, 1, 8));
            a0 = (u & 1) ? peer : own;
            a1 = (u & 1) ? own : peer;
        } else {
            a0 = qs[0];
            a1 = qs[1];
        }
   ```
   （`a0/a1` 两个 uint4 与非 cooperative 分支取的是同一对字，只是其中一个改由邻居 lane shuffle 送来。）

#### 2b. NVFP4 mmvq 路径（**上游 mmvq 的真正移植处**，inkling2 不走）：显式钉死 4 warp + 固定跨 warp 吸收顺序

这是 fork 里唯一逐字移植上游 `mul_mat_vec_q` 的地方，注释直接点名 `calc_nwarps`：

`src/ops/linear/nvfp4/nvfp4_mmvq_host.h:45-50`
```cpp
// A block owns its output rows outright, so every weight byte of a row is read exactly once no matter
// how narrow the call; four warps share each row's K and meet in shared memory at the end -- llama's
// calc_nwarps for the generic table at ncols_dst = 1.
constexpr int kWarps   = 4;
constexpr int kThreads = kWarps * 32;
constexpr int kWarpSize = 32;
```

即：**把上游 ncols_dst=1 的 4-warp 配置钉死用于 1..8 全部宽度**，正是为了消除上游「1–4 行 4 warps / 5–8 行 2 warps」带来的 K 切分漂移。跨 warp 归约在 shared memory，吸收顺序固定 `w=1..3`：

`src/ops/linear/nvfp4/nvfp4_mmvq_mma.cuh:142-173`
```cpp
    // llama's reduction, minus what it needed and we do not: every warp reduces by shuffle and parks
    // its column partials in shared memory for warp 0 to absorb. The rows this block owns share the
    // shuffle but not a reduction axis -- each row's columns are independent sums.
    __shared__ float reduced[kWarps][R][NC > 1 ? NC : 1];
#pragma unroll
    for (int off = kWarpSize / 2; off > 0; off >>= 1) {
        ...
    }
    if (lane == 0) { ... reduced[warp][r][j] = acc[r][j]; }
    __syncthreads();

    if (tid >= NC) { return; }
    const auto epilogue = linear_output_tile<R>(output, row_begin);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float total = reduced[0][r][tid];
#pragma unroll
        for (int w = 1; w < kWarps; ++w) { total += reduced[w][r][tid]; }
        if (tid < tokens) { epilogue.store(row_begin + r, tid, total * alpha_half); }
    }
```

一个**看似危险但实际安全**的细节：`R`（每 block 共享激活的行数）在 NC=8 时从 2 跳到 4（`nvfp4_mmvq_launch.cuh:68-75`），但 R 不改 K 切分也不改归约轴，代码明写逐位不变：

`src/ops/linear/nvfp4/nvfp4_mmvq_mma.cuh:46-50`
```cpp
// R is a *load-sharing* factor, not a tile: the block's activation reads are the expensive stream
// (NC * k bytes per row against k/2 bytes of weight), so the column loop sits outside the row loop
// and one fetched activation word feeds every row the block owns. Each row still walks the same
// groups in the same order, so its accumulator sees the same terms in the same sequence as R = 1 and
// the result is bit-identical, not merely close.
```

该路径的寄存器压力也**远小于** GGUF 路径：`float acc[R][NC]`（`:85`）+ `unsigned q[R][4]`（`:96`，与 NC 无关），且主循环**故意不展开**：

`src/ops/linear/nvfp4/nvfp4_mmvq_mma.cuh:92-95`
```cpp
    // Deliberately not unrolled: unrolling two trips does pair the weight loads, but it costs enough
    // registers to drop block residency, and every width in this band then loses back more than the
    // pairing saves. Decode calls live in this band.
    for (std::int32_t g = tid; g < groups; g += kThreads) {
```

> 这条路径的存在说明：**「per-block 拥有行、4 warp 共享 K、shared 归约」这种上游 dense 形态在本 fork 里是被有意识保留并钉死配置的**；但它服务的是 NVFP4 量化族（`src/ops/linear/nvfp4/`、`attn_input_proj/nvfp4/`、`gdn_input_proj/nvfp4/`），inkling2 的 GGUF 权重不走它（`src/models/inkling2/executor.cpp` 全文无 nvfp4 引用）。**不要把它误当成 inkling2 的 MoE 核。**

---

### Q3・decode 与多行 verify 的融合形态是否一致？——**一致。inkling2 两条路都是「非融合 + 独立 SiTU/silu epilogue 核」，不存在上游那种 ncols_dst=1 专属融合。**

#### 3a. inkling2 从不使用融合 epilogue

`Epilogue` 有三档（`src/ops/linear/gguf/ggml_bridge_args.h:18-22`）：
```cpp
enum class Epilogue : int {
    Store,       // out = y
    Accumulate,  // out = out + y
    GateProduct, // out = act(gate) * y, gate read from a float plane
};
```

inkling2 的 dense 向量出口只设 `f32` 与 `column_stride`，`epilogue` 保持默认 `Store`，**decode 与多行共用同一个函数**：

`src/models/inkling2/executor.cpp:1774-1782`
```cpp
    // out[:, c] = W x_c for the q8_1 rows x: FP32 columns `column_stride` apart, from row `row`.
    void vector_f32(const void* x, const Weight& w, int t, float* out, int column_stride,
                    int row = 0) {
        gguf::VectorOutput o;
        o.f32           = out + row;
        o.column_stride = column_stride;
        gguf::vector_product(ops::detail::gguf_type(w.qtype), w.qdata, row_bytes(w), w.n, w.k, x,
                             t, o, stream);
    }
```

全文件 grep：inkling2 executor **无 `GateProduct`、无 `epilogue` 赋值、无 `vector_swiglu` 调用**。

#### 3b. MoE 的 GLU 是独立核，且**按 pair 分 block，与 call 的 token 数无关**

`src/models/inkling2/executor.cpp:1683-1692`
```cpp
            gguf::MoeOutput rows;
            rows.f32 = gu;
            gguf::moe_vector_product(p.gate_up_type, gate_up, routing, max_active, k, k, act, t,
                                     rows, chunk, on);
            situ_q8(gu, pairs, pair_scale, act2, on);
            gguf::MoeOutput out;
            out.weighted = fixed;
            out.weights  = weights;
            gguf::moe_vector_product(p.down_type, down, routing, max_active, 1, k, act2, pairs, out,
                                     chunk, on);
```

`rows.f32 = gu` → `moe_kernel` 走 `p.out_f32[at] = value` 分支（`ggml_bridge_vec.cuh:1262-1263`），**不碰 `p.gate`、不碰 `Fused`**。GLU 与 q8_1 量化在下一个核里做：

`src/models/inkling2/kernels.cu:2579-2593`
```cpp
// situ_rows_kernel's middle, then its q8_1 numbers: a warp holds one block of 32 values.
__global__ void situ_q8_kernel(const float* __restrict__ gu, std::int64_t stride, int width,
                               const float* __restrict__ pair_scale, float gate_cap, float up_cap,
                               std::int8_t* __restrict__ qs, half2* __restrict__ ds) {
    ninfer::pdl::arch_enter_glue();
    const int p = blockIdx.x;
    const int r = int(blockIdx.y) * kSituThreads + int(threadIdx.x);
    if (r >= width) { return; } // whole warps: width % 32 == 0
    const float s    = pair_scale[p];
    const float* row = gu + std::int64_t(p) * stride;
    const float g    = ops::silu_detail::mul(row[r], s);
    const float u    = ops::silu_detail::mul(row[width + r], s);
    const float m    = __bfloat162float(__float2bfloat16(situ(g, u, gate_cap, up_cap)));
    ops::gguf::quantize_q8_1_value(m, r, p, qs, ds, width);
}
```

`blockIdx.x = pair`（= token × top_k 的一个 slot），**一个 pair 一个 block**，grid 里没有「call 的 token 数」这个维度参与任何算术。所以 bias/scale/GLU 的计算位置在 t=1 与 t=8 时**完全相同**，q8_1 的 `d = max|x|/127` 也是按该 pair 自己的 32 值组算的，不随 call 宽度变化。

DSpark drafter 的 dense FFN 同理（gate/up 各一次 `vector_f32`，再独立 `silu_mul`）：

`src/models/inkling2/executor.cpp:1124-1128`
```cpp
            vector_f32(x.base, l.gate, b, gu, 2 * w, 0);
            vector_f32(x.base, l.up, b, gu, 2 * w, w);
            kernels::silu_mul(gu, w, b, mid, stream);
            gguf::quantize_vector_activation(mid, w, b, nullptr, act, stream);
            vector_f32(act, l.down, b, y, hidden);
```

#### 3c. decode 与 verify 的**唯一**差别：`chunk`（→ 模板 T）与由此选中的核实例

`src/models/inkling2/executor.cpp:1677-1678`
```cpp
        if (act != nullptr && t <= gguf::kMaxVectorColumns) {
            const int chunk = t <= 1 ? 1 : t <= 2 ? 2 : t <= 4 ? 4 : 8;
```
（另一处同式：`:2609`）

- `chunk=1` 且 `(k/32)%32 != 0` 且非 Fused → 走**专用单列核** `moe_rows1_kernel`（`ggml_bridge_vec.cuh:1600-1602`）；
- `chunk=2/4/8` → `moe_rows_kernel<T>`（`:1604-1605`）；
- `(k/32)%32 == 0` → 一律 `moe_kernel<T>`（`:1613-1614`）。

`moe_rows1_kernel` 是 `moe_rows_kernel<T=1>` 的同算术特化（slice 顺序、tail 分摊、butterfly 全同），fork 自己的注释说明了为什么留两个核：

`src/ops/linear/gguf/ggml_bridge_vec.cuh:1466-1470`
```cpp
// One column a pass, unfused: the form above at T = 1 with each pair's activation pointers taken
// once. It keeps its own kernel: moe_rows_kernel<1> ran an RTX 3090's Inkling 2 decode products
// 2.4% slower with the same instructions bar a few.
template <ggml_type type, bool Cooperative = false>
__launch_bounds__(kVecWarps * 32) __global__ void moe_rows1_kernel(MoeVecArgs p) {
```

其 slice 主循环与 tail 轮次（`:1526-1558`）与 `moe_rows_kernel` 的 `:1358-1413` 逐项对应，`acc[R]` 对应 `acc[R][1]`。

**Q3 结论**：上游「融合只支持 ncols_dst=1，多行退化」的问题**在本 fork 的 inkling2 路径上不存在**，因为 inkling2 **从来不用核内融合**——GLU/scale/量化一律在核外、按 pair 独立做。decode 与 verify 的差别仅是 `chunk` 选中的模板实例，而 fork 明写这些实例逐位一致（`:1136-1138`、`:1274-1281`、`:1643-1644`）。
**未能确认项**：这些「逐位一致」是**注释声称 + 结构推断**，本次纯只读核查**没有运行任何数值对照**，无法给出实测证据。

---

### Q4・host 侧每步是否重建计算图？——**不重建。fork 根本没有 ggml 图；host 侧的「图」就是那段 C++ 直调序列，被 CUDA Graph 捕获后整段跳过，等价于（且强于）上游的 graph reuse。**

（按任务要求，此处**不重复**「CUDA Graph 已存在」这一前序结论，只回答 host 侧重建与否。）

#### 4a. 全仓无 ggml 计算图

对 `src/` 全量 grep `ggml_cgraph` / `ggml_new_graph` / `ggml_build_forward` / `ggml_graph_compute`：**零命中**。fork 只把 ggml 当**量化格式与核函数来源**（`third_party/ggml-quants/`），执行是手写算子直调。所以「每步重建 ggml 图」这项开销在本 fork 里**不存在**——不是被优化掉了，是从来没有。

#### 4b. 权重/访问计划只在构造期建一次

`src/models/inkling2/executor.cpp:419-424`
```cpp
        for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
            layers.push_back(plan_layer(i));
        }
        for (std::size_t v = 0; v < schedule.size(); ++v) {
            const auto [layer, pass] = schedule[v];
            VisitPlan p;
```

`layers`（`std::vector<LayerPlan>`，`:251`）与 `visits`（`:471` push_back）都在 executor 初始化体里建好；`LayerPlan` 存的是权重指针、row_bytes、量化类型、device 指针表（`:130-155`），**每步只读不重建**。

#### 4c. 每步的 shape 推导 + 算子分发 + workspace 分配**全在 `body` 里**，而 `body` 在图回放时不被调用

`src/models/inkling2/executor.cpp:2901-2924`
```cpp
    template <typename Body>
    void run_graph(std::uint32_t key, Body&& body) {
        if (!options.cuda_graphs) {
            body();
            return;
        }
        GraphEntry& entry = graphs[key];
        if (!entry.warmed) {
            CUDA_CHECK(ninfer::wait_for_stream(stream));
            body();
            entry.warmed = true;
            return;
        }
        if (!entry.executable.ready()) {
            // Its kernels release their dependents early (pdl::arch_enter_glue), so the captured
            // launches become programmatic dependents on an sm_90+ device.
            entry.definition.capture(stream, [&] {
                const pdl::ArchScope dependents;
                body();
            });
            entry.executable.instantiate(entry.definition);
        }
        entry.executable.launch(stream);
    }
```

三态：第 1 次 `body()`（warm）→ 第 2 次 `capture(body)` + instantiate → 之后**只 `executable.launch(stream)`，`body` 不再执行**。

而 `body` = `decode_body`，里面正是全部 host 侧每步工作：

`src/models/inkling2/executor.cpp:2876-2894`
```cpp
    void decode_body(int b, bool keep, int row_group = 1) {
        workspace->reset();
        auto scope = workspace->scope();
        Call c;
        c.t              = b;
        c.row_group      = row_group;
        c.q8             = !bf16_rows;
        c.keep           = true;
        c.rows.positions = static_cast<const std::int32_t*>(d_positions.p);
        c.rows.sequences = static_cast<const std::int32_t*>(d_sequences.p);
        c.rows.tokens    = b;
        c.plane          = std::int64_t(b) * hidden;
        c.spark_rows     = b;
        run_with_taps(c, {}, 0, spine ? b : 0);
        if (c.q8) {
            head_logits_q8(c.ffn_q, b, b);
        } else {
            head_logits(c.ffn_bf16, b, 0);
        }
```

`run_with_taps`（`:2822-2868`）里是 `workspace->alloc_bytes(...)` 一串 shape 推导 + 逐 visit 的 `visit(c, v)` 算子分发。**这些在图回放时全部跳过。**

→ **Q4 答案：有等价 reuse，且覆盖面比上游 PR #8366 更宽**（上游 reuse 的是 ggml 图节点/分配，本 fork 连 C++ 侧的 shape 推导、workspace 切分、算子分发循环一起跳过）。

#### 4d. 仍然每步执行的 host 工作（图回放**不能**消除的部分）

`src/models/inkling2/executor.cpp:2926-2947`
```cpp
    void decode(std::span<const std::uint32_t> sequences, std::span<const std::int32_t> tokens) {
        const int b = int(sequences.size());
        ...
        std::vector<std::int32_t> pos(b), seq(b);
        for (int i = 0; i < b; ++i) {
            if (sequences[i] >= options.sequences ||
                std::count(sequences.begin(), sequences.begin() + i, sequences[i]) != 0) {
                throw std::invalid_argument("inkling2 decode: invalid sequence");
            }
            ...
        }
        for (int i = 0; i < b; ++i) { back(sequences[i], positions[sequences[i]] + 1); }
        stage(tokens, pos, seq);
        run_graph(std::uint32_t(b), [&] { decode_body(b, true); });
        for (int i = 0; i < b; ++i) { positions[sequences[i]] += 1; }
    }
```

1. 两次 `std::vector` 堆分配 + **O(b²) 的 `std::count` 去重校验**（`:2935`；verify 侧同式 `:2976`）。
2. `stage()` 里有一次**host 阻塞同步**：
   `src/models/inkling2/executor.cpp:1875-1887`
   ```cpp
    void stage(std::span<const std::int32_t> a, std::span<const std::int32_t> b,
               std::span<const std::int32_t> c, std::span<const std::int32_t> g = {}) {
        staged->synchronize();
        auto* host = static_cast<std::int32_t*>(h_staging->data());
        const std::size_t rows = std::max<std::size_t>(options.prefill_chunk, options.sequences);
        ...
        std::copy(a.begin(), a.end(), host);
   ```
   这是每步一次的 pinned 缓冲复用等待，**不在图里**。
3. `graphs` 是 `std::map<std::uint32_t, GraphEntry>`（`:299`），每步一次红黑树查找（非 hash）。

#### 4e. 图 key 的粒度（对多路投机直接相关）

- decode：key = `b`（batch 行数），`:2946`
- verify：key = `16 + rows`（**总行数**），`:2990-2991`
  ```cpp
        run_graph(16 + std::uint32_t(rows),
                  [&] { decode_body(rows, false, std::min(rows, kernels::kMaxRowGroup)); });
  ```
- DSpark：key = `48 + k`，`:1204`

**推断（代码结构支持，未实测）**：verify 的 key **只含总行数、不含各 lane 的宽度划分**，而 `row_group` 也只由 `rows` 决定；各 lane 的归属靠 device 上的 `d_positions/d_sequences` 表达。所以「同样总行数、不同 lane 划分」的多路 verify **可以共用同一张图**，不会每换一种划分就重捕获。这对多路投机是有利的。

**失效条件（代码明写）**：`options.cuda_graphs == false` 时每步都跑 `body()`（`:2903-2905`）；而 `:1287-1290` 会在序列化拷贝队列的平台上强制关掉它：
```cpp
        if (serialized_copy_queue()) { options.cuda_graphs = false; }
```

---

### Q5・DSpark 有没有 confidence head？——**有，而且是原生的、逐草稿位置的、语义明确的「drafter 自己 greedy 选中 token 的 softmax 概率」，取值 (0,1]，已被 `--draft-min-p` 使用。**

#### 5a. 它是 recurrent head 的一部分，不是额外接的头

`src/models/inkling2/kernels.h:449-455`
```cpp
// One step of the recurrent head (rank 256) over draft row `row` of a block:
//   joint  = W [state; embed[prev]; hidden[row]; context] + bias     (W FP32 [768][512 + 2 hidden])
//   logits = cap tanh((base[row] + c + M tanh(joint[512:768])) / cap)    over `vocab`
//   prev   = the first maximum; confidence[row - 1] = its probability; drafts[row - 1] = prev
//   state  = tanh(joint[256:512]) + sigmoid(joint[0:256]) (state - tanh(joint[256:512]))
```

`SparkStepArgs` 里 `drafts` 与 `confidence` 并列，都是 `[block - 1]`：

`src/models/inkling2/kernels.h:473-476`
```cpp
    std::int32_t* prev = nullptr;    // [1]
    std::int32_t* drafts = nullptr;  // [block - 1]
    float* confidence = nullptr;     // [block - 1]
    float* joint = nullptr;
```

#### 5b. 语义与取值范围：`1 / softmax_denominator` = argmax 的概率

`src/models/inkling2/kernels.cu:2962-2974`
```cpp
__global__ void __launch_bounds__(kSparkPartials) spark_pick_final_kernel(SparkStepArgs a) {
    ninfer::pdl::arch_enter_glue();
    Pick p;
    const int b = threadIdx.x;
    p.top   = a.partials[3 * b];
    p.index = __float_as_int(a.partials[3 * b + 1]);
    p.sum   = a.partials[3 * b + 2];
    p       = block_pick(p);
    if (threadIdx.x == 0) {
        *a.prev                   = p.index;
        a.drafts[a.row - 1]       = p.index;
        a.confidence[a.row - 1]   = 1.0f / p.sum;
    }
```

`p.sum` 是**在线 softmax 的分母**（以最大 logit 为基准的 `Σ exp(x − top)`），见分块归约：

`src/models/inkling2/kernels.cu:2943-2953`
```cpp
    Pick p;
    for (int v = lo + threadIdx.x; v < hi; v += blockDim.x) {
        const float x = a.logits[v];
        if (x > p.top) {
            p.sum   = p.sum * expf(p.top - x) + 1.0f;
            p.top   = x;
            p.index = v;
        } else {
            p.sum += expf(x - p.top);
        }
    }
```

所以 `confidence = 1/p.sum = exp(top)/Σexp(x)` = **该位置 greedy argmax token 在 drafter 分布下的概率**。
- **是概率，不是 logit，不是阈值**；
- 取值 **(0, 1]**（`p.sum >= 1`，因为最大项贡献 1）；
- 是**drafter 的自信度**，**不是 target 模型下的接受概率**——两者不同，做跨 lane 排序时只能当「代理指标」，不能当真实存活概率。
- 注意 logits 已经过 `cap tanh(·/cap)` 软上限（`kernels.h:451`，`sa.cap = config.logit_softcap`，`executor.cpp:1166`），所以概率是**软上限后分布**的概率。

#### 5c. 已被 `--draft-min-p` 使用（Inkling 2 的 DSpark 明确在支持列表里）

CLI：`apps/cli/options.cpp:543-544`
```cpp
        } else if (arg == "--draft-min-p") {
            options.speculative.draft_min_p = parse_float(value(arg), "draft-min-p", 0.0F, 1.0F);
```

消费点（**截断语义：保留第一个低于地板的草稿，砍掉它之后的**）：

`src/runtime/engine/inkling2_core.cpp:2388-2399`
```cpp
        for (std::size_t j = 0; j < rows.size(); ++j) {
            std::uint32_t length = steps;
            for (std::uint32_t i = 0; i < steps; ++i) {
                const float p = confidence[j * steps + i];
                if (!std::isfinite(p)) {
                    throw std::runtime_error("Inkling 2: non-finite draft confidence");
                }
                if (draft_floor > 0 && length == steps && p <= draft_floor) { length = i + 1; }
                // A draft outside the sampled vocabulary ends the proposal before it.
                const std::int32_t id = drafted[j * steps + i];
                if (length > i && (id < 0 || std::uint32_t(id) >= domain)) { length = i; }
            }
```

`draft_floor` 来自 `options.speculative.draft_min_p`（`inkling2_core.cpp:693`），自动默认 0.5（`src/runtime/engine/engine.cpp:207-208`，`kAutomaticDSparkMinP`）。

#### 5d. 对「跨 lane 按存活概率排序分配行预算」的直接可用性

**已经是 per-lane × per-position 的 host 侧 FP32 矩阵**，不需要新加通路：

`src/runtime/engine/inkling2_core.cpp:2384-2386`
```cpp
        std::vector<std::int32_t> drafted(rows.size() * steps);
        std::vector<float> confidence(rows.size() * steps);
        instance.executor->draft(sequences, anchors, steps, drafted, confidence);
```

索引 `confidence[j * steps + i]` = 第 j 个 request（lane）第 i 个草稿位置。设备侧缓冲与 pinned D2H：

`src/models/inkling2/executor.cpp:966-971`
```cpp
        d->state   = DeviceBuffer(std::size_t(rank) * 4);
        d->prev    = DeviceBuffer(4);
        d->drafts  = DeviceBuffer(std::size_t(d->block) * 4);
        d->confidence = DeviceBuffer(std::size_t(d->block) * 4);
        d->host   = std::make_unique<PinnedHostBuffer>(std::size_t(d->block) * 8);
```

`src/models/inkling2/executor.cpp:1178-1181`
```cpp
        auto* host = static_cast<std::uint8_t*>(d.host->data());
        CUDA_CHECK(cudaMemcpyAsync(host, d.drafts.p, std::size_t(k) * 4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(host + std::size_t(d.block) * 4, d.confidence.p, std::size_t(k) * 4,
                                   cudaMemcpyDeviceToHost, stream));
```

**两个必须注意的限制（代码明写）**：
1. `Spark::drafts/confidence` 是**单序列**缓冲（`[block]`，无 sequence 维），`spark_draft(sequence, anchor, ...)` 一次只跑一个 sequence（`executor.cpp:1184-1209`）。多 lane 是**上层串行循环**拼出来的：
   `src/models/inkling2/executor.cpp:3022-3026`
   ```cpp
            for (std::size_t j = 0; j < sequences.size(); ++j) {
                spark_draft(sequences[j], anchors[j], drafts.subspan(j * k, k),
                            confidence.subspan(j * k, k));
            }
            return;
   ```
   每 lane 一次 `run_graph(48+k)` + 一次 `copied->synchronize()`（`:1204-1206`）→ **多路时 drafter 侧是串行的，且每 lane 一次 host 同步**，这是行预算之外的另一项成本。
2. `k <= b - 1`（`executor.cpp:1190`），即草稿数受 DSpark block 长度限制。

---

### Q6・MoE 专家权重是否已按 expert-major 分组读？——**是。计数排序分组 + 「权重行外层 / token 列内层」的循环嵌套，每个专家的权重行在一次 pass 内只读一次，组内各 token 各算各的。**

#### 6a. 分组：expert-major 计数排序（两条实现，≤8 行时与 router 融合成一个核）

通用版（一个 1024 线程 block 做 count → scan → place）：

`src/ops/linear/gguf/ggml_bridge.cu:197-201`
```cpp
// One block: the pairs of each expert counted, scanned into bounds, then placed. The experts with
// pairs are listed in ascending order, and so are the column tiles of each tile width that hold
// any pair (MoeRouting::tiles). With `small_active` (moe_sort_routes_split), the experts with 1 to
// `vector_pairs` pairs are listed there as well, and the column tiles of the others in
// `large_tiles`.
```

`src/ops/linear/gguf/ggml_bridge.cu:254-260`
```cpp
    for (int e = first; e < min(first + per, experts); ++e) {
        bounds[e] = run;
        cursor[e] = run;
        run += count[e];
        if (count[e] != 0) { active[listed++] = e; }
        if (split && small(e)) { small_active[small_at++] = e; }
    }
```

inkling2 在 **t ≤ 8** 时用**融合版**：router 与 expert-major 排序在**同一个 launch** 里完成：

`src/models/inkling2/executor.cpp:2561-2566`
```cpp
        const bool sorted = t <= kernels::kSortedRouteRows && e <= kernels::kSortedRouteExperts;
        ...
        if (sorted) {
            ...
            route.sorted = kernels::RouteSort{const_cast<std::int32_t*>(routing.bounds),
                                              const_cast<std::int32_t*>(routing.sorted),
```

`src/models/inkling2/kernels.cu:2554-2557`
```cpp
    int n = 0;
    for (int r = 0; r < a.tokens; ++r) {
        if (pick[r][e] >= 0) { s.sorted[bound + n++] = r * a.top_k + pick[r][e]; }
    }
```

即 `sorted[bounds[e] .. bounds[e+1])` = 专家 e 的 pair 列表，**按 token 行序**。上限常量：`src/models/inkling2/kernels.h:340-341`
```cpp
inline constexpr int kSortedRouteRows    = 8;
inline constexpr int kSortedRouteExperts = 128;
```

#### 6b. 读权重：**行在外层、token 列在内层** → 一个专家的权重行只读一次

`src/ops/linear/gguf/ggml_bridge_vec.cuh:1156-1182`（关键嵌套）
```cpp
    const int expert               = p.active[blockIdx.y];
    const int begin                = p.bounds[expert];
    const int end                  = p.bounds[expert + 1];
    const std::uint8_t* first      = p.first[expert];
    ...
    for (int row0 = (blockIdx.x * kVecWarps + warp) * step; row0 < p.rows;
         row0 += gridDim.x * kVecWarps * step) {
        const std::uint8_t* rowp[kRows];
        ...
        for (int c0 = begin; c0 < end; c0 += T) {
```

- `blockIdx.y` = **专家**（不是 token）；`first[expert]` 是该专家的权重基址，**每 block 取一次**。
- 外层 `row0` 走权重行，内层 `c0` 走该专家的 pair（token）→ **同一行权重的同一 slice 解码一次，喂给 T 个 token 列**：

`src/ops/linear/gguf/ggml_bridge_vec.cuh:1218-1228`
```cpp
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
                    Slice sl;
                    decode_words<D, Cooperative>(
                        rowp[r] + std::int64_t(32 / kPerBlock) * it * D::kBlockBytes, sub, table, sl);
#pragma unroll
                    for (int j = 0; j < T; ++j) {
                        if (j >= n) { break; }
                        acc[r][j] += D::dot(sl, a[j], d[j], sum[j]);
                    }
                }
```

`decode_words` 在 `j` 循环**外面** → 权重解码/读取**每 (行, slice) 一次**，与 token 数无关。各 token 的结果在各自的 `acc[r][j]` 里，互不干扰。

#### 6c. 「一次 pass 读完」的条件：`chunk >= t`（这是扩行时的带宽陷阱）

内层是 `c0 += T`，**若某专家的 pair 数 > T，就要多趟 pass，每趟重读一遍该专家的全部权重行**。fork 用 `chunk = t<=1?1:t<=2?2:t<=4?4:8`（`executor.cpp:1678`、`:2609`）保证 `T >= t`；而每个 token 对同一专家最多贡献 1 个 pair（top-k 按 rank 选**互异**专家）：

`src/models/inkling2/kernels.cu:2442-2451`
```cpp
    if (e < a.experts) {
        int rank = 0;
        for (int j = 0; j < a.experts; ++j) {
            const float other = selections[j];
            rank += other > selection || (other == selection && j < e) ? 1 : 0;
        }
        if (rank < a.top_k) {
            chosen[rank]   = e;
            chosen_p[rank] = p;
        }
    }
```

代码明写的推论：`src/models/inkling2/kernels.cu:2468-2470`
```cpp
// One block, thread (t, e) expert e of row t (at most 8 rows of 128 experts): each row's top_k as
// route_kernel picks them, then the pairs grouped by expert, each expert's in row order. An expert
// holds at most 8 pairs, so it fills one column tile of every width.
```

→ **当前 8 行以内：每个专家的权重恰好读一次。**
→ **推断（重要）**：若把 verify 扩到 16/32 行而 `chunk` 仍封顶 8，则热门专家会有 2–4 趟 pass，**权重 DRAM 流量按 pass 数倍增**。所以「扩行」不只是寄存器问题，还必须同步扩 `chunk`（即 T），否则带宽收益反噬。这条与 Q1 的裁决互相加强。

#### 6d. 对照：确实存在「每 token 各读一遍」的核，但只用于单 token decode

`src/ops/linear/gguf/ggml_bridge_vec.cuh:2152-2159`
```cpp
// The prepared down product of one token, row-major: block x takes rows [16 x, 16 x + 16) of
// every slot's expert, warp w rows 16 x + 2 w and the next. A row's weighted products of all the
// call's pairs are summed in fixed point in registers and added to the sum once, and kDownGroup
// slots' loads are in flight together. (A verification's experts serve several pairs each; the
// expert-major kernel reads their rows once for all of them.)
inline constexpr int kDownWarps = 8;
inline constexpr int kDownGroup = 4;
inline constexpr int kDownSlots = kDecodeTokens * 10;
```

括号里那句是**代码明写的裁决**：verify 用 expert-major（权重读一次），单 token 才用 row-major/slot-major。选择开关：`:2291-2297`（`T == 1 && records != nullptr && y == nullptr`）。**该核属 qwen4_exp 路径，inkling2 不走**（见 Q1f）。

#### 6e. 加权求和与顺序无关（多路时不会因专家完成顺序而漂移）

`src/ops/linear/gguf/ggml_bridge.h:229-235`
```cpp
struct MoeOutput {
    __nv_bfloat16* bf16 = nullptr; // [pairs][rows], or
    float* f32          = nullptr; // [pairs][rows], or
    // sum over a token's pairs of weights[p] * value, as 2^-32 fixed point in two's complement:
    // [tokens][rows] where token = p / per_token. Integer addition is associative, so the sum does
    // not depend on the order the experts finish in. The caller zeroes it first.
    unsigned long long* weighted = nullptr;
```

→ 跨 lane / 跨专家并发累加是**整数定点**，天然顺序无关。这对多路并发投机是有利条件。

## 未完成与原因

1. **没有任何数值/逐位实测**。任务硬性约束为纯只读（不编译、不占 GPU、不加载模型），所以 Q2/Q3 里所有「逐位一致」都只能给到**代码明写的注释声称 + 结构推断**这一级，无法给实测证据。特别是 `ggml_bridge_vec.cuh:774-778` 自己承认：部分 decoder 的 `dot()` 把乘加交给编译器，"which may contract them differently where they are inlined" —— **不同 T 的模板实例是否触发不同的 FMA 收缩，只读源码无法判定**，必须靠 `ptxas -v` / 数值对照。这是 Q2/Q3 结论的主要残余风险。
2. **寄存器数量是估算，不是实测**。Q1c 表格里的「≈14T / ≈7T / ≈15T×3 / ≈19T / ≈4T」是按数组元素数推的，**没有跑 `cuobjdump`/`ptxas -v`**，无法给出真实 register count 与 local memory spill 字节数。唯一的一手证据是 fork 自己的注释 `:2347-2348`（"Eight columns at once spill the unrolled loads out of registers"）。
3. **未能确认 inkling2 实际命中 `moe_kernel` 还是 `moe_rows_kernel`**。选择条件是 `(args.k/32) % 32 != 0`（`:1596-1597`），而 `k` = artifact 里的 `hidden_size` / `moe_intermediate_size`（`src/models/inkling2/config.cpp:79`、`:99` 从 GGUF 读），**不加载模型无法得知**。影响有限：两者的寄存器数组都随 T 线性增长，Q1 裁决不变；但 `moe_rows_kernel`（≈7T）比 `moe_kernel`（≈14T）轻，扩行难度有差别。
4. **未核实上游 `mul_mat_vec_q_moe` 的真实结构**。任务禁止网络调研，本地 `third_party/ggml-quants/src/ggml-cuda/` 下**没有 `mmvq.cu`**（已 ls 确认），所以无法对照上游原文。本报告的裁决是「**本 fork 不具备外部调研所描述的那种结构**」，**不是**「上游那个核不存在」。外部调研对上游的描述本身未被证伪。
5. **`device_route_schedule` 的路由表内容未读**（`src/ops/common/device_route_lookup.h`）。已确认 `Cooperative` 开关只改加载方式、不改算术（`ggml_bridge_vec.cuh:419-435`），但未列出哪些 width 会选中 cooperative，故无法断言「T 变化时一定不会切换 kernel 变体」。
6. **Q5 的 confidence 是否可当「存活概率」用，未做校准核查**。代码语义清楚（drafter 自身 argmax 的 softmax 概率），但它与 target 模型实际接受率的相关性**没有任何本地实测数据**，只读源码无法回答。
7. **Q4 未量化 host 侧残余开销**。`stage()` 的 `staged->synchronize()`、O(b²) 校验、`std::map` 查找都定位到了 file:line，但**没有 profiling 数据**说明它们在每步预算里占多少。

## 建议下一步

按「先证伪成本最低的前提，再动结构」排序：

1. **先做一次纯数值的逐位对照（不扩行）**：固定权重与激活，对同一组 token 分别以 `chunk=1` 逐行调用与 `chunk=8` 一次调用跑 `moe_vector_product`，比对 FP32 输出是否逐位相同。这直接检验 Q2/Q3 的核心假设，也是「拆子调用」路线的**前置判据**——如果 chunk 之间本来就不逐位一致，拆子调用会改变输出，路线要重新评估。成本：一个小 test，无需改核。
2. **用 `ptxas -v` 量一次真实寄存器**：对 `moe_kernel<type,8,...>` 与 `moe_rows_kernel<type,8,...>`（inkling2 实际用的量化类型）编译出 register count / spill stores/loads。把 Q1c 的估算换成实测，才能给「扩到 16 到底溢出多少」的定量答案。注意这只需编译，不需占 GPU 跑模型。
3. **确认 inkling2 artifact 的 `hidden_size` / `moe_intermediate_size`**（读 GGUF 头即可，不需加载权重到 GPU），以定下命中哪个 MoE 核、`(k/32)%32` 是否为 0。这决定扩行改造的具体落点。
4. **若走「拆 ≤8 行子调用」路线，先量带宽代价**：Q6c 指出 `chunk < 专家 pair 数` 会导致权重多趟重读。建议先做一个只读推算 + 一次 ncu DRAM 流量对照（同一 verify，一次 8 行 vs 两次 4 行），确认热门专家的权重流量倍增幅度，再决定子调用切分粒度。
5. **多路行预算分配可以直接用现成 confidence**：`inkling2_core.cpp:2384-2395` 已有 per-lane × per-position 的 host FP32 矩阵，无需新通路。但要先做第 6 项未完成里的**校准核查**（confidence 与实际接受率的相关性），否则排序依据不成立。
6. **drafter 侧的串行 + 每 lane host 同步是独立瓶颈**（`executor.cpp:3022-3026` + `:1204-1206`）。若多路 lane 数上去，这项可能比 verify 行数上限更早成为瓶颈；建议单独立项核查 `Spark` 缓冲能否加 sequence 维、`spark_draft` 能否批量化。