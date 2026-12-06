# 参数说明

只列影响速度、显存与输出质量的主要参数；完整列表用 `ninfer-serve.exe --help`。默认值取自引擎帮助，**建议值**是本发行版的 Qwen4-35B-A3B 最优配方。

## 0. 推荐默认（Qwen4-35B-A3B）

| 参数 | 建议值 |
|---|---|
| `--spec` | `dflash2` |
| `--draft-tokens` | `7` |
| `--draft-min-p` | `0.7` |
| `--lm-head-draft` | 开 |
| `--artifact-overlay` | `overlays/Qwen4-35B-A3B-proposal-65k.ninfer` |
| `--kv-dtype` | `rk4v4` |
| `--gdn-state-fp16` | 开 |
| `--prefill-cublas` | 开 |
| `--prefill-chunk` | `4096` |
| `--max-context` / `--kv-capacity` | `8192` |
| `--max-concurrency` | `1` |

## 1. 模型与上下文

| 参数 | 默认 | 说明 / 建议 |
|---|---|---|
| `<model.ninfer>` | 必填 | 工件路径，或 `OWNER/REPO[:FILE]` |
| `--model-id` | 工件元数据 | 对外模型名；建议固定，便于客户端切换 |
| `--max-context` | 8192 | 单请求逻辑上下文上限；Qwen4 全显存档建议 8192，长上下文按显存加 |
| `--kv-capacity` | auto | 共享 KV 容量（token）；与 `--max-context` 对齐最省显存 |
| `--max-concurrency` | 1 | 同时解码请求数 1..64；单流低延迟用 1，吞吐场景再升 |
| `--artifact-overlay` | 无 | 挂载组件 overlay；65K proposal head 从这里加载 |
| `--prefill-chunk` | 1024 | prefill 分块 token 数，须为 128 的倍数；host 专家默认 4096 |
| `--prefill-cublas` | 关 | 宽 prefill GEMM 交给 cuBLAS；本配方必开，配合 4096 块 |
| `--fast-prefill-kernel` | 关 | int8/rk* KV 的快速 prompt attention；长 prompt 可试 |
| `--default-max-tokens` | 动态 | 请求未给输出上限时的默认值 |
| `--chat-template` | 工件内 | 覆盖工件自带模板 |
| `--device` | 0 | 单卡编号 |
| `--devices` | 无 | 多卡层流水线，如 `0,1` |
| `--tensor-parallel` | 关 | 多卡张量并行；与 `--devices` 配合 |
| `--tensor-split` | 按带宽/显存 | 各卡比例 |

## 2. 显存与 MoE 专家

| 参数 | 默认 | 说明 / 建议 |
|---|---|---|
| `--expert-residency` | device | `device` 全显存；`host` 专家进 pinned 内存；`disk` 留在工件文件 |
| `--expert-cache-mib` | auto | 专家持久 GPU 缓存；小显存档按“空闲显存 − 1 GiB”设 |
| `--expert-host-mib` | 按可 pin 上限 | host 专家最多 pin 多少 MiB；Windows 受共享内存预算限制 |
| `--expert-cpu-threads` | 物理核数（≤半数 CPU） | CPU 参与专家计算；建议设为物理核数 |
| `--expert-profile` | 内置（若有） | 专家热度表；host 档先用 `--expert-profile-out` 记录 |
| `--expert-dma-share` | auto | 每次调用缓存缺失中 GPU 承担的比例 |
| `--expert-route-bias` | 0 | 提高 GPU 驻留专家的路由分；有损，默认关 |
| `--wddm-evictable-budget` | 关 | Windows 按专用显存预算，避免 WDDM 共享内存换页 |
| `--kv-host-mib` | 0 | Qwen3.5 家族、Linux：KV 扩到 pinned host 内存 |
| `--embedding-residency` | auto | 词嵌入放 GPU 或 host |
| `--device-profile` | auto | 每卡路由 profile；**Qwen4 不要跑 `calibrate`** |

## 3. KV 与精度

| 参数 | 默认 | 说明 / 建议 |
|---|---|---|
| `--kv-dtype` | bf16 | `rk4v4`（推荐）、`rk8v4`、`int8`、`fp8`、`nvfp4`、`k8v4` |
| `--gdn-state-fp16` | 关 | GDN 循环状态用 FP16，host 状态镜像减半；建议开 |
| `--lm-head-q4` / `--lm-head-q6` | 关 | 加载时把输出头压成 Q4/Q6；Qwen4 上 Q4 实测为空操作 |
| `--embedding-q4` / `--embedding-q6` | 关 | 加载时压缩词嵌入 |
| `--mtp-experts-q4` | 关 | Qwen3.6：MTP 专家用文本层格式存储 |
| `--rope-yarn` | 关 | 超过原生窗口时启用 YaRN |
| `--rope-yarn-factor` | 1 | 固定 YaRN 倍率 1..4 |
| `--no-cuda-graph` | 图默认开 | 关闭 CUDA Graph；host/disk 专家在 Windows 默认 eager |
| `--cuda-graph` | 关（host/disk） | 强制 host/disk 专家也走 CUDA Graph |

## 4. 投机解码

| 参数 | 默认 | 说明 / 建议 |
|---|---|---|
| `--spec` | auto | `dflash2`、`mtp`、`dflash`、`dspark`、`dspine`、`none` |
| `--draft-tokens` | 家族相关 | Qwen4/Flash-Next DFlash2 为 1..7；**7 最优，8 会被拒绝** |
| `--draft-min-p` | DFlash2 时 0.7 | 低于置信度提前截断；0.7 为实测最优 |
| `--lm-head-draft` | 工件有 proposal head 时开 | 用 proposal head 做 draft；建议显式打开 |
| `--full-draft-head` | 关 | 即使有 proposal head 也用全输出头 |
| `--verify-head-65k` | 关 | 用 65K head 做 verify；有损且在本机更慢，不建议 |
| `--adaptive-mtp` | 关 | 按存活率自适应窗口；Qwen4 未采用 |
| `--ngram-draft-tokens` | `--spec` 时 15 | suffix copy 宽度；Qwen4 DFlash2 路径实际不生效 |
| `--ngram-min-match` | 12 | suffix copy 最小匹配 4..64 |
| `--lookup-ngram` | 0 | 上下文查找 draft；复制型负载（整文件重写/重命名）可试 12 |
| `--dump-hidden` / `--dmtp-residual` | 关 | 训练/实验用，生产不要开 |

## 5. 采样与思考

| 参数 | 默认 | 说明 / 建议 |
|---|---|---|
| `--temperature` | 模型默认 | 0 为贪心 |
| `--top-p` / `--top-k` / `--min-p` | 模型默认 | 采样参数 |
| `--greedy` | 关 | 强制 temperature 0，便于复现与 A/B |
| `--no-thinking` | 关 | 默认关闭思考；代码场景建议关 |
| `--preserve-thinking` | 关 | 保留历史轮思考内容 |
| `--default-reasoning-effort` | 未设 | `none`..`max`，只在请求未指定且思考开启时生效 |
| `--reasoning-loop` | off | 检测思考循环并停止/收束 |

## 6. 服务与网络

| 参数 | 默认 | 说明 / 建议 |
|---|---|---|
| `--host` | 127.0.0.1 | 监听地址；对外服务再改 0.0.0.0 |
| `--port` | 8080 | 监听端口 |
| `--api-key` | 无 | 请求鉴权 |
| `--admin-token` | 无 | 管理路由（含 `/shutdown`） |
| `--stats-port` | 关 | `/health`、`/stats`、`/metrics` 独立端口 |
| `--cors` | 关 | 浏览器跨域 |
| `--max-request-mib` | 384 | 请求体上限 |
| `--structured-output` | 关 | 启用 JSON/Schema/regex/GBNF 约束 |
| `--vision` | 关 | 图片/视频输入与视觉塔加载 |
| `--vision-residency` | resident | `overlay` 视觉塔驻留 host，按图借用显存；`cpu` 纯 CPU |
| `--log-level` | info | trace/debug/info/warning/error |
| `--request-log-jsonl` | 无 | 落盘完整请求记录 |

## 7. 已知不建议的配置

| 配置 | 原因 |
|---|---|
| `--draft-tokens 8` 及以上（DFlash2） | 家族上限 7，启动被拒绝 |
| `--lm-head-q4`（Qwen4） | 该加载路径不执行，实测与不开完全相同 |
| `--verify-head-65k` | 接受率下降，速度 −2.6%，且为有损 |
| `--device-profile calibrate`（Qwen4） | 选中更差路由，速度从 ~200 掉到 ~160 |
| DFlash2 下依赖 suffix copy | 该实现下 copy drafts 被禁用，参数不产生效果 |
| 无 `--spec` 直接跑 | 默认可能是 `none`，速度只有投机档的一半左右 |
