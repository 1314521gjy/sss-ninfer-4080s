# 显卡适配与调优指南

目标：在不同显存、不同带宽的 NVIDIA 显卡上，用同一套 Qwen4-35B-A3B 工件跑到该卡的上限。核心原则是**先保容量，再抢延迟**：显存不够时先把专家挪到 host/disk，速度会降但能跑；显存够时不要开 host 专家，避免 PCIe 往返。

## 1. 先算占用

Qwen4-35B-A3B UD-Q4_K_M + DFlash2 drafter 的权重约 **23.0 GiB**（本机实测）。

```
显存占用 ≈ 权重 + KV/状态 + CUDA Graph + 工作区 + 预留
```

- 8K 上下文、`rk4v4` KV 的 KV 占用不大，主占用是权重。
- 24 GB 卡处于临界：桌面合成、浏览器、视频播放都会占显存，建议关掉后再试全显存模式。
- 32 GB 卡可以全显存 + 8K 上下文 + K=7，本机即此档。
- 显存不足时优先降 `--max-context` / `--kv-capacity`，再降 `--prefill-chunk`，最后才动专家驻留。

## 2. 按显存档位选配置

| 显存 | 专家驻留 | GPU 专家缓存 | 建议 draft | 预期 |
|---|---|---|---|---|
| ≥ 32 GB | `device` | auto | K=7 | 本机实测 403.6–407.0 tok/s（代码） |
| 24 GB | 先试 `device`；紧张则 `host` | auto 或 8–12 GiB | K=7 | 未逐一实测；容量足够时接近 32 GB 档 |
| 16 GB | `host` | 6–8 GiB | K=6 / 7 | 未实测；按 PCIe 带宽与 CPU 核数浮动 |
| 8–12 GB | `host` | 4–6 GiB | K=6 | 未实测；本机强制 host + 6 GiB 实测 108.2 tok/s |
| < 8 GB | `disk` 或 `host` | 0–4 GiB | K=6 | 未实测；预期明显低于上档 |

小显存启动示例：

```powershell
.\start-qwen4.ps1 -Model D:\models\qwen4.ninfer -SmallVram -ExpertCacheMiB 6144 -DraftTokens 6
```

对应手工参数：

```powershell
--expert-residency host --expert-cache-mib 6144 --expert-cpu-threads <物理核数>
```

说明：

- 上表的 108.2 tok/s 是在 32 GB 卡上强制“专家 host + 6 GiB 缓存”测得的，不等于真实 8 GB 卡的绝对值；真实小卡还要扣掉 KV、视觉塔和桌面占用。
- host 专家模式下，CPU 负责未命中专家，PCIe 负责搬运。CPU 需支持 AVX-VNNI 一类指令；内存频率和 PCIe 4.0 x16 都会影响结果。
- 专家缓存不是越大越好：留至少 1 GiB 余量给 KV、CUDA Graph 和工作区，否则会在解码中触发换页，速度断崖。

## 3. 调参顺序

1. **prefill 块大小**：`--prefill-cublas --prefill-chunk 4096` 是本机最优。5K token prompt 实测：2048 → 5866、4096 → 5963、8192 → 5365 tok/s。显存紧时降到 2048。
2. **投机窗口**：先 `--spec dflash2 --draft-tokens 7 --draft-min-p 0.7`；低接受率负载（agent 工具调用、自由写作）回退 6。
3. **KV 精度**：UD-Q4_K_M 默认 `rk4v4`；IQ3_S 默认 `bf16`（Ampere 上 `rk4v4` 的 prefill 慢约 10%）。显存是硬门槛时切 `rk4v4`：131K 省 1.85 GiB、PPL +0.15%；无投机 decode 约 +1.5%，**dflash2 K=7 下 code prompt 299.1→375.4 tok/s（+25.5%）**，详见 [KV-LOW-VRAM.md](KV-LOW-VRAM.md)；`int8` 实测低约 20%，不建议。
4. **专家缓存**：只在小显存档调；从 4 GiB 起，每次加 2 GiB，看是否还在掉速。
5. **CPU 线程**：`--expert-cpu-threads` 设为物理核数；超线程通常无益。
6. **多卡**：容量优先用 `--devices` 层流水线；追求单请求带宽用 `--tensor-parallel`（Qwen3.5 架构支持，Qwen4 请以实测为准）。

## 4. 测量方法

绝对速度会随 GPU 时钟、温度、后台进程漂移。同一 exe 在不同时段可以差 10% 以上。

- 同会话 A/B：两个配置在同一服务生命周期内交替跑，不要跨时段比单点。
- 每点至少 3 轮 × 1000 output token，取中位。
- 用 greedy，固定 prompt；同时记录输出 sha 与投机接受率。
- 位精确的对比（sha 相同、接受数相同）才说明只改了性能，没有改数学。
- 需要 GPU 时间线时用 Nsight Systems；采集 CUDA Graph 内 kernel 必须加 `--cuda-graph-trace=node`，且工作目录用 ASCII 路径（中文路径会让 nsys 静默失败）。

## 5. 已验证不适合的配置

| 配置 | 结果 |
|---|---|
| DFlash2 `--draft-tokens 8` | 启动被拒绝（家族上限 7） |
| `--device-profile calibrate`（Qwen4） | 路由变差，约 200 → 160 tok/s |
| `--lm-head-q4`（Qwen4） | 该加载路径不执行，与不开完全相同 |
| `--verify-head-65k` | 接受率 63.8% → 57.3%，速度 −2.6%，且有损 |
| DFlash2 下 `--ngram-draft-tokens` / suffix copy | 该实现下被禁用，A/B 数字完全相同 |
| 无 `--spec` | 默认可能不启用投机，速度约为投机档一半 |

## 6. Windows 注意事项

- WDDM 会把显存分页到共享内存；显存接近上限时优先加 `--wddm-evictable-budget`。
- 关闭浏览器硬件加速、视频播放、其他 CUDA 进程；用 `nvidia-smi` 确认没有残留进程。
- 电源计划设为高性能；需要稳定时钟时可加 `--gpu-clock-floor <MHz>`（需要管理员权限）。
- 杀毒软件扫描大工件会拖慢首次加载，建议把模型目录加入排除项。

## 7. Linux 注意事项

- 无 WDDM 分页，显存核算更直接；可用 `--kv-host-mib` 把 Qwen3.5 家族的 KV 扩到 host。
- `--expert-direct auto` 可在 NVMe 直读模块加载时把 disk 专家直接写入显存。
- 多卡层流水线与张量并行在 Linux 上支持更完整。

## 8. 参考结果（本机）

RTX 4080 SUPER 32 GB，Qwen4-35B-A3B UD-Q4_K_M + DFlash2 + 65K head，8K 上下文，单请求：

| 场景 | tok/s |
|---|---|
| 代码生成 K=7 | 403.6–407.0 |
| 代码生成 K=6 | 386.5–387.1 |
| Agent 工具调用 K=7 | 348.6–350.8 |
| 数字/表格 K=6 | 454.9 |
| prefill 5K prompt | 5963 |
| 小显存模式（host + 6 GiB） | 108.2（均值） |

这些数字用于判断“是否跑在正确档位”，不是所有显卡的承诺值。
