# 使用指南

本文只覆盖本发行版的使用：环境、模型工件、启动、API 调用、多模型与排障。参数逐项说明见 [PARAMETERS.md](PARAMETERS.md)，按显存调参见 [GPU-TUNING.md](GPU-TUNING.md)。

## 1. 环境要求

- Windows x64（WDDM）；Linux 可从源码构建，见 `docs/build-linux.md`。
- NVIDIA 显卡，计算能力 sm_86 / sm_89 及以上（本发行版在 sm_89 上实测）。
- CUDA 13.3 运行时与 cuBLAS：`cublas64_13.dll`、`cublasLt64_13.dll` 必须在 `PATH` 中。
- 内存：全显存模式建议 32 GB 系统内存；专家放 host 时按专家体积额外预留 pinned 内存。
- 磁盘：模型工件按量化大小预留，Qwen4-35B-A3B UD-Q4_K_M 约 24 GB。

## 2. 获取与解压

从 Releases 下载并解压 `ninfer-win-x64-cuda13.zip`，得到：

```
ninfer-serve.exe          服务端（OpenAI / Anthropic API）
ninfer.exe                命令行单次推理
ninfer-ngram-profile.exe  n-gram 表热度分析工具
avcodec-63.dll            媒体/视觉运行库
avformat-63.dll
avutil-61.dll
swscale-10.dll
swresample-7.dll
libcurl-x64.dll
```

可选资产 `Qwen4-35B-A3B-proposal-65k.ninfer` 放到解压目录的 `overlays\` 下。

## 3. 准备模型工件

仓库不包含模型权重。`.ninfer` 工件由 GGUF 或 HF 权重转换而来，转换器与配方在 `tools/convert/`，完整说明见上游文档：

- `docs/weight-conversion.md`：转换总览、配方与量化选项
- `docs/gguf.md`：从 llama.cpp GGUF 直接导入
- `docs/qwen3-8-flash-next.md`：Flash-Next 家族（Qwen4-35B-A3B 使用同一套 Qwen4Exp 数学）

查看可用配方与选项：

```powershell
python -m tools.convert --help
python scripts/pods/attach_dflash2.py --help
```

Qwen4-35B-A3B 需要两部分：

1. **主工件**：由 Qwen4-35B-A3B 的 GGUF（含 MTP block，`nextn_predict_layers`）转换得到，例如 `Qwen4-35B-A3B-UD-Q4_K_M.ninfer`。
2. **DFlash2 drafter**：社区 drafter（`RadixArk/Qwen4-35B-A3B-Dflash2`）通过 `scripts/pods/attach_dflash2.py` 挂到主工件上，输出 `Qwen4-35B-A3B-UD-Q4_K_M-dflash2.ninfer`。没有 drafter 时仍可用 `--spec mtp`，但速度明显低于 DFlash2。

工件也可以直接写 Hugging Face 坐标：`OWNER/REPO` 或 `OWNER/REPO:FILE`，服务端首次运行拉取并缓存；私有仓库用 `HF_TOKEN`。

## 4. 启动

默认启动脚本已经把最优配方写死：

```powershell
.\start-qwen4.ps1 -Model D:\models\Qwen4-35B-A3B-UD-Q4_K_M-dflash2.ninfer
```

常用选项：

```powershell
# 指定端口与上下文
.\start-qwen4.ps1 -Model D:\models\qwen4.ninfer -Port 8081 -MaxContext 16384

# 显存不足：专家放 host，6 GiB GPU 缓存
.\start-qwen4.ps1 -Model D:\models\qwen4.ninfer -SmallVram -ExpertCacheMiB 6144

# 只打印最终命令行，不启动
.\start-qwen4.ps1 -Model D:\models\qwen4.ninfer -DryRun
```

不使用脚本时，等价的最小命令：

```powershell
.\ninfer-serve.exe D:\models\qwen4.ninfer `
  --host 127.0.0.1 --port 8080 `
  --max-context 8192 --kv-capacity 8192 --max-concurrency 1 `
  --kv-dtype rk4v4 --gdn-state-fp16 `
  --prefill-cublas --prefill-chunk 4096 `
  --spec dflash2 --draft-tokens 7 --draft-min-p 0.7 --lm-head-draft `
  --artifact-overlay .\overlays\Qwen4-35B-A3B-proposal-65k.ninfer
```

也可以把参数写进 INI，再 `--config` 加载：

```powershell
.\ninfer-serve.exe --config configs\qwen4-35b-a3b-optimal.ini
```

INI 里的相对路径以服务端工作目录为基准；命令行参数覆盖 INI。

## 5. API 调用

服务端兼容三种接口，默认监听 `127.0.0.1:8080`。

### Chat Completions

```powershell
curl.exe http://127.0.0.1:8080/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"写一个快速排序"}],"max_tokens":512}'
```

### 流式

```powershell
curl.exe http://127.0.0.1:8080/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"介绍一下 CUDA Graph"}],"stream":true}'
```

### Anthropic Messages

```powershell
curl.exe http://127.0.0.1:8080/v1/messages `
  -H "Content-Type: application/json" `
  -d '{"model":"qwen4-35b-a3b","max_tokens":256,"messages":[{"role":"user","content":"你好"}]}'
```

### 工具调用与结构化输出

- 工具调用使用 OpenAI 的 `tools` / `tool_choice` 字段。
- 结构化输出需启动时加 `--structured-output`，支持 JSON Schema、regex、choice 与 GBNF。
- 思考模式默认跟随模型；需要关闭时加 `--no-thinking`，或在请求里设置。

## 6. 多模型服务

```powershell
.\ninfer-serve.exe --models-dir D:\models --port 8080
```

- 目录下每个 `.ninfer` 按文件名或目录名暴露为模型 id。
- `--models-max N` 控制同时加载数量，空闲模型按 `--sleep-idle-seconds` / `--unload-idle-seconds` 让位。
- 单独模型仍可用 `--config configs\<name>.ini` 启动。

## 7. 停止、日志与健康检查

- 正常停止：控制台 `Ctrl+Break`；或启用 `--admin-token` 后调用 `POST /shutdown`。
- 吞吐统计：默认每 5 秒一行；`--log-stats-interval-ms 0` 关闭。
- 独立监控端口：`--stats-port 9090` 提供 `/health`、`/stats`、`/v1/load`、`/metrics`。
- 完整请求日志：`--request-log-jsonl requests.jsonl`。

## 8. 常见问题

| 现象 | 处理 |
|---|---|
| 启动报缺少 DLL | 安装 CUDA 13.3，确认 cuBLAS 目录在 `PATH`；不要只拷 exe |
| 加载后显存不足 | 降低 `--max-context` / `--kv-capacity`；或 `-SmallVram`；或降低 `--prefill-chunk` |
| `--draft-tokens 8` 启动失败 | Flash-Next 的 DFlash2 窗口上限是 7，改回 6 或 7 |
| 速度明显低于文档 | 检查是否启用了 `--spec dflash2`、K=7、`--prefill-cublas`；确认没有其他进程占用 GPU |
| 输出与预期不一致 | 投机解码不应改变 greedy 输出；先去掉 `--artifact-overlay` 与 ngram 选项复测 |
| 工具调用偶发输出原文 | 降低 temperature / top_p，或使用服务端解析；参考 `--structured-output` |
| WDDM 下速度抖动 | 关闭其他 GPU 应用；加 `--wddm-evictable-budget`；固定电源计划为高性能 |

更多排障见上游 `docs/serving.md` 与 `docs/performance.md`。
