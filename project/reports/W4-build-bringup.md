STATUS: DONE

# W4 · 603a99ca 新树构建打通 + chunk 逐位小测源码

窗口：云端 Worker（W4）。执行日期 2026-11-24 18:33–19:52（中途两次让位 GPU 测量，构建最终完成）。
硬约束遵守：**未运行任何编译产物**（`ninfer-serve.exe` 与逐位测试 exe 都只构建、未执行）；未碰 `run-q3p/`；未改 handoff/sources；所有产物都在仓库 `build/`（gitignored）。

## 子任务 1：全量构建（603a99ca，sm_89）—— **成功**

### 1.1 configure（一次通过，7.5 s）

```
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
set VSLANG=1033
set PATH=E:\cuda-13.3\bin;<VS18 cmake bin>;<VS18 ninja>;%PATH%
set VCPKG_ROOT=E:\infer-build\refs\theirs-vcpkg      # vcvars 之后覆写（K7 顺序坑）
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=E:/cuda-13.3/bin/nvcc.exe -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DNINFER_VCPKG_TREE=E:/infer-build/refs/theirs-vcpkg/installed/x64-windows \
  -DBUILD_TESTING=OFF -DNINFER_BUILD_BENCHMARKS=OFF
```
日志 `build/w4/configure.log`：`C compiler … MSVC 19.51.36248.0`；`CUDA compiler … NVIDIA 13.3.33 with host compiler MSVC 19.51.36248.0`；`Found FFMPEG: …/installed/x64-windows/include`；`Found CURL: …/libcurl.lib (8.22.0)`；`Configuring done (7.5s)`。

**修正 K7**：本树**没有 `NINFER_BUILD_MEDIA` 选项**（`grep` 零命中）；Windows 构建强制要 vcpkg 树（`cmake/Dependencies.cmake:20-30` 无 toolchain 且无 `NINFER_VCPKG_TREE` 即 FATAL）。现成依赖树有效，未用任何“关 media”开关。

### 1.2 编译与产物

```
cmake --build build --parallel 16 --target ninfer-serve    # 脚本 build/w4/build.bat
```
| 项 | 实测 |
|---|---|
| 结果 | `[1086/1086] Linking CXX executable apps\ninfer-serve.exe; Staging runtime DLLs (ffmpeg/curl)`，`EXIT=0` |
| 产物 | **`E:/infer-build/inkling-engine/build/apps/ninfer-serve.exe` = 411,494,400 B（392.4 MiB，静态 cudart）**，2026-11-24 19:46 |
| 同目录暂存 | `avcodec-63.dll` 118,445,056 B、`avformat-63.dll` 23,643,648 B、`avutil-61.dll` 3,030,528 B、`swscale-10.dll` 2,370,048 B、`swresample-7.dll` 738,816 B、`libcurl-x64.dll` 3,648,104 B |
| 错误 | **0**（`error C` / `error LNK` 均 0） |
| 警告 | 1483 行，几乎全是 **C4819 代码页**（MSVC 在 936 页读 UTF-8 头文件的提示，无害）；真正的代码警告只有 **5×C4267** |
| 步数/耗时 | 1086 步；configure 7.5 s + 编译约 34 分钟（19:12→19:46，16 并行；此前两次中断合计约 4 分钟） |

构建日志：`build/w4/build4.log`；完成标记 `build/w4/build4.exit`（`EXIT=0`）。

### 1.3 过程披露（两次让位 GPU 测量）

- 18:35–18:38 首次构建 84/1205 步，主脑指令切 GPU（W5），`taskkill` 自己的 ninja 停在断点；
- 19:10 恢复 85/1121 步后，为保 W5 并发档计时干净再次停止；
- 19:12 起改用**脱离进程**（PowerShell `Start-Process -WindowStyle Hidden build/w4/build-detached.bat`）跑完。每次停止都按 `.ninja_log` 清理了未记录的半成品对象（脚本 `build/w4/find_orphans.py`）。
- 未杀任何不属于本构建的进程；GPU 上无本轮编译产生的活动。

### 1.4 两个环境坑（已写入结论，供 K7）

1. `vcvars64.bat` 不把 CMake/Ninja 加进 PATH —— 需显式加 `…/18/BuildTools/Common7/IDE/CommonExtensions/Microsoft/CMake/{CMake/bin,Ninja}`。
2. 不要用 bash heredoc 写 .bat —— 反斜杠转义会写进控制字符（`\18`→0x01、`\v`→0x0B），表现为 vcvars 报“系统找不到指定的路径”且 `cl` 不在 PATH。用编辑器/Write 工具写批处理即可。

## 子任务 2：chunk 逐位对照小测 —— **编译 + 链接通过，未运行**

- 源码：`docs/inkling-engine/tools/moe_chunk_parity.cu`（已同步到仓库 `project/tools/`，md5 一致：`0c13c782…` 后因修 kMoeRows 更新）。
- **编译**：`nvcc 13.3.33 -std=c++20 --extended-lambda -arch=sm_89 -Xcompiler="/MD /Zc:__cplusplus /utf-8" -c` → `build/w4/moe_chunk_parity.obj` 1,353,486 B（`build/w4/build-parity.bat`，日志 `parity-build.log`）。
- **链接**：`cl /MD … /link /NODEFAULTLIB:LIBCMT` + `ninfer_ops.lib` + `ninfer_ggml_quants.lib` + `ninfer_core.lib` + `ninfer_core_device.lib` + cudart_static/cuda/cublas/cublasLt/cudadevrt + onecore/delayimp/ws2_32 → **`build/w4/moe_chunk_parity.exe` 55,867,392 B，rc=0**（`build/w4/build-parity-link.bat`，日志 `parity-link.log`）。
  - 踩坑：nvcc 默认 obj 是 /MT，与项目 /MD 库冲突（LNK2038）；改用 `/MD` 重编，并把链接从 nvcc 改为与生产一致的 `cl`。
  - 踩坑：`ninfer_ops.lib`/`ninfer_ggml_quants.lib` 各出现两次会造成 LNK1169 多重定义；单次列出即可。
- 覆盖内容（与生产 inkling2 几何一致）：
  - k=2304（gate_up 的 k，`(k/32)%32=8≠0` ⇒ moe_rows 族）、rows=64/专家、8 专家、8 token × top_k 8 = 64 pair；
  - 类型 **NVFP4 + Q8_0**；权重为合法块布局的确定性 LCG 字节；激活为向量核平面 q8_1（qs + half2 d/sum）；
  - 路径 A `out.f32`（gate_up/Store）、路径 B `out.weighted` 2^-32 定点（down）；
  - chunk 1/2/4/8 走公共 API `moe_vector_product`；**T=16 直接实例化** `vec::moe_rows_kernel<type,16,false,false>`；
  - 另含“8 次 columns=1（t=1 的 `moe_rows1_kernel`）vs 1 次 columns=8”按 token 逐行比对；
  - 输出：每个比较打印 `BIT-IDENTICAL/DIFFERENT` 与原值位，退出码 0/1。
- **未运行**（本轮约束：不执行编译产物）。运行命令：`build\w4\moe_chunk_parity.exe [nvfp4|q8_0]`。

## 结论

1. **603a99ca 新树在本机全量构建成功**，产物 `build/apps/ninfer-serve.exe` 411,494,400 B、0 error；构建配方 = CUDA 13.3.33 + MSVC 14.51(VS18) + Ninja + 现成 vcpkg 树，arch 仅 89。
2. **K7 需修正两点**：本树无 `NINFER_BUILD_MEDIA`（必须给 `NINFER_VCPKG_TREE`）；vcvars 不带 cmake/ninja、bat 别用 heredoc 写。
3. **逐位小测已编译并链接成 exe**（55.9 MB），覆盖 chunk 1/2/4/8/16 与逐行腿、Store/Weighted 两条路径，等 GPU 轮执行即可判定扩行前置门。
4. 本轮**没有任何运行验证**：`ninfer-serve.exe` 与 `moe_chunk_parity.exe` 都未被执行（按约束）。

## 证据

- `build/w4/configure.log`（配置全文）、`build/w4/build4.log`（1086 步 + 链接行）、`build/w4/build4.exit`（`EXIT=0`）。
- 产物 stat：`build/apps/ninfer-serve.exe` 411,494,400 B；暂存 DLL 6 个（见 §1.2）。
- 警告统计：`warning C4267`×5；`error C`/`error LNK` = 0；1483 行为 `C4819` 代码页提示。
- 逐位测试：`build/w4/parity-build.log`、`build/w4/parity-link.log`、`build/w4/moe_chunk_parity.exe` 55,867,392 B。
- 无 `NINFER_BUILD_MEDIA`：`grep -rn "NINFER_BUILD_MEDIA" CMakeLists.txt cmake/` 零输出；`cmake/Dependencies.cmake:20-30` FATAL 分支原文。
- 构建期间 GPU 未参与：产物从未启动；详见 W5 报告期间 `nvidia-smi` 快照（只有桌面进程）。

## 未完成与原因

1. **未运行刚构建的 ninfer-serve.exe**（约束：本轮不执行产物；运行验证属 GPU 轮）。
2. **逐位小测未运行**：需要 GPU；已就绪待派（命令见上）。
3. 未构建其余目标（`ninfer`、`ninfer_bench`、测试套件）：本轮目标只要 `ninfer-serve`，节省时间；`BUILD_TESTING=OFF`。
4. 未做增量/全量二次验证（如 ccache 复用、`--help`）；均属运行/验证类。

## 建议下一步

1. **GPU 轮**：运行 `build\w4\moe_chunk_parity.exe`（约数秒，仅加载 8 专家合成权重），把 `BIT-IDENTICAL` 结果作为扩行 T=16 的硬门；若 DIFFERENT 先查 FMA 收缩（K15 §7-1）。
2. **运行验证**：`build\apps\ninfer-serve.exe --help`、以及用 W5 的 `w3_bench.py` 对**自建 exe** 复测 8×32K 基线，与官方包对比（新树是否等价）。
3. 把 §1.4 两个环境坑与 §1.1 的 K7 修正写回知识卡（K7）。
4. 若要做完整发布树，可再构建 `ninfer` / `ninfer_bench` 与 `BUILD_TESTING=ON`（预计再 10–20 分钟）。