# K7・本机构建配方与工具链缺口

> 证据等级：命令输出 + 既有构建树/脚本（R1）；**新树 603a99ca 未实际构建**。
> 来源：R1-recon.md §A-3/A-4；`E:/infer-build/flashnext/cfg89.cmd`、`docs/build-windows.md`。

## 本机工具链现状（2026-11-24）

| 组件 | 状态 |
|---|---|
| CUDA 12.8.61 | `C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8` |
| CUDA 13.3.33 | `E:/cuda-13.3` |
| CUDA 12.9 | **缺**（预编译引擎包是 12.9 建的） |
| MSVC | 14.51.36231（VS 18 BuildTools，`vswhere` 确认） |
| VS 2022 / MSVC 14.44 | **缺**（`...\Microsoft Visual Studio\2022\` 为空目录） |
| CMake | 4.3.1-msvc1（VS18 自带） |
| Ninja | 1.13.2（VS18 自带） |
| vcpkg | **缺**（无 `C:/vcpkg`、`E:/vcpkg`、无任何 `vcpkg_installed` 树） |
| sccache | `E:/tools/sccache/sccache.exe`，缓存 `E:/sccache-cache`（约 142 MB） |
| 磁盘 | E: 451 GB / C: 262 GB 可用 |

## 本地已验证的 sm89 配方（旧树先例，非 603a99ca）

- 配方来源：`E:/infer-build/flashnext/cfg89.cmd`（2026-10 旧 NInfer 树）：
  - VS18 BuildTools + CUDA 13.3 + Ninja + sccache；
  - `-DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89`；
  - **`-DNINFER_BUILD_MEDIA=OFF` 绕开 vcpkg/FFmpeg/curl**；
  - `set VSLANG=1033`：MSVC 936 代码页会输出中文 `Note: including file:`，ninja 的 `/showIncludes` 解析不了，依赖会静默损坏；
  - CUDA 编译器 **不要** 包 sccache（该树 `-rdc=true`，会报 `fatbinary fatal: Could not open input file '<name>.ptx'`）；C/C++ 可缓存。
- 证据：该旧树 `E:/infer-build/flashnext/b89` 于 2026-10-05 成功产出 `apps/ninfer-serve.exe`（133,218,304 B）。
- **限制**：此组合在 `603a99ca` 新树上**未验证**；`MEDIA=OFF` 对 vision 图片路径的影响**未验证**（FFmpeg 媒体解码关闭）。

## 与官方文档的偏差

- `docs/build-windows.md` 要求 sm89 用 **VS2022/MSVC 14.44 + CUDA 12.8**；同时说明 **CUDA 12.8 拒绝 MSVC v145（VS2026）**。
- 本机只能走 **CUDA 13.3 + VS18（v145）** 这条"文档允许于 120a/field-report 89 构建"的组合；风险需在 Phase 0 后单独验证。
- 若严格要求与预编译包同工具链：补 VS2022 14.44 + CUDA 12.9。

## 构建树与缓存现状

- `603a99ca` **没有既有构建树/增量缓存**；`sources/ninfer-all-603a99ca-src/` 干净（无 `build*` 目录）。
- 本机旧构建树均为旧 commit，不能复用为 603a99ca 的缓存：
  - `flashnext/b89`（source `ninfer-c81c88f6…`，2026-10-05）
  - `tolerant-b89`（`gtree-43c39c6`）
  - `kv-stream-cfgcheck`、`devq/smcount-verify/*`（更老的派生树）
- **Phase 0 基线复现不需要自己编译**：预编译引擎包（12.9 sm70-89）可直接跑；编译只影响 Phase 1+ 改码。

## vcpkg 依赖（manifest）

- `vcpkg.json` 依赖 `curl`、`ffmpeg`（zlib）、`pkgconf`，`builtin-baseline` 固定；缺失时 configure 会失败。
- 两条路：
  1. 安装 vcpkg + 网络装依赖（最接近官方 release）；
  2. 采用本地 `-DNINFER_BUILD_MEDIA=OFF` 配方（快，但关闭媒体解码，vision 影响待验）。

## 陷阱

- 不要只拷 `ninfer-serve.exe`：release 包是 shared-runtime-v1，依赖 `backends/cuda12/` 的 runtime/kernels DLL。
- 不要把 sccache 包到 nvcc 上（RDC 编译会坏）；也不要忽略 `VSLANG=1033`（依赖扫描静默损坏）。
- 旧树成功 ≠ 新树成功：commit、CUDA 13.3 兼容性、vcpkg 依赖都可能变化；首次构建需完整记录日志与产物 sha。