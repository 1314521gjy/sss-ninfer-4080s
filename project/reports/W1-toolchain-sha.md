STATUS: DONE

# W1 · 工具链搜寻 + 模型完整性 sha256

窗口：本地 Worker（44f40e2f-94a8-43f4-8d7b-de05fe59b8a5）
执行时间：2026-11-24（串行执行，未触碰 GPU，未解压/安装/下载，未改动任何模型或工具文件）

## 结论

### 子任务 1：工具链搜寻

| 目标 | 结果 | 路径 | 版本 | 体积 | 需解压/安装 |
|---|---|---|---|---|---|
| **vcpkg** | **找到，已可用** | `C:/Program Files (x86)/Microsoft Visual Studio/18/BuildTools/VC/vcpkg/vcpkg.exe` | `2026-04-08-e0612b42ce44e55a0e630f2ee9d3c533a63d8bc1` | 6,649,888 B | **否**，直接可执行 |
| vcpkg 独立可执行副本 | 找到 | `C:/Users/Administrator/AppData/Local/Temp/vcpkg/vcpkg-2026-04-08.exe` | 同上（size 与 mtime 完全一致） | 6,649,888 B | 否 |
| vcpkg 预编译依赖树 | 找到 | `E:/infer-build/refs/theirs-vcpkg/installed/x64-windows/`（bin/include/lib，含 ffmpeg/curl/zlib） | — | 205 MB | 否，已在用 |
| **CUDA 12.9** | **未找到** | 本机只有 `C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8`（12.8.61）与 `E:/cuda-13.3`（13.3.33） | — | — | — |
| **VS2022 / MSVC 14.44** | **未找到** | `C:/Program Files (x86)/Microsoft Visual Studio/2022/` 是**空目录**；本机只有 VS18 BuildTools + MSVC 14.51.36231（cl 19.51.36248） | — | — | — |

三条判断：

1. **R1/K7 的"缺 vcpkg"判定被推翻**。vcpkg 不是独立安装，而是 **VS18 BuildTools 内嵌**在 `VC/vcpkg/`。R1 只查了 `C:/vcpkg`、`E:/vcpkg`、`vcpkg_installed` 树，没查 VS 内嵌路径（该路径在 `C:/` 下深度 7，`maxdepth 6` 的 find 天然扫不到）。用户说的"打包放在某个目录里"，对 vcpkg 成立。
2. **但内嵌 vcpkg 是只读部署，不能当 `VCPKG_ROOT` 直接用**：`vcpkg-bundle.json` 写 `"deployment":"VisualStudio"`、`"readonly":true`、`"usegitregistry":true`；`VC/vcpkg/` 下只有 `scripts/`、`triplets/`，**没有 `ports/`**，也没有可写的注册表根。构建时必须照 `bfusion89.cmd` 的做法：**先 `call vcvars64.bat`，再把 `VCPKG_ROOT` 覆写为可写树**（脚本注释明确记录：先赋值后调 vcvars 会被 vcvars 覆写，导致 configure 报 `missing swscale.lib`）。
3. **CUDA 12.9 与 MSVC 14.44 本机确实不存在，不是"藏起来了"**。搜遍 E:（深度 8，排除模型/视频/回收目录）与 C:（深度 5–8）：除 VS18 外无任何 `cl.exe`、除 13.3 外 E: 无任何 `nvcc.exe`、无 `v12.9`/`cuda-12.9*`/`cuda_12.9*` 目录或安装包、无 `vs_buildtools.exe`/`vs_community.exe` 离线包、无 `14.44*` 工具集目录、无 `bootstrap-vcpkg`。
   - 唯一 "12.9" 痕迹是**预编译引擎包的命名与 BUILD-INFO**（`ninfer-windows-x64-cuda12.9-...`），是构建产物不是工具链。已列举该包 7z 内容（79 个条目）确认内部不含 `nvcc`/`cl.exe`/`vcpkg.exe`/MSVC/`.lib`。
   - VS 安装器缓存里有 `Microsoft.VisualCpp.Redist.14,version=14.44.35211` 与 `...CRT.ClickOnce.Msi,version=14.44.35211`——**这是 VC++ 运行时 redistributable，不是 14.44 编译器工具集**。缓存中 Tools 系列全部是 14.51.36244。**不可拿 redist 顶替 MSVC 14.44。**

### 子任务 2：模型完整性 sha256

两个文件**全部一致**，无需重下。

| 文件 | 实际 SHA256 | 期望 SHA256（同目录记录） | 一致 | 耗时 |
|---|---|---|---|---|
| `Inkling-2-Mini-UD-IQ4_XS-ninfer-v3.ninfer`（16,595,277,824 B） | `d96986947048ed3ac643da0ed6c389e8ab821f66d10e2abf1f4347224b4180db` | `d96986947048ed3ac643da0ed6c389e8ab821f66d10e2abf1f4347224b4180db`（`SHA256SUMS`） | **是** | 38 s |
| `Inkling-2-Mini-SQ-20.strata`（19,346,685,952 B） | `0bbfd52344f0dd4779a7807b5f73554a812f24c035e6877b63cd0d499f7e1b97` | `0bbfd52344f0dd4779a7807b5f73554a812f24c035e6877b63cd0d499f7e1b97`（`SHA256SUMS.txt`） | **是** | 42 s |

注意文件名差异：`.ninfer` 目录的记录文件叫 **`SHA256SUMS`**（无扩展名），`.strata` 目录的叫 **`SHA256SUMS.txt`**。后续脚本别写死。

## 证据

全部为命令 + 真实输出。

### 1. vcpkg 存在与版本
```
$ ls -la "C:/Program Files (x86)/Microsoft Visual Studio/18/BuildTools/VC/vcpkg"
-rw-r--r--         0 .vcpkg-root
-rw-r--r--   1415004 vcpkg-artifacts.mjs
-rw-r--r--       172 vcpkg-bundle.json
-rw-r--r--        10 vcpkg-version.txt
-rwxr-xr-x   6649888 vcpkg.exe
drwxr-xr-x         scripts
drwxr-xr-x         triplets
（无 ports/）

$ cat vcpkg-version.txt
2026-04-08

$ "…/VC/vcpkg/vcpkg.exe" --version
vcpkg package management program version 2026-04-08-e0612b42ce44e55a0e630f2ee9d3c533a63d8bc1

$ cat vcpkg-bundle.json
{ "deployment": "VisualStudio", "usegitregistry": true, "vsversion": "18.0",
  "readonly": true, "embeddedsha": "cb2981c4e03d421fa03b9bb5044cd1986180e7e4" }

$ ls -la C:/Users/Administrator/AppData/Local/Temp/vcpkg/vcpkg-2026-04-08.exe
-rwxr-xr-x 6649888 Jul 12 10:55
```

### 2. 预编译 vcpkg 依赖树
```
$ du -sh E:/infer-build/refs/theirs-vcpkg
205M    E:/infer-build/refs/theirs-vcpkg

$ find infer-build/refs/theirs-vcpkg/installed -maxdepth 3
…/installed/x64-windows/bin/{avcodec-63.dll, avformat-63.dll, avutil-61.dll, ffmpeg.exe, ffplay.exe, ffprobe.exe, libcurl-x64.dll, swresample-7.dll, swscale-10.dll}
…/installed/x64-windows/include/{curl, libavcodec, libavdevice, libavfilter, libavformat, libavutil, libswresample, libswscale, zconf.h, zlib.h}
…/installed/x64-windows/lib/{avcodec.lib, avformat.lib, swscale.lib, …}
```

### 3. 既有构建脚本已在用这套 vcpkg（顺序坑有注释记录）
```
$ cat E:/infer-build/bfusion89.cmd
REM FFmpeg comes from a prebuilt vcpkg triplet tree, and cmake/Dependencies.cmake:16-20 only
REM reaches for it when BOTH of these are in the environment:
REM   list(APPEND CMAKE_PREFIX_PATH "$ENV{VCPKG_ROOT}/installed/$ENV{VCPKG_TARGET_TRIPLET}")
REM ORDER MATTERS, and it cost a second failed configure: vcvars64.bat SETS VCPKG_ROOT to the
REM Visual Studio bundled vcpkg. Assigning the two variables before vcvars lets it overwrite them,
REM and the configure then fails with  missing swscale.lib in ...\VC\vcpkg/installed/x64-windows/lib
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set VCPKG_ROOT=E:\infer-build\refs\theirs-vcpkg
```

### 4. CUDA 只有 12.8 与 13.3
```
$ ls "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA"
v12.8

$ "…/v12.8/bin/nvcc.exe" --version
Cuda compilation tools, release 12.8, V12.8.61
Build cuda_12.8.r12.8/compiler.35404655_0

$ E:/cuda-13.3/bin/nvcc.exe --version
Cuda compilation tools, release 13.3, V13.3.33
Build cuda_13.3.r13.3/compiler.37862127_0

$ env | grep -i cuda
CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8
CUDA_PATH_V12_8=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8
（无 CUDA_PATH_V12_9）
```

### 5. CUDA 12.9 全盘搜索无果
```
$ find E:/ -maxdepth 8 (排除 视频/ComfyUI/models/strata-models/SteamLibrary/课件备份/宫格拼拆/短视频工厂/图片/$RECYCLE.BIN/VAULT/node_modules) -iname '*12.9*' -print
./infer-build/engines/ninfer-all-2026-11-24.1/ninfer-windows-x64-cuda12.9-sm70-75-80-86-89-603a99caeeb7
./infer-build/engines/ninfer-all-2026-11-24.1/ninfer-windows-x64-cuda12.9-sm70-75-80-86-89-603a99caeeb7.7z.001

$ find E:/ -maxdepth 8 (同上排除) -type f -iname 'nvcc.exe' -print
./cuda-13.3/bin/nvcc.exe

$ find C:/ -maxdepth 6 -iname 'nvcc.exe'
/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8/bin/nvcc.exe

$ find C:/ -maxdepth 5 -type d \( -iname 'v12.9' -o -iname 'cuda-12.9*' -o -iname 'cuda_12.9*' \) -print
（无输出）

$ find C:/ -maxdepth 4 -type f \( -iname '*.zip' -o -iname '*.7z' -o -iname '*.exe' -o -iname '*.iso' -o -iname '*.tgz' \) | grep -iE 'cuda|vcpkg|msvc|buildtool|visual|vs_|sdk'
（仅命中 VS Installer 自身组件与 winsdksetup.exe，无 CUDA 12.9 包）

$ ls -d "E:/NVIDIA GPU Computing Toolkit"
absent
```

### 6. VS2022 / MSVC 14.44 不存在
```
$ ls -la "C:/Program Files (x86)/Microsoft Visual Studio/2022"
total 0
drwxr-xr-x 0 Jul 12 11:00 .
（空目录）

$ vswhere.exe -all -products '*' -property installationPath
C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools

$ vswhere.exe -all -products '*' -property installationVersion
18.7.11925.98

$ ls "C:/Program Files (x86)/Microsoft Visual Studio/18/BuildTools/VC/Tools/MSVC"
14.51.36231

$ "…/MSVC/14.51.36231/bin/Hostx64/x64/cl.exe"
Microsoft (R) C/C++ Optimizing Compiler Version 19.51.36248 for x64

$ find C:/ -maxdepth 8 -type d -path '*VC/Tools/MSVC*'
/c/Program Files (x86)/Microsoft Visual Studio/18/BuildTools/VC/Tools/MSVC
/c/Program Files (x86)/Microsoft Visual Studio/18/BuildTools/VC/Tools/MSVC/14.51.36231

$ find C:/ -maxdepth 8 -type d -iname '14.44*'
（无输出）

$ find E:/ -maxdepth 8 (同上排除) -type f -iname 'cl.exe' -print
（无输出）
```

### 7. VS 安装器缓存里 14.44 只有 redist，无编译器工具集
```
$ ls "C:/ProgramData/Microsoft/VisualStudio/Packages" | grep -i visualcpp
Microsoft.VisualCpp.CRT.ClickOnce.Msi,version=14.44.35211,language=zh-CN
Microsoft.VisualCpp.Redist.14,version=14.44.35211,chip=x64
Microsoft.VisualCpp.Redist.14,version=14.44.35211,chip=x86
Microsoft.VisualCpp.Premium.Tools.HostX64.TargetX64,version=14.51.36244,chip=x64
Microsoft.VisualCpp.CRT.Headers,version=14.51.36244
（Tools 系列全部 14.51.36244，无 14.44）

$ ls -1 "C:/ProgramData/Microsoft/VisualStudio/Packages" | wc -l
349
```

### 8. 独立 vcpkg 树不存在（只有内嵌件与预编译依赖树）
```
$ find E:/ -maxdepth 5 -iname 'vcpkg.exe' -o -maxdepth 5 -iname 'bootstrap-vcpkg*'
（无输出）
$ ls -d C:/vcpkg E:/vcpkg C:/Users/Administrator/vcpkg C:/Users/Administrator/.vcpkg
none
$ find E:/ -maxdepth 5 -type d -iname 'vcpkg_installed'
（无输出）
$ find E:/ -maxdepth 5 -type d \( -iname 'triplets' -o -iname 'ports' \)
（无输出）
```

### 9. 引擎包 7z 内不含工具链（穷尽"打包"这一种可能）
```
$ 7zr l -ba E:/infer-build/engines/ninfer-all-2026-11-24.1/ninfer-windows-x64-cuda12.9-…7z.001 | wc -l
79
$ … | grep -iE 'nvcc|cl\.exe|vcpkg\.exe|MSVC|cuda_|\.lib$'
（无输出）

$ ls -1 …/ninfer-windows-x64-cuda12.9-sm70-75-80-86-89-603a99caeeb7
BUILD-INFO.json  LICENSE*  README.md  SHA256SUMS.txt  backends  configs
download-model.bat  help  ninfer*.exe  ninfer_bench.exe  run.bat
```

### 10. 模型完整性 sha256
```
$ cat E:/infer-build/dl/inkling2-mini-recovery/04-ninfer-v3-ud-iq4-xs/SHA256SUMS
d96986947048ed3ac643da0ed6c389e8ab821f66d10e2abf1f4347224b4180db  Inkling-2-Mini-UD-IQ4_XS-ninfer-v3.ninfer
b3c66715d3b3300b870cee5c8c289ca337062f7ae530bf7be33e83b8ca7902bc  Inkling-2-Mini-UD-IQ4_XS-ninfer-v3.ninfer.conversion.json

$ cd …/04-ninfer-v3-ud-iq4-xs && sha256sum Inkling-2-Mini-UD-IQ4_XS-ninfer-v3.ninfer
d96986947048ed3ac643da0ed6c389e8ab821f66d10e2abf1f4347224b4180db *Inkling-2-Mini-UD-IQ4_XS-ninfer-v3.ninfer
ELAPSED_SEC=38

$ cat E:/infer-build/dl/inkling2-mini-recovery/02-strata-sq20/SHA256SUMS.txt
ac4d452ad03e4930abd9d46f9c5eec22b2f75a1da45a1e49bd24ccd58b065934  Inkling-2-Mini-SQ-10.strata
2ea32eed533afba257e2cbee7b073dc2c3da80fe55d1d2d794779b5498e30737  Inkling-2-Mini-SQ-15.strata
0bbfd52344f0dd4779a7807b5f73554a812f24c035e6877b63cd0d499f7e1b97  Inkling-2-Mini-SQ-20.strata
6589eff47f9c20bc3a032faa3d449f10bf4f04a84cc6b2ee8a44d51d2b6fc677  Inkling-2-Mini-Vision.strata

$ cd …/02-strata-sq20 && sha256sum Inkling-2-Mini-SQ-20.strata
0bbfd52344f0dd4779a7807b5f73554a812f24c035e6877b63cd0d499f7e1b97 *Inkling-2-Mini-SQ-20.strata
ELAPSED_SEC=42

$ ls -la（两文件 size）
16595277824  Inkling-2-Mini-UD-IQ4_XS-ninfer-v3.ninfer
19346685952  Inkling-2-Mini-SQ-20.strata
（与派单给定 size 逐位一致）
```

## 未完成与原因

1. **CUDA 12.9 与 MSVC 14.44 未找到**——这是搜寻的确定结论（"没找到"），不是没做完。按派单约束我只找不装、不下载。
2. 搜索覆盖的边界（如实披露）：
   - 未进入 `$RECYCLE.BIN`、`System Volume Information`、`pagefile.sys` 等系统区。
   - E: 侧 find 深度上限 8，并对 `视频/ComfyUI/models/strata-models/SteamLibrary/课件备份/宫格拼拆/短视频工厂/图片/VAULT/node_modules` 做了 prune；C: 侧对 `Windows` 做了 prune、深度上限 5–8。若工具链被埋在超过该深度且不含特征文件名的目录里，本轮会漏。
   - 压缩包只按**文件名**匹配（zip/7z/exe/iso/tgz），未逐个打开内容列举；例外是引擎包 `…cuda12.9….7z.001`（已列举 79 条目，确认不含工具链）与 `E:/betakit-lite.zip`（列举后确认是运行时引擎包，非工具链）。
3. 未核对 `Inkling-2-Mini-Vision.strata`、`SQ-10`、`SQ-15` 的 sha（派单只点名两个文件；`SQ-10`/`SQ-15` 在本目录中实际不存在，只有 `SQ-20` 与 `Vision`）。

## 建议下一步

1. **vcpkg 这条阻塞可以摘掉**：把 K7/R1 的"缺 vcpkg"改为"有（VS18 内嵌，只读部署）+ 有预编译依赖树 `E:/infer-build/refs/theirs-vcpkg`"。S0 构建门不必联网装 vcpkg。
2. **构建配方沿用 `bfusion89.cmd` 的 vcpkg 接线**：`vcvars64.bat` 之后再 `set VCPKG_ROOT=E:\infer-build\refs\theirs-vcpkg` + `set VCPKG_TARGET_TRIPLET=x64-windows`，让 `cmake/Dependencies.cmake` 走 `CMAKE_PREFIX_PATH` 找到 ffmpeg/curl/zlib。注意该树只有 ffmpeg/curl/zlib，若 603a99ca 的 `vcpkg.json` 还声明别的 port（如 pkgconf），需另行确认——**本轮未验证依赖闭包是否齐全**。
3. **CUDA 12.9 / MSVC 14.44 要么下载、要么放弃同工具链目标**。请主脑二选一并报批：
   - (a) 走本机已验证组合 **CUDA 13.3 + VS18(MSVC 14.51)**（旧树 `flashnext/b89` 有成功先例，新树 603a99ca 未验证）；
   - (b) 下载 VS2022 BuildTools(14.44) + CUDA 12.9 以与预编译包严格同工具链——**大件，下载前须按 OPS 3.2 报体积**。
   - 提醒：`docs/build-windows.md` 要求的是 **CUDA 12.8**（本机已有 12.8.61），不是 12.9；预编译包用 12.9 是上游 CI 的选择。若目标是"与官方文档同工具链"，12.8 已在位，缺的只是 MSVC 14.44。
4. **模型资产已确认完整**，Phase 0 基线可直接复现，无需重下。后续脚本读取校验文件时要兼容 `SHA256SUMS` 与 `SHA256SUMS.txt` 两种命名。
