# voxcpm-ggml-cpu

VoxCPM-0.5B TTS 推理引擎（基于 GGML）。7 大模块中 **Base_LM 可选跑高通 NPU
（QCS8550 Hexagon HTP v73）**，其余模块（fsq_layer、ResidualLM、feat_encoder、
feat_decoder、AudioVAE Encode/Decode）保持 CPU。仅保留 `voxcpm_tts` 命令行工具。

## 1. 构建（CPU）

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

默认使用 **clang** 编译（本板 QCS8550 上比 gcc 快约 3%），并固定
`-march=armv8.2-a+dotprod+fp16`（Kryo 内核上 gcc 的 `-mcpu=native` 会退化为
generic，丢失 dotprod/fp16 导致解码慢约 50%）。覆盖方式：

```bash
# 强制 gcc
cmake -B build -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++
# 改用其他 ARM 特性组合
cmake -B build -DGGML_CPU_ARM_ARCH=armv8.6-a+dotprod+fp16+i8mm
```

构建产物：`./build/examples/voxcpm_tts`

模型文件：`./models/voxcpm-0.5b-q8_0.gguf`

## 2. 合成语音（带参考音色克隆）

```bash
./build/examples/voxcpm_tts \
  --model-path ./models/voxcpm-0.5b-q8_0.gguf \
  --prompt-audio ./assets/zero_shot_prompt.wav \
  --prompt-text "希望你以后能够做得比我还好呦。" \
  --text "迈特芯专注于端侧大模型AI协处理器芯片研发，致力于为终端及具身智能市场提供新一代高词元效率的AI端侧芯片，赋能端侧个人智能体的本地化高效运行。" \
  --output ./out.wav \
  --threads 3
```

## 3. Hexagon HTP（NPU）：Base_LM 上 NPU

需要 Qualcomm Hexagon SDK（本机 `~/opt/hexagon-sdk`，注意 QAIRT/QNN SDK 不含
DSP 侧 skel 工具链，不能用）：

```bash
HEXAGON_SDK_ROOT=~/opt/hexagon-sdk CC=gcc CXX=g++ cmake -B build-hex \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CPU_ARM_ARCH="armv8.6-a+dotprod+i8mm+bf16+fp16" \
  -DGGML_NATIVE=OFF \
  -DVOXCPM_HEXAGON=ON
cmake --build build-hex -j8
```

运行（`--backend hexagon` = Base_LM 走 HTP，其余模块 CPU）：

```bash
./scripts/run-hexagon.sh --text "你好" --output out.wav [--seed 42]
# 等价于：ADSP_LIBRARY_PATH 指向 skel 目录 + ./build-hex/examples/voxcpm_tts --backend hexagon
```

验证状态（2026-08-29，QCS8550 实测；含 FLASH_ATTN_EXT 迁移后新指标）：

| 指标 | 结果 |
|---|---|
| stop-logit（position=4 pre stop0） | flash 上 HTP 前后对照：**13.611 → 13.5776** vs CPU 13.6256；增量差 0.048 = Q8 既有噪声 0.015 + F16 K/V 舍入 0.010 + HTP flash kernel 0.024（回滚口径分离归因，超 0.02 线为方案 A 固有 F16 代价，见下节） |
| 217 个 BaseLM Q8_0 权重 → HTP0-REPACK | 成功，MUL_MAT 零拷贝跑 HTP（1680 次/次运行） |
| **FLASH_ATTN_EXT** | **上 HTP0**（~288 次/次运行，`f32 q × f16 k/v × f16 mask → f32`）；CONCAT 从图中消失 |
| sched 管线（no-offload 对照） | 与 `--backend cpu` stop-logit 序列**逐位一致** |
| CPU 默认路径回归 | 同配置同 seed 下改动前后输出 wav **md5 相同**（db1200b3307f6bfdc30260d8211cb33a，改动严格 additive 的结构性保证） |
| 输出音频 | 与 CPU 同 seed 对齐包络相关（256ms 粗包络）**0.503** ≈ 迁移前 0.518 ≫ 重采样基线 0.378（内容等价保持；64ms 细包络 0.36→0.22，F16 噪声使音素级分叉提前） |
| 性能（长文本，同机同刻双跑） | RTF **2.215** vs 迁移前同条件 3.530（**-37%**；当日条件 CPU 1.755 作锚。历史记录 2.137/1.944 为当日条件不可直接比） |

### 3.1 FLASH_ATTN_EXT 迁移（F16 cache 读路径）

需求与设计：`docs/voxcpm_flash_attn_htp_zh.md`。要点：

- **图形态**（`minicpm.cpp attention_forward`，`cache_f16` 分支）：flash 直接读
  KV cache `[0, total_len)` 视图的 F16 cast（不 concat，HTP 不支持 CONCAT，且
  k_write 落盘后两者逐位相同）；K/V cache 仍 F32 存储，**不做 KV 量化**。
- **kv_sync 写读边（致命级不变量）**：`ggml_cpy` 返回新建 result 张量，
  `result->src[1] = dst_view`，读者是写的**兄弟节点**——无数据边时整条写入链
  被 DFS 当死代码丢弃、flash 静默读旧 cache。边挂在 flash 的 **src[0]（q 侧）
  子树**先于 k_all/v_all 展开：`q = add(q, ±0 标量)`（bitwise no-op）。
- **标量化归约**：全 HTP 链 `add(k_write,v_write) → sum_rows ×3（两次经
  permute）→ scale(0)` 得到 [1,1,1] 标量。**不能**用 [1,KVH,T] 广播加进 q：
  HTP binary kernel 的多维广播（dim1 repeat）src1 索引错误（op-test
  `add_md_broadcast` 全 FAIL，vendored bug #5），全 ±0 载体时靠数组内错读掩盖、
  越界读时把 arena 邻居垃圾加进 q（实测 stop-logit +0.1 级确定性污染）。
- **env**：`GGML_HEXAGON_EXPERIMENTAL=1` 必须在后端注册前设置（`build_run_hexagon.sh`
  已 export）。漏设症状：flash 回 CPU、PROFILE 里 FLASH_ATTN_EXT 计数 0。
- **回滚**（无需改代码，两种等价）：不设 `GGML_HEXAGON_EXPERIMENTAL`，或
  `GGML_HEXAGON_DISABLE_OPS=FLASH_ATTN_EXT`。图仍成立（CPU flash 支持 F16 K/V）、
  音频正常，实测两口径 stop-logit 逐位一致（13.6011）。
- **graph_optimize 行为快照（风险注记）**：vendored 重排只搬 stackable 的量化
  MUL_MAT/MUL_MAT_ID，CPY/FLASH/ADD 永不被搬，写读顺序在优化后保持。升级
  vendored ggml 时需复核此行为。
- **数值口径**：F16 K/V 使单层 attention 输出与 F32 参考 ≤1.1e-3（op-test
  需求口径 ≤1e-2 达标）；集成后 stop-logit 增量 0.048（上文分解）。音频
  内容等价性由粗包络相关把守（0.503 vs 基线 0.378）。
- **vendored 坑清单**（op-test README 详注）：① gallocr arena 别名（输入需
  专属 buffer）；② HTP kernel DMA 对齐越读（独立 buffer 需 guard 尾）；③
  `repack_row_q8x4x2` k%128!=0 越界写（生产 K=1024/4096 不触发）；④ CPY
  result/dst_view 兄弟节点序；⑤ binary 多维广播 src1 索引错。

数值排查工具（详见 `voxcpm_hexagon_bisect_postmortem_zh.md`）：
`VOXCPM_LOG_STOP_LOGITS`、`VOXCPM_DISABLE_BASELM_OFFLOAD`、
`VOXCPM_DUMP_PREFILL`/`VOXCPM_PREFILL_CUT`、`GGML_HEXAGON_DISABLE_OPS`。

### 3.2 安卓平板部署（Android / bionic，Snapdragon 6 Gen 4 / SM6650 实测）

本机（QCS8550，Ubuntu/glibc）产物跑不了 Android（bionic），需 NDK 交叉编译 +
`package_android.sh` 打包推送到 `/data/local/tmp`（两个脚本都在 `scripts/`）：

```bash
scripts/build_android_hexagon.sh      # NDK clang18 wrapper 交叉编译 -> build-android-hex
scripts/package_android.sh --push     # 打包 + adb push 二进制/库/skel/模型/资产
```

| 坑 | 解法（已固化进脚本） |
|---|---|
| 设备无 `libomp.so` | `-DGGML_OPENMP=OFF`（ggml 自带线程池） |
| NDK 预编译 llvm-strip 是 x86_64 宿主，aarch64 宿主跑不了 | 回退系统 binutils（aarch64 宿主 GNU strip 原生支持 ARM ELF） |
| 系统 strip 不认识 Hexagon ELF | 只 strip ARM 产物，`libggml-htp-*.so` 保持原样 |
| ggml 库 NEEDED 引用带版本 SONAME（`libggml-base.so.0`） | 按 SONAME 命名拷贝，不能拷 `.so` 名 |
| skel NEEDED `libc.so/libgcc.so` | QuRT DSP 侧库，DSP 加载器解析，不落在 Android 文件系统 |
| `ADSP_LIBRARY_PATH` 分隔符 | 必须 `';'` 不是 `':'`；`GGML_HEXAGON_EXPERIMENTAL=1` 在 run.sh 里 export |

SM6650（volcano，Android 16，root shell）实测（2026-08-29）：

- CDSP **v73**（fastrpc 运行时自动探测，6 个架构 skel 全带上无需预判），
  `libggml-htp-v73.so` unsigned PD 加载成功；217 个 BaseLM Q8_0 权重
  （363.6 MiB）offload 到 HTP0-REPACK，PROFILE 确认 MUL_MAT/ROPE/
  FLASH_ATTN_EXT/RMS_NORM/GLU 全部在 HTP0 执行
- 短文本（"你好，很高兴认识你。"，threads=3）：输出 1.92s 有效音频
  （RMS 1847），模型推理 13.3s；CPU 对照（threads=3，A720 中核簇）8.1s。
  **HTP 版目前比 CPU 慢**（QCS8550 已知 ~6%，此处差距更大：平板 A720 CPU
  对小矩阵已够快，HTP 分发开销占比高）；6 Gen 4 用 threads=3（threads≥4
  因大小核调度吞吐塌缩一个数量级，参考 VoxCPM.cpp README 实测）


## 4. 不带参考音色（默认音色）

```bash
./build/examples/voxcpm_tts \
  --model-path ./models/voxcpm-0.5b-q8_0.gguf \
  --text "迈特芯专注于端侧大模型AI协处理器芯片研发，致力于为终端及具身智能市场提供新一代高词元效率的AI端侧芯片，赋能端侧个人智能体的本地化高效运行。" --output hello.wav --threads 3
```
