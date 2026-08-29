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

验证状态（2026-08-29，QCS8550 实测）：

| 指标 | 结果 |
|---|---|
| stop-logit（position=4 pre stop0） | HTP **13.611** vs CPU 13.6256，差 0.0047 < 0.02（Q8 噪声级） |
| 217 个 BaseLM Q8_0 权重 → HTP0-REPACK | 成功，MUL_MAT 零拷贝跑 HTP（1680 次/次运行） |
| FLASH_ATTN_EXT | 留 CPU（符合已验证架构） |
| sched 管线（no-offload 对照） | 与 `--backend cpu` stop-logit 序列**逐位一致** |
| CPU 默认路径回归 | 同配置同 seed 下旧 main 与新代码输出 wav **md5 相同** |
| 输出音频 | 与 CPU 同 seed 对齐包络相关 0.52 > 重采样基线 0.20（内容等价） |
| 性能 | RTF 2.137 vs CPU 1.944（暂慢 ~10%，小算子 HTP dispatch 开销，已知待优化） |

数值排查工具（详见 `voxcpm_hexagon_bisect_postmortem_zh.md`）：
`VOXCPM_LOG_STOP_LOGITS`、`VOXCPM_DISABLE_BASELM_OFFLOAD`、
`VOXCPM_DUMP_PREFILL`/`VOXCPM_PREFILL_CUT`、`GGML_HEXAGON_DISABLE_OPS`。

## 4. 不带参考音色（默认音色）

```bash
./build/examples/voxcpm_tts \
  --model-path ./models/voxcpm-0.5b-q8_0.gguf \
  --text "迈特芯专注于端侧大模型AI协处理器芯片研发，致力于为终端及具身智能市场提供新一代高词元效率的AI端侧芯片，赋能端侧个人智能体的本地化高效运行。" --output hello.wav --threads 3
```
