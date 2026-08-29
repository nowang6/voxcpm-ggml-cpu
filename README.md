# voxcpm-ggml-cpu

VoxCPM TTS 纯 CPU 推理引擎（基于 GGML），仅保留 `voxcpm_tts` 命令行工具。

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

## 3. 不带参考音色（默认音色）

```bash
./build/examples/voxcpm_tts \
  --model-path ./models/voxcpm-0.5b-q8_0.gguf \
  --text "迈特芯专注于端侧大模型AI协处理器芯片研发，致力于为终端及具身智能市场提供新一代高词元效率的AI端侧芯片，赋能端侧个人智能体的本地化高效运行。" --output hello.wav --threads 3
```
