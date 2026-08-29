# voxcpm-ggml-cpu

VoxCPM TTS 纯 CPU 推理引擎（基于 GGML），仅保留 `voxcpm_tts` 命令行工具。

## 1. 构建（CPU）

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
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
