#!/bin/bash
# 一键脚本：删除 build -> 重新编译 -> 运行克隆语音合成
set -e  # 任一步失败立即退出

# 1. 删除旧的 build 目录
rm -rf build

# 2. 编译项目
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# 3. 运行克隆语音合成（命令来自 README 第 2 节）
./build/examples/voxcpm_tts \
  --model-path ./models/voxcpm-0.5b-q8_0.gguf \
  --prompt-audio ./assets/zero_shot_prompt.wav \
  --prompt-text "希望你以后能够做得比我还好呦。" \
  --text "迈特芯专注于端侧大模型AI协处理器芯片研发，致力于为终端及具身智能市场提供新一代高词元效率的AI端侧芯片，赋能端侧个人智能体的本地化高效运行。" \
  --output ./out.wav \
  --threads 3

echo "完成，输出文件：./out.wav"
