#!/bin/bash
# 一键脚本：编译 Hexagon HTP (NPU) 后端版本 -> 运行克隆语音合成
# --backend hexagon = Base_LM 走 HTP，其余 6 个模块保持 CPU
set -e  # 任一步失败立即退出

BUILD_DIR=build-hex
# 注意：必须是完整 Hexagon SDK（含 hexagon_sdk.json/rtos/tools，编 DSP skel 必需）。
# 环境变量 HEXAGON_SDK_ROOT 指向的 qairt2.45 是 QAIRT runtime，编不了 skel，故不用它
HEXAGON_SDK="${HEXAGON_SDK:-/home/niwang/opt/hexagon-sdk}"

# 1. 删除旧的 build 目录
rm -rf "$BUILD_DIR"

# 2. 编译项目
cmake -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CPU_ARM_ARCH='armv8.6-a+dotprod+i8mm+bf16+fp16' -DGGML_NATIVE=OFF \
  -DVOXCPM_HEXAGON=ON -DHEXAGON_SDK_ROOT="$HEXAGON_SDK"
cmake --build "$BUILD_DIR" -j8

# 3. 设置动态库路径（ggml 库 + hexagon 后端与 DSP skel 同在 ggml-hexagon/ 子目录）
SKEL_DIR="$BUILD_DIR/ggml/src/ggml-hexagon"
export LD_LIBRARY_PATH="$BUILD_DIR/ggml/src:$SKEL_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# ADSP_LIBRARY_PATH 必须用 ';' 分隔（不能是 ':'），指向 DSP skel 所在目录
export ADSP_LIBRARY_PATH="$SKEL_DIR"
# 打开 FLASH_ATTN_EXT 的 HTP kernel（host 侧支持检查读这个开关；后端注册前 set）。
# 漏 export 的症状：图仍成立但 flash 每层回 CPU 算，GGML_HEXAGON_PROFILE=1 里
# FLASH_ATTN_EXT 计数为 0（CPU 侧执行），RTF 明显变差。
export GGML_HEXAGON_EXPERIMENTAL=1

# 4. 运行克隆语音合成（额外参数原样透传给 voxcpm_tts）
./$BUILD_DIR/examples/voxcpm_tts \
  --backend hexagon \
  --model-path ./models/voxcpm-0.5b-q8_0.gguf \
  --prompt-audio ./assets/zero_shot_prompt.wav \
  --prompt-text "希望你以后能够做得比我还好呦。" \
  --text "迈特芯专注于端侧大模型AI协处理器芯片研发，致力于为终端及具身智能市场提供新一代高词元效率的AI端侧芯片，赋能端侧个人智能体的本地化高效运行。" \
  --output ./out.wav \
  --threads 5 \
  "$@"

echo "完成，输出文件：./out.wav"
