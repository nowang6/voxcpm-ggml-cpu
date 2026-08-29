#!/usr/bin/env bash
# 运行 voxcpm_tts 的 Hexagon HTP (NPU) 后端：`--backend hexagon` = Base_LM 走 HTP、
# 其余 6 个模块保持 CPU。
#
# 用法：
#   scripts/run-hexagon.sh --text "你好" --output out.wav [其余参数原样透传]
#   （--model-path 缺省补 models/voxcpm-0.5b-q8_0.gguf）
#
# 环境变量（可选）：
#   BUILD_DIR          构建目录，默认 ./build-hex
#   GGML_HEXAGON_PROFILE=1   打印 HTP kernel 耗时
#   GGML_HEXAGON_OPSYNC=1    host<->DSP 数据同步校验
#   GGML_HEXAGON_DISABLE_OPS=ROPE,CPY,...  按算子禁用（回落 CPU），数值二分用
#   VOXCPM_LOG_SCHEDULER=1   观察 sched 的 op 分配与 split
#   VOXCPM_LOG_STOP_LOGITS=1 打印 stop 分类器 logits（CPU 基线 position=4 pre stop0 ≈ 13.6256）
#   VOXCPM_DISABLE_BASELM_OFFLOAD=1  对照实验：权重不 offload（只走 sched 管线）
#   VOXCPM_DUMP_PREFILL=1 / VOXCPM_PREFILL_CUT=1|2|3  prefill 分阶段 dump/截断，数值二分用
#
# ⚠ v73 已知问题（2026-08-28 已修复）：数值发散的根因不在 HTP kernel，而是
#   src/backend.cpp 把 REPACK buft 传给 scheduler（激活被放进 repack buffer）
#   以及 reserve+alloc 对同一图重复 split（node->src 被改写为悬空 copy
#   tensor，输入丢失→全零传播）。修复后 BaseLM 数值与 CPU 基线一致
#   （stop0 13.611 vs 13.6256，Q8 噪声级）。HTP MUL_MAT Q8_0@REPACK 本身
#   数值正确（op-test 全形状验证）。详见 voxcpm_hexagon_bisect_postmortem_zh.md。
#
# 设备要求：FastRPC 设备节点（/dev/adsprpc*）对本用户可读写。
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT_DIR}/build-hex}"
GGML_LIB_DIR="${BUILD_DIR}/ggml/src"
SKEL_DIR="${BUILD_DIR}/ggml/src/ggml-hexagon"
TTS_BIN="${BUILD_DIR}/examples/voxcpm_tts"
MODEL_PATH="${MODEL_PATH:-${ROOT_DIR}/models/voxcpm-0.5b-q8_0.gguf}"

if [[ ! -x "${TTS_BIN}" ]]; then
    echo "error: ${TTS_BIN} 不存在。先构建：" >&2
    echo "  CC=gcc CXX=g++ cmake -B ${BUILD_DIR} -DCMAKE_BUILD_TYPE=Release \\" >&2
    echo "    -DGGML_CPU_ARM_ARCH='armv8.6-a+dotprod+i8mm+bf16+fp16' -DGGML_NATIVE=OFF \\" >&2
    echo "    -DVOXCPM_HEXAGON=ON （HEXAGON_SDK_ROOT 从环境变量取，本机 /home/niwang/qairt2.45）" >&2
    echo "  cmake --build ${BUILD_DIR} -j8" >&2
    exit 1
fi

if [[ ! -f "${SKEL_DIR}/libggml-htp-v73.so" ]]; then
    echo "error: ${SKEL_DIR}/libggml-htp-v73.so 不存在（HTP skel 未编译）" >&2
    exit 1
fi

# ggml 动态库 + hexagon 后端（libggml-hexagon.so 与 skel 同在 ggml-hexagon/ 子目录）
export LD_LIBRARY_PATH="${GGML_LIB_DIR}:${SKEL_DIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
# ADSP_LIBRARY_PATH 必须用 ';' 分隔（不能是 ':'），指向 DSP skel 所在目录
export ADSP_LIBRARY_PATH="${SKEL_DIR}"

# 常用调试开关（默认关，按需在环境里带入）
# export GGML_HEXAGON_VERBOSE=1
# export GGML_HEXAGON_PROFILE=1
# export GGML_HEXAGON_OPSYNC=1

exec "${TTS_BIN}" \
    --backend hexagon \
    --threads 5 \
    --model-path "${MODEL_PATH}" \
    "$@"
