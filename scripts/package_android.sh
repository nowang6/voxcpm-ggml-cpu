#!/usr/bin/env bash
# 打包 Android 交叉编译产物为可直接 adb push 的自包含目录（不含模型权重）。
# 与参考实现（VoxCPM.cpp/scripts/package_android.sh）的差异：
#   - 本仓库只编 voxcpm_tts 一个可执行文件
#   - run.sh 额外 export GGML_HEXAGON_EXPERIMENTAL=1（FLASH_ATTN_EXT 的 HTP
#     kernel 开关，host 侧支持检查读这个环境变量；漏了 flash 每层回落 CPU）
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/build-android-hex"
STAGE_DIR="${ROOT_DIR}/voxcpm-android-hex"
DEVICE_DIR="/data/local/tmp/voxcpm-hex"
MODEL="${ROOT_DIR}/models/voxcpm-0.5b-q8_0.gguf"
PROMPT_WAV="${ROOT_DIR}/assets/zero_shot_prompt.wav"
DO_PUSH=0

BINS=(voxcpm_tts)
LIBS=(libggml.so libggml-base.so libggml-cpu.so libggml-hexagon.so)

usage() { sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'; exit 1; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    -b|--build)  BUILD_DIR="$2"; shift 2 ;;
    -o|--output) STAGE_DIR="$2"; shift 2 ;;
    --model)     MODEL="$2"; shift 2 ;;
    --push)      DO_PUSH=1; shift ;;
    -h|--help)   usage ;;
    *) echo "未知参数: $1" >&2; usage ;;
  esac
done

# 产物齐全性检查：缺哪个列哪个，避免推到设备上才发现
MISSING=0
for f in "${BINS[@]}"; do
  [[ -f "$BUILD_DIR/examples/$f" ]] || { echo "缺少可执行文件: $BUILD_DIR/examples/$f" >&2; MISSING=1; }
done
for f in "${LIBS[@]}"; do
  [[ -f "$BUILD_DIR/ggml/src/$f" || -f "$BUILD_DIR/ggml/src/ggml-hexagon/$f" ]] || {
    echo "缺少动态库: $f" >&2; MISSING=1; }
done
SKELS=("$BUILD_DIR"/ggml/src/ggml-hexagon/libggml-htp-*.so)
[[ -e "${SKELS[0]}" ]] || { echo "缺少 DSP skel: libggml-htp-*.so" >&2; MISSING=1; }
[[ -f "$MODEL" ]] || echo "警告: 找不到模型 $MODEL，跳过模型推送" >&2
[[ $MISSING -eq 0 ]] || exit 1

echo "==> 暂存目录: $STAGE_DIR"
rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR/bin" "$STAGE_DIR/lib" "$STAGE_DIR/models" "$STAGE_DIR/assets"

for f in "${BINS[@]}"; do cp "$BUILD_DIR/examples/$f" "$STAGE_DIR/bin/"; done
# 按部署名拷贝：下游 NEEDED 引用的是带版本号的 SONAME（libggml-base.so.0），
# 文件名必须与 SONAME 一致，LD_LIBRARY_PATH 才解析得到
for f in libggml.so.0 libggml-base.so.0 libggml-cpu.so.0; do
  cp -L "$BUILD_DIR/ggml/src/$f" "$STAGE_DIR/lib/$f"
done
cp -L "$BUILD_DIR/ggml/src/ggml-hexagon/libggml-hexagon.so.0" "$STAGE_DIR/lib/libggml-hexagon.so.0"
# 全架构 DSP skel 一并带上（v68/v69/v73/v75/v79/v81），运行时 fastrpc
# 探测 CDSP 架构后自动加载 libggml-htp-vXX.so，无需预知目标机架构
cp "${SKELS[@]}" "$STAGE_DIR/lib/"
echo "==> 含 Hexagon HTP 后端与 $(ls "$STAGE_DIR"/lib/libggml-htp-*.so | wc -l) 个 DSP skel"

# strip：优先 NDK llvm-strip（x86_64 宿主），本机是 aarch64 时 NDK 二进制跑不了，
# 回退系统 binutils（aarch64 宿主的 GNU strip 原生支持 aarch64 ELF）
STRIP="${ANDROID_NDK_ROOT:+$ANDROID_NDK_ROOT/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-strip}"
if [[ -x "$STRIP" ]] && ! "$STRIP" --version >/dev/null 2>&1; then STRIP=""; fi
[[ -n "$STRIP" ]] || STRIP="$(command -v strip || true)"
if [[ -n "$STRIP" ]]; then
  echo "==> strip: $STRIP"
  # 只处理 ARM 产物；libggml-htp-*.so 是 Hexagon ELF，系统 binutils 不认识，
  # 也不能被非 Hexagon strip 碰（skel 本身只有 ~250K，无所谓）
  ARM_FILES=()
  for f in "$STAGE_DIR"/bin/* "$STAGE_DIR"/lib/libggml*.so; do
    case "$(basename "$f")" in libggml-htp-*.so) continue ;; esac
    [[ -f "$f" ]] && ARM_FILES+=("$f")
  done
  "$STRIP" "${ARM_FILES[@]}"
else
  echo "警告: 未找到可用的 strip，产物保留 debug_info（体积约大 10 倍）" >&2
fi

# 依赖自检：so 若仍依赖设备上不存在的库（如 libomp.so），推上设备才报
# CANNOT LINK EXECUTABLE——在这里提前拦下。
# 只查 ARM 产物；skel 的 libc.so/libgcc.so 是 QuRT DSP 侧的库，由 DSP 加载器
# 解析（不落在 Android 文件系统），不适用此检查
READELF="$(command -v readelf || true)"
if [[ -n "$READELF" ]]; then
  ARM_FILES=()
  for f in "$STAGE_DIR"/bin/* "$STAGE_DIR"/lib/libggml*.so; do
    case "$(basename "$f")" in libggml-htp-*.so) continue ;; esac
    [[ -f "$f" ]] && ARM_FILES+=("$f")
  done
  BAD_DEP=$("$READELF" -d "${ARM_FILES[@]}" 2>/dev/null \
    | awk '/Shared library/ {print $NF}' | tr -d '[]' \
    | grep -vE '^(libc|libm|libdl|liblog|libz)\.so$' \
    | grep -vE '^libggml(-(base|cpu|hexagon))?\.so(\.0)?$' || true)
  if [[ -n "$BAD_DEP" ]]; then
    echo "错误: 产物依赖设备上不存在的库: $BAD_DEP" >&2
    echo "      （OpenMP 依赖请用 -DGGML_OPENMP=OFF 重编，见 scripts/build_android_hexagon.sh）" >&2
    exit 1
  fi
fi

cat > "$STAGE_DIR/run.sh" <<'EOF'
#!/system/bin/sh
# mksh 兼容启动脚本。DSP skel 与库同目录；ADSP_LIBRARY_PATH 必须用 ';' 分隔
DIR=$(cd "$(dirname "$0")" && pwd)
[ -f "$DIR/lib/libggml-htp-v73.so" ] && export ADSP_LIBRARY_PATH="$DIR/lib"
# FLASH_ATTN_EXT 的 HTP kernel 开关（host 侧支持检查读这个开关，后端注册前 set）
export GGML_HEXAGON_EXPERIMENTAL=1
# 架构异常时可强制：GGML_HEXAGON_ARCH=v73 ./run.sh ...
# Phase 0 需求二：TASKSET_MASK 非空时绑核运行，如 SM6650 中核簇
# TASKSET_MASK=0x70 ./run.sh ...（cpu4-6 = A720@2.2G，cpu7 = 大核 0xF0 含之）
if [ -n "$TASKSET_MASK" ]; then
  LD_LIBRARY_PATH="$DIR/lib" exec taskset -a "$TASKSET_MASK" "$DIR/bin/voxcpm_tts" "$@"
fi
LD_LIBRARY_PATH="$DIR/lib" exec "$DIR/bin/voxcpm_tts" "$@"
EOF
chmod +x "$STAGE_DIR/run.sh" "$STAGE_DIR"/bin/*

echo "==> 打包完成: $(du -sh "$STAGE_DIR" | cut -f1)"
find "$STAGE_DIR/bin" "$STAGE_DIR/lib" -type f -exec ls -lh {} + | awk '{print "    " $5 "\t" $9}'

if [[ $DO_PUSH -eq 1 ]]; then
  echo "==> adb push -> $DEVICE_DIR"
  adb shell "rm -rf $DEVICE_DIR" && adb shell "mkdir -p $DEVICE_DIR/models $DEVICE_DIR/assets"
  adb push "$STAGE_DIR/bin" "$STAGE_DIR/lib" "$STAGE_DIR/run.sh" "$DEVICE_DIR/"
  if [[ -f "$MODEL" ]]; then
    echo "==> 推送模型（766M，USB 传输需几分钟）..."
    adb push "$MODEL" "$DEVICE_DIR/models/"
  fi
  [[ -f "$PROMPT_WAV" ]] && adb push "$PROMPT_WAV" "$DEVICE_DIR/assets/"
  echo "==> 设备端运行（6 Gen 4 实测 threads=3 占满 A720 中核簇最优）:"
  echo "    adb shell"
  echo "    cd $DEVICE_DIR && ./run.sh --backend hexagon --threads 3 \\"
  echo "      --model-path ./models/$(basename "$MODEL") \\"
  echo "      --prompt-audio ./assets/$(basename "$PROMPT_WAV") \\"
  echo "      --prompt-text '希望你以后能够做得比我还好呦。' \\"
  echo "      --text '你好，很高兴认识你。' --output ./out.wav"
else
  echo "==> 推送: scripts/package_android.sh --push"
fi
