#!/bin/bash
# 交叉编译 Android (aarch64 bionic) + Hexagon HTP (NPU) 后端版本。
# 产物运行于 adb shell（如 Snapdragon 6 Gen 4 / SM6650 平板，Android 16），
# --backend hexagon 时 Base_LM 走 HTP，其余 6 个模块保持 CPU。
#
# 与 scripts/build_run_hexagon.sh（本机 QCS8550 上原生编译运行）的区别：
#   - 用 NDK clang18 wrapper 工具链（bionic + lld + 静态 libc++）交叉编译
#   - GGML_OPENMP=OFF：设备上没有 libomp.so，缺了这项推上去就是
#     CANNOT LINK EXECUTABLE（ggml 自带线程池，不影响多线程性能）
set -e

BUILD_DIR=build-android-hex
# 完整 Hexagon SDK（编 DSP skel 必需；QAIRT runtime 编不了 skel）
HEXAGON_SDK="${HEXAGON_SDK:-/home/niwang/opt/hexagon-sdk}"
# aarch64-linux-android29 clang18 wrapper 工具链（含 NDK sysroot / lld / 静态 libc++）
TOOLCHAIN="${TOOLCHAIN:-$HOME/android-aarch64-toolchain.cmake}"

[[ -f "$TOOLCHAIN" ]] || { echo "错误: 找不到 Android 工具链 $TOOLCHAIN" >&2; exit 1; }

# 1. 删除旧的 build 目录（改工具链必须全量重配，旧缓存上追加无效）
rm -rf "$BUILD_DIR"

# 2. 配置 + 编译
#    Cortex-A720/A520（6 Gen 4）全系支持 dotprod/i8mm/bf16/fp16，架构串与
#    QCS8550 版本一致；GGML_NATIVE=OFF 禁用 -mcpu=native 探测（交叉编译无意义）。
cmake -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$TOOLCHAIN" \
  -DGGML_CPU_ARM_ARCH='armv8.6-a+dotprod+i8mm+bf16+fp16' \
  -DGGML_NATIVE=OFF \
  -DGGML_OPENMP=OFF \
  -DVOXCPM_HEXAGON=ON \
  -DHEXAGON_SDK_ROOT="$HEXAGON_SDK"
cmake --build "$BUILD_DIR" -j8

# 3. 产物清单
echo "==> 编译完成:"
ls -lh "$BUILD_DIR/examples/voxcpm_tts"
ls -lh "$BUILD_DIR"/ggml/src/*.so
ls -lh "$BUILD_DIR"/ggml/src/ggml-hexagon/*.so

# 4. 打包 + 推送 + 运行交给 scripts/package_android.sh（--push 可一步到位）
echo "==> 下一步: scripts/package_android.sh --push"
