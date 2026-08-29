# Phase 0：零风险修复与测量归因需求

> 目标：不动算子实现、不动量化格式、不动模型结构，先吃掉纯工程损耗，并为后续
> 优化（量化 / batch decode / HTP 融合）拿到精确的归因数据。
> 预期：Base_LM 推理耗时 -20%~40%（依据见 §0.3 带宽对账）。

## 0. 背景与基线

### 0.1 平台与基线数据

| 项 | 值 |
|---|---|
| 目标设备 | Snapdragon 6 Gen 4（SM6650P，volcano），Android 16，root shell |
| 核簇 | cpu0-3 = A520@1.8G（小核）｜ cpu4-6 = A720@2.2G（中核）｜ cpu7 = A720@2.3G（大核） |
| 部署形态 | `/data/local/tmp/voxcpm-hex`（NDK 交叉编译 + DSP skel，见 README §3.2） |
| 基准文本 | 仓库标准长文本（`build_run_hexagon.sh` 内置文案），输出 13.76s 音频 |

长文本实测（2026-08-29，threads=3）：

| 后端 | 全管线 RTF | 仅 Base_LM | 模型推理耗时 |
|---|---|---|---|
| CPU | **3.824** | **2.889** | 39.76s |
| HTP（v73） | 9.44（短文本口径） | ~6.9 | 13.34s（短文本） |

耗时预算（CPU 长文本 52.6s）：**Base_LM 39.8s（76%）**、VAE decode 9.9s（19%）、
VAE encode 3.0s（固定成本，5.7%）。→ 本阶段全部动作围绕 Base_LM。

### 0.2 已知问题证据

1. **decode 每步 re-reserve**：日志每个 decode step 都打
   `ggml_backend_sched_alloc_splits: failed to allocate graph, reserving (backend_ids_changed = 0)`。
   触发点 `third_party/ggml/src/ggml-backend.cpp:1413`：`gallocr_alloc_graph` 失败
   → 整个 sched free + reserve + alloc 重规划（重拓扑、重分配、split 输入重寻址）。
2. **大小核调度漂移**：参考项目（VoxCPM.cpp README）实测 threads≥4 吞吐塌缩一个
   数量级，塌缩纯粹来自线程漂移到小核/跨簇迁移。
3. **CPU decode 带宽效率仅 ~22%**：363.6 MiB 权重/步 ÷ 实测 0.25s/步 ≈ 1.45 GB/s，
   而中核簇实测 matmul 带宽 ~6.5 GB/s → decode 理论下限 ~56ms/步，实际 ~250ms/步，
   差值 4.5× 去向未知（host 税 / 非权重算子 / 带宽效率）。

### 0.3 本阶段目标口径

- 主指标：长文本全管线 RTF（三口径：Full / Without-VAE-encode / 仅 Base_LM）
- 副指标：decode it/s、`reserving` 日志出现次数
- 数值安全性指标：输出 wav md5（CPU 路径必须逐位一致）／stop-logit 对齐（HTP 路径）

---

## 1. 需求一：修复 decode 每步 re-reserve（改代码，最高优先级）

### 1.1 根因

`MiniCPMModel::forward`（`src/minicpm.cpp:848`）单步 decode 路径（`:908`，n_tokens=1）
里，attention 读缓存的视图长度 `total_len = n_past + n_tokens`（`attention_forward`，
`:665`）每步 +1。图里所有依赖 total_len 的张量（k/v 视图 `get_k/get_v` 的
`[0, seq_len)` 视图、RoPE 位置 `ggml_arange(0, total_len)`、causal mask
`[total_len, n_tokens]`）随之每步变形 → arena 比上一步 reserve 的大 →
`alloc_graph` 失败 → sched 每步整体重规划。

### 1.2 修改需求

1. 引入 **padded 读长度** `n_kv_read = min(align_up(total_len, PAD), max_length)`，
   `PAD = 64`（常量，可经 env `VOXCPM_KV_PAD` 覆盖，0 = 关闭回旧行为）。
   `n_kv_read` 只在跨过 PAD 边界时增长，其余 step 图形状恒定。
2. attention 内所有按 `total_len` 构建的张量改按 `n_kv_read` 构建：
   k/v 缓存视图（F32 与 `cache_f16` flash 两条分支都要）、RoPE 的 positions
   arange、causal/attention mask。
3. **mask 必须把 `[total_len, n_kv_read)` 填 -inf**（flash 分支的 mask 第 4 输入、
   非 flash 分支的 softmax mask 都要覆盖 padded 区），保证 padded 键位零贡献。
4. **padded 区的 K/V 存储必须保证有限值**：首次跨入新 PAD 区间时对
   `[total_len, n_kv_read)` 区段写零（或 reserve 时整体 zero-init 一次）。
   理由：softmax 权重 +0 × 垃圾值 = 0 安全，但垃圾字节恰为 NaN/Inf 位型时
   `NaN × 0 = NaN` 会污染输出。
5. prefill 路径（n_tokens>1，`:869`）行为不变（prefill 一次性，无稳定化收益）。
6. max_length 边界：`align_up` 后超过 `max_length()` 时 clamp（且不小于
   total_len），允许最后一段 pad 不齐——图变形只发生在收尾段，可接受。

### 1.3 验收

| 项 | 标准 |
|---|---|
| 日志 | decode 全程 `reserving` 仅出现在阶段切换处（prefill 后、decode 首步），**逐步打点消失** |
| CPU 数值 | 同 seed 同文本，输出 wav **md5 与修复前逐位一致**（mask -inf + 零填充在数学上零贡献的强验证） |
| HTP 数值 | stop-logit 对齐口径不劣化（工具链：`VOXCPM_LOG_STOP_LOGITS` 等，README §3.1） |
| 性能 | 长文本 CPU RTF 与修复前同刻双跑对比，给出 Δ；HTP 后端同步跑一组 |

### 1.4 风险与回滚

- 单独 commit，`VOXCPM_KV_PAD=0` 即回旧行为，无需 revert。
- 已知风险：HTP FLASH_ATTN_EXT 对新形状（非自然增长的对齐长度）可能触发
  vendored 坑清单 #2（DMA 对齐越读）——op-test 先验证 `total_len ∈ {69, 128, 192}`
  形状，异常则 HTP 侧暂用 `GGML_HEXAGON_DISABLE_OPS=FLASH_ATTN_EXT` 兜底，
  CPU 侧不受影响。

---

## 2. 需求二：绑核运行（不改 C++，脚本层）

### 2.1 现状

`voxcpm_tts` 无 `--pin` 参数（`tts_offline.cpp` 只有 `--threads`）；设备有
`/system/bin/taskset`。核簇布局见 §0.1。

### 2.2 修改需求

`run.sh` 增加 `TASKSET_MASK` 环境变量（空 = 不绑，保持现状）：

```sh
# 用法：TASKSET_MASK=0x70 ./run.sh ...
CMD="..."; [ -n "$TASKSET_MASK" ] && CMD="taskset -a $TASKSET_MASK $CMD"
```

`package_android.sh` 生成的模板同步更新。

### 2.3 验收

长文本跑三组对比并出表：不绑（基线）/ `0x70`（纯中核簇，3 线程）/ `0xF0`
（中核+大核，4 线程）。确认绑核后 decode it/s 方差显著收窄（连续 10 步
it/s 的 max/min 比）。

---

## 3. 需求三：全管线 threads 扫描（不改代码，纯测量）

### 3.1 依据

threads=3 的最优性来自 GEMV matmul 单项基准（参考 README），不代表全管线：
VAE decode（conv/DiT，占 19%）的计算形态不同，可能吃更多线程。

### 3.2 方案与验收

在需求二选出的绑核方案上，`--threads ∈ {3, 4, 6}` × 长文本，出 RTF 表
（三口径），确定后续所有基准的默认 threads。若最优值 ≠ 3，更新
`build_run_hexagon.sh` / `package_android.sh` / README 里的推荐值。

---

## 4. 需求四：CPU decode 带宽对账（纯测量，产出归因数据）

### 4.1 要回答的问题

`250ms/步 - 56ms/步（带宽下限）= ~194ms/步` 去了哪里。候选：sched/host 税
（需求一修复后应显著缩小）、attention/采样等非权重算子、MUL_MAT 实际带宽效率、
线程同步等待。

### 4.2 方案

1. 需求一合入前后各测一次，隔离"re-reserve 税"的绝对值。
2. decode step 内分相计时（新增调试 env `VOXCPM_DECODE_PHASE_TIMING=1`，
   `ggml_time_us` 粒度：graph build / sched alloc / graph compute / 采样后处理），
   输出每相 µs/步均值。
3. 有条件则 `perf stat`（IPC / 上下文切换）佐证同步等待；设备无 perf 不阻塞，
   以 2 为主。

### 4.3 产出

归因表 + 结论一页：剩余差距的主要成分排序，直接决定 Phase 1（量化，砍带宽）
与 Phase 2（batch，砍固定开销）的优先级。**本需求不改任何计算路径。**

---

## 5. 统一验收流程

每项需求合入前后各跑一轮，跑批口径沿用仓库惯例（同刻双跑取优）：

```bash
# 平板长文本基准（CPU 路线；HTP 路线加 --backend hexagon）
adb shell "cd /data/local/tmp/voxcpm-hex && TASKSET_MASK=0x70 ./run.sh \
  --backend cpu --threads <需求三结论> \
  --model-path ./models/voxcpm-0.5b-q8_0.gguf \
  --prompt-audio ./assets/zero_shot_prompt.wav \
  --prompt-text '希望你以后能够做得比我还好呦。' \
  --text '<标准长文本>' --output ./out.wav"
```

记录：三口径 RTF、decode it/s、`reserving` 次数、输出 wav md5、
（HTP 时）stop-logit 对齐值。结果追加到本文档 §6 结果表。

## 6. 结果表（合入后回填）

| 项 | 修复前 | 修复后 | Δ | 数值验证 |
|---|---|---|---|---|
| 需求一 re-reserve | | | | |
| 需求二 绑核 | | | | |
| 需求三 threads | | | | |
| 需求四 归因 | — | （数据表） | — | — |

## 7. 明确不在本阶段范围

- Phase 1：Base_LM 权重 Q8_0 → Q4（砍带宽）
- Phase 2：多 token batch decode（砍固定开销，GEMV→GEMM）
- Phase 3：HTP 算子融合（QKV 合一 / rms_norm+mul / mask 缓存 / 消 f32→f16 CPY）、
  unsigned PD 限频验证、HTP profile 计数器修复
- Phase 4：VAE decode kernel 与线程配比
