# 需求：Hexagon decode 性能差距归因与优化

> 日期：2026-08-29。状态：**需求（未实施）**。前置：FLASH_ATTN_EXT 迁移已完成
> （`voxcpm_flash_attn_htp_zh.md` §9），RTF 3.530 → 2.215（-37%），当日 CPU 锚 1.755。

## 1. 原则：先归因、后动手

decode 剩余差距（36ms/step）有三个互斥候选桶，各自对应完全不同的改法；未归因
前投入任何单一方向（如写侧 F16 cache）都有押错方向、白干几天的风险。**最高性
价比的第一步不是代码，而是半天的三组 A/B 差分实验**——用现成开关即可完成，
之后每项改动都有数据背书。

## 2. 现状差距（长文本，同机同刻双跑）

| 模块 | hexagon | CPU | 差 |
|---|---|---|---|
| AudioVAE encode | 1.386s | 1.399s | ~0 |
| **Model inference** | **29.941s** | **22.606s** | **+7.3s ← 全部差距** |
| AudioVAE decode | 4.979s | 4.895s | ~0 |

Model inference 内部：decode 0.137 vs 0.101 s/it（**+36ms/step**，×161 步 ≈
5.8s），prefill ~1.5s。

**已排除的嫌疑——host 侧 dispatch**：`GGML_HEXAGON_PROFILE=1` 聚合
（`/tmp/hex_prof2.log`，~7 图样本）每图 host call-usec 合计仅 ~2-3ms：

| op | 次/样本 | host call-usec 均 |
|---|---|---|
| MUL_MAT | 1512 | 2.3µs |
| ROPE / GLU / SUM_ROWS | ~216-432 | ~6µs |
| FLASH_ATTN_EXT | 216 | 0.7µs |
| 其余（CPY/ADD/MUL/SCALE/RMS_NORM） | ~2500 | ≤3.5µs |

注意：profile 里 `op-usec` **全为 0**，skel 侧 DSP 执行时间未上报——**DSP 侧
真实耗时目前不可见**，归因的盲区在这里（见实验 ④）。

## 3. 三个候选桶

### 桶 A：O(pos) 每步全量重 cast（估算 ≈ 差距的 ~10%）

每层每步对全量 KV cache 做 2 次 F32→F16 cast（`[64, 2, pos]`，k/v 各一），流量
随 pos 线性涨：

- 流量：24 层 × 2 × (107KB 读 + 54KB 写) ≈ **7.8MB/step**（长文本平均 pos≈210），
  HTP 有效带宽按 5GB/s 保守估算 ≈ 1.6ms；
- 调用数：48 次/step，dispatch+DMA 开销按 50µs/次 ≈ 2.4ms；
- 两条路径取大：**cast 最多贡献 2~4ms/step ≈ 差距的 10%**。

对应改动是「KV cache 写入侧直接 F16」（写时 cast 一次，读路径零 cast）：确定
赚但只赚零头。附带收益：cache 内存**减半**（非双份 shadow 方案的 +25MB），数值
与现状逐位一致（舍入次数不变）。**值得做，但不该第一个做。**

### 桶 B：HTP kernel 对 M=1 decode 形状低效（嫌疑最大，从未被单独证明）

MUL_MAT（Q8 repack GEMV）与 FLASH_ATTN_EXT kernel 均为大 M 设计（分块、双缓冲、
repack 布局）；M=1 时 repack 读取模式与分块策略可能严重低效。

历史交叉数据点说明问题：

| 配置 | 总时长 | BaseLM 段 |
|---|---|---|
| 全 CPU | 28.9s | 22.6s |
| matmul@HTP + flash@CPU（迁移前） | 57.9s | ~51.5s |
| matmul@HTP + flash@HTP（现在） | 36.3s | 29.9s |

flash 上 HTP 净赚 ~21.6s（51.5→29.9）没有争议；但 **matmul 上 HTP 在 decode 段
究竟赚多少、还是本身负贡献，目前没有一份数据能分离出来**——它一直和 flash 的
归属混在一起。

### 桶 C：调度/同步开销（未测）

sched 拆 split 的 input 拷贝、每图末 synchronize 的等待串行化。host dispatch
已被 profile 排除，但这些跨界动作不在 call-usec 口径里。`GGML_SCHED_DEBUG=2`
可数每步 split 数。

## 4. 实验设计（半天，长文本同 seed `--seed 42 --threads 5`，每跑 ~40s）

全部用现成开关做差分，**无需改代码**：

```bash
# ① 全 HTP 基准（已有）：0.137 s/it
# ② 关 flash：差值 = flash@HTP 净贡献（含消除/引入的跨界）
GGML_HEXAGON_DISABLE_OPS=FLASH_ATTN_EXT ./scripts/build_run_hexagon.sh --seed 42 ...
# ③ 关 matmul（关键实验）：差值 = matmul@HTP 在 decode 段的净贡献
GGML_HEXAGON_DISABLE_OPS=MUL_MAT ./scripts/build_run_hexagon.sh --seed 42 ...
# ④ 查 skel op-usec 全 0 的原因（HTP profiling 的 DSP 侧开关，查 QAIRT 文档/
#    htp-msg.h）：打开后 per-op DSP 耗时直接可读，归因一步到位
# ⑤ 可选：GGML_SCHED_DEBUG=2 数每步 split 数，评估桶 C
```

注意事项：

- 跑前确认 `GGML_HEXAGON_EXPERIMENTAL=1` 已 export（关某算子后，其余算子仍需
  它才能留在 HTP）；
- 控制变量：同机同刻、同 seed、同 threads、同一构建目录的二进制；
- ③ 里 MUL_MAT 回 CPU 时图里出现大量 HTP↔CPU split，本身会抬高开销——若 ③
  RTF 仅小幅变差，说明 matmul 净贡献 ≈ 0 而非正的；需要结合 ② 的差值综合判断。

## 5. 判读表

| ③ 的结果 | 结论 | 下一个改动 | 预期收益 |
|---|---|---|---|
| RTF 明显变差（matmul@HTP 是赚的） | 桶 B 的 matmul 排除，嫌疑集中 flash kernel M=1 效率 + 桶 C | 写侧 F16 cache + 减 split + flash 形状专项 | 各吃零头，合计 ~10-20% |
| RTF 持平或变好 | **matmul@HTP 在 decode 是负贡献** | decode 图 MUL_MAT 钉回 CPU / 按 M 混合调度（`ggml_backend_sched` 层面，不碰 vendored） | 上限 ~7s，RTF 直逼 1.75 |

## 6. 押注与优先级

1. **实验 ③ 优先**——若命中「matmul@HTP 在 decode 段负贡献」，钉 CPU 是一处小
   改动吃掉 ~80% 差距的买卖，性价比比写侧 F16 高一个量级；
2. 未命中则「写侧 F16 cache（读路径零 cast）+ 减 split」组合，届时数据背书；
3. **不建议投入质量向**（stop-logit 0.048 / 细包络 0.22）：受「不改 vendored」
   约束，根本解法（flash kernel 支持 F32 K/V）只能推上游；写侧 F16 不减噪声；
   粗包络 0.503 已达内容等价标准，建议接受现状；
4. AudioVAE decode（4.98s，占 13.7%，纯 CPU 卷积/上采样）：独立新需求，收益
   上限 ~0.3 RTF，工程量大，不在本需求范围。

## 7. 约束继承

- 「不改 vendored ggml」「不动 CPU 路径构图」「不写新 HTP kernel」三条继续有效；
- 钉 CPU / 混合调度走 `ggml_backend_sched` 层面，属可做范围；
- 任何改动保持 additive，`--backend cpu` 路径 wav md5 必须逐位不变
  （db1200b3307f6bfdc30260d8211cb33a）。

## 8. 参考

| 文档 | 内容 |
|---|---|
| `voxcpm_flash_attn_htp_zh.md` §9 | 迁移验收结果与遗留项（本需求的前置结论） |
| `voxcpm_hexagon_bisect_postmortem_zh.md` | A/B 差分排查方法论（本实验直接复用） |
| `/tmp/hex_prof2.log` | host dispatch 聚合样本（§2 表格来源） |
| `/tmp/cpu_long_new.log` / `/tmp/hex_long_fix.log` | 现状差距双跑日志（§2 来源） |
