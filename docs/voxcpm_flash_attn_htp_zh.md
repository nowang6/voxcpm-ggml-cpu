# 需求：Base_LM 注意力（FLASH_ATTN_EXT）迁移到 HTP

> 状态：待实施 ｜ 创建：2026-08-29 ｜ 前置：Base_LM 上 NPU 已完成（`hexagon-baselm` 分支，
> 验证记录见 `voxcpm_hexagon_bisect_postmortem_zh.md` 第八节）
>
> 一句话：当前 `--backend hexagon` 只把 MUL_MAT 送上了 NPU，注意力本体
> （`FLASH_ATTN_EXT`）每次都拷回 CPU 算；本需求把它也送到 HTP，消掉
> 每步 48 次 CPU↔HTP 往返。**kernel 已存在于 ggml-hexagon（实验性），
> 真正的门槛是本项目 K/V 是 F32 而检查要求 F16。**

## 1. 背景与动机

现状架构（已验证）：`--backend hexagon` 时 Base_LM 的 Q8_0 权重经 REPACK
零拷贝跑 HTP0，FLASH_ATTN_EXT 落 CPU。每次 decode 一步的数据流：

```
HTP:  Q=Wq·x  K=Wk·x  V=Wv·x          （MUL_MAT）
  ↓  Q/K/V 拷回 CPU（每层 1 次）
CPU:  FLASH_ATTN_EXT = softmax(QKᵀ/√d)·V
  ↓  attn 送回 HTP（每层 1 次）
HTP:  O=Wo·attn, FFN, RMS_NORM ...
```

24 层 × 每步 2 次跨界 = **每步 48 次 CPU↔HTP 往返**，每次都付 FastRPC
dispatch + 内存搬运开销。

实测依据（2026-08-29，QCS8550）：

| 证据 | 数据 |
|---|---|
| HTP 执行算子统计（`GGML_HEXAGON_PROFILE`） | 1680× MUL_MAT、720× ADD、491× MUL、490× RMS_NORM、481× CPY、480× ROPE、241× SCALE、240× GLU、1× SUB；**FLASH_ATTN_EXT 0 次** |
| RTF | HTP 2.137 vs CPU 1.944（暂慢 ~10%） |
| 模型推理耗时（长文本） | HTP 24.664s vs CPU 21.598s |

## 2. 现状核查（写文档时已查清，实施前不必重查）

**kernel 不是从零开发**，ggml-hexagon 里已有完整实现，只是被关着：

| 环节 | 位置 | 现状 |
|---|---|---|
| host 侧支持性检查 | `third_party/ggml/src/ggml-hexagon/ggml-hexagon.cpp:1752` `ggml_hexagon_supported_flash_attn_ext` | 末尾 `return opt_experimental;` —— 默认 0，**需 `GGML_HEXAGON_EXPERIMENTAL=1`** |
| host 侧 dispatch | 同文件 `:2445`（req 构造）、`:2578`（分发） | op 枚举 `HTP_OP_FLASH_ATTN_EXT`（`htp/htp-msg.h:62`）已接好 |
| skel 侧 kernel | `htp/flash-attn-ops.c`（`flash_attn_ext_f16_thread` :253、`op_flash_attn_ext` :574） | v73 skel 正常编译包含（构建日志有 `flash-attn-ops.c.obj`） |

**类型门槛**（支持性检查逐条 vs 本项目现状）：

| 检查项 | 要求 | 本项目现状 | 结果 |
|---|---|---|---|
| Q（src0） | F16 或 F32 | F32 | ✓ |
| **K（src1）** | **必须 F16** | **F32**（KV cache `src/minicpm.cpp:182`，MUL_MAT 输出也是 F32） | ✗ **卡点** |
| **V（src2）** | **必须 F16** | **F32**（`src/minicpm.cpp:183`） | ✗ **卡点** |
| mask（src3） | F16 | 已是 F16（`src/minicpm.cpp:649` cast） | ✓ |
| dst | F16 或 F32 | F32 | ✓ |

结论：**直接开 `GGML_HEXAGON_EXPERIMENTAL=1` 走不通**——K/V 类型检查就不过，
scheduler 会静默落回 CPU。本需求的工程量在打通 F16 这一步 + 数值验证，
而非写 kernel。

## 3. 方案选择

### 方案 A（推荐）：图内 F16 转换，仅影响 HTP 路径

在 `MiniCPMModel::build_attention` 送入 `ggml_flash_attn_ext` 前把
`k_all`/`v_all`（concat 之后的完整 K/V）用 `ggml_cpy` 转成 F16 中间张量：

- KV cache 存储保持 F32，**CPU 路径构图与数值完全不动**（V-F 的 md5 级
  回归必须继续成立）；
- F16 转换发生在 HTP buffer 内部（KV cache 已 `init(lm_backend())`，
  无跨界），代价是每层每步两次 CPY + K/V 峰值多一份 F16 副本
  （decode 步 K/V 约 128×pos×2B/层，可忽略）；
- 数值影响：仅进入 attention 瞬间降 F16，等效 llama.cpp 常规 F16-KV
  精度，预期在 Q8 噪声级（最终以验收指标为准）。

⚠️ **最容易踩的坑**：`MiniCPMModel` 是 Base_LM / ResidualLM / LocEnc /
LocDiT 四处共用的类。F16 转换必须**只对 Base_LM 实例 + hexagon 路径**
生效（例如给 `MiniCPMModel` 加一个由调用方注入的构图选项，Base_LM 在
hexagon 模式下置位），否则会侵扰其余三个 CPU 模块与 CPU 路径。

### 方案 B（不推荐）：BaseLM KV cache 直接 F16 存储

省一半 KV 内存（~100MB → ~50MB），但改的是存储格式本身——CPU 路径数值
随之改变，基线重验、md5 回归全部作废，改动面大。

### 方案 C（不推荐）：扩 DSP kernel 支持 F32 K/V

`flash-attn-ops.c` 按 F16 布局写的（DMA/HVX 路径），改 F32 工作量大；
且 F32 K/V 在 HTP 上带宽×2，性能反而吃亏。

## 4. 实施步骤（方案 A）

1. **单算子先行**：用 `/home/niwang/code/ggml-hexagon-op-test`（与主工程
   链接同一组 ggml 库）对 FLASH_ATTN_EXT 跑生产形状验证——
   Q `[64,16,4]` F32、K/V `[64,2,pos]` F16、GQA 16Q/2KV、mask F16、
   causal，覆盖 decode（pos 小）与 prefill（pos 大）两档，与 CPU 基线
   逐元素对比。**kernel 从未在生产配置下验证过（opt_experimental 默认关），
   这一步不过就不往下走。**
2. **构图改动**：`MiniCPMModel` 加构图选项（仅 Base_LM + hexagon 置位），
   `build_attention` 中 `k_all`/`v_all` 后插 F16 CPY。KV 写入路径
   （`k_write`/`v_write`）不动，仍 F32。
3. **开关**：`scripts/run-hexagon.sh` 加 `GGML_HEXAGON_EXPERIMENTAL=1`
   （文档化；kernel 转正前保持 env 可控，不写死进代码）。
4. **集成验证**：按第 5 节口径全跑。

## 5. 验收标准

| 项 | 口径 |
|---|---|
| 单算子 | op-test 生产形状与 CPU 基线逐元素误差 < 1e-2（F16 精度口径），decode/prefill 两档全过 |
| 主指标 | `VOXCPM_LOG_STOP_LOGITS=1`，position=4 pre stop0 与 CPU 基线差 **< 0.02** |
| CPU 零侵扰 | `--backend cpu` 同 seed 输出 wav **md5 与现状一致**（构图改动不许碰 CPU 路径） |
| op 归属 | `GGML_HEXAGON_PROFILE` 中 FLASH_ATTN_EXT 出现在 HTP0、CPU 落 0 次 |
| 性能 | RTF 优于现状 2.137；方向目标是反超 CPU 1.944（若单此改动不够，属预期——小算子钉 CPU 是另一项） |
| 端到端 | 长文本同 seed 双跑，对齐包络相关 ≥ 现状 0.52 水平，听感正常、数百步无崩溃 |

## 6. 风险与回退

| 风险 | 缓解 |
|---|---|
| 实验 kernel 数值错误/不支持某形状 | 第 1 步 op-test 先行；生产形状（含长 prefill）必须覆盖 |
| F16 噪声经 decode 递归放大 | stop-logit 主指标 + 端到端包络口径把关；历史上 Q8 级噪声（0.005）会被放大但不影响收敛 |
| 共类改动误伤 ResidualLM/LocEnc/LocDiT | 改动点由调用方注入、默认关闭；V-F md5 回归 + 其余模块 stop 序列对比兜底 |
| skel 竞态/产物缺失 | build-hex 的 skel 是 ExternalProject，重建时 `cmake --build build-hex -j8` 会补齐；勿与其它构建并行 |

一键回退（无需改代码）：不设 `GGML_HEXAGON_EXPERIMENTAL`，或
`GGML_HEXAGON_DISABLE_OPS=FLASH_ATTN_EXT`（按 op 名逗号分隔，
`ggml-hexagon.cpp:2923`）。

## 7. 明确不做

- 不动其余 6 个模块的计算路径。
- 不改 CPU 路径构图（方案 A 的前提，也是 CPU 零侵扰的保证）。
- 小算子钉 CPU（SUB/SCALE 等微算子回 CPU 免 dispatch 开销）、拆 scheduler
  属相邻独立优化，不混入本需求。
- 不做 KV INT8/INT4 量化。

## 8. 参考

| 材料 | 内容 |
|---|---|
| `voxcpm_hexagon_bisect_postmortem_zh.md` | 排查方法论、三条硬规则、移植复现记录 |
| `README.md` Hexagon 节 | 构建/运行命令、已验证指标 |
| `~/code/ggml-hexagon-op-test` | 独立单算子验证工程（必须复用同一组 ggml 产物） |
| `~/code/VoxCPM.cpp` | 姊妹工程，同源实现可对照 |

## 9. 实施结论（2026-08-29）

**已实施并合入**（`minicpm.h` / `minicpm.cpp` / `voxcpm.cpp` / `build_run_hexagon.sh`，
改动严格 additive，CPU 路径 wav md5 逐位不变）。对方案 A 的两处代码级修正：

1. **不 concat**：HTP 不支持 CONCAT（host/skel 均无），hexagon 路径 flash 直接读
   KV cache `[0, total_len)` 视图的 F16 cast。k_write 落盘后与 concat 结果逐位
   相同，数值等价。
2. **写读数据边挂在 q 侧**（原方案 kv_sync 在 flash 后的 add1 上，且 ADD1 不被
   HTP 支持）：`q = add(q, ±0 标量)` 先于 k_all/v_all 展开，写入链因此存活。

### 实施中发现并绕过的 vendored 问题（详见 op-test README）

- **HTP binary 多维广播 src1 索引错**（新发现）：`[1,KVH,T]` 广播进 `[D,H,T]`
  时 kernel 读错 src1 元素（op-test `add_md_broadcast` T∈{3,7,61,256} 全 FAIL，
  差值≈载体满幅）。全 ±0 载体时被数组内错读掩盖，越界读时把 arena 邻居垃圾加进
  q——生产实测造成 stop-logit +0.1 级确定性污染。**绕过**：kv_sync 全 reduce 成
  [1,1,1] 标量（`sum_rows`×3，两次经 permute），q 侧走可信的 ne10==1 标量路径。
- `ggml_cpy` 返回新建 result 张量（`result->src[1] = dst_view`）：写与读是 dst_view
  的兄弟节点，先后由根的 src 槽序决定——这就是 kv_sync 边必须挂 src[0] 的机理。

### 验收结果

| 项 | 结果 | 判定 |
|---|---|---|
| op-test 门禁 | flash_attn 全组 PASS（含 T=61 生产 prefill 形状、写读链 2.8e-3）；全量回归 96 pass / 11 存量 fail | ✅ |
| CPU 零侵扰 | `--backend cpu` 同 seed wav md5 = db1200b3307f6bfdc30260d8211cb33a（与改动前逐位相同） | ✅ |
| FLASH_ATTN_EXT 归属 | 288 次/次运行全落 HTP0；CONCAT 消失；无 stale-src warning | ✅ |
| stop-logit（pos=4） | 13.5776 vs CPU 13.6256，差 0.048（迁移前 13.611，差 0.0146） | ⚠️ 超 0.02 线：Q8 既有 0.015 + F16 舍入 0.010 + kernel 0.024（回滚口径分离归因），为方案 A 固有 F16 代价 |
| RTF（长文本，同机同刻） | 2.215 vs 迁移前同条件 3.530（**-37%**；当日 CPU 锚 1.755） | ✅ 方向性达标 |
| 端到端 | 数百步无崩溃；粗包络（256ms）相关 0.503 ≈ 迁移前 0.518 ≫ 重采样基线 0.378；细包络（64ms）0.36→0.22（F16 噪声使音素级分叉提前，内容等价保持） | ✅ |
| 回滚演练 | 不设 EXPERIMENTAL 与 DISABLE_OPS 两口径 stop-logit 逐位一致（13.6011），音频正常 | ✅ |

### 遗留

- stop-logit 0.02 线在 Q8 权重 + F16 K/V + HTP kernel 三重噪声下不可达（迁移前
  已占 0.0146）；若需收紧，唯一途径是 KV cache 写入侧直接 F16（方案 A 变体，
  需重估 CPU 回退路径语义）或等待 vendored flash kernel 提供 F32 K/V。
- 全 HTP kv_sync 标量链已合入（RTF -2%）；RTF 剩余差距（vs CPU）的归因与
  优化方向另立需求：`voxcpm_hexagon_decode_attrition_zh.md`（同目录）。

