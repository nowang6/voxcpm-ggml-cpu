# VoxCPM Q8_0 + F16 量化产物 · 推理对接说明

> 面向推理工程师。描述 `models/voxcpm-0.5b-q8_0-f16.gguf` 的张量类型布局、与上一版产物的差异、
> 以及推理代码需要修改的检查清单。所有数字均来自对产物文件的实测（2026-08-30）。

## 1. 产物文件

| 项 | 值 |
|----|----|
| 文件 | `models/voxcpm-0.5b-q8_0-f16.gguf` |
| 大小 | 760.74 MiB（800,839,552 字节） |
| md5 | `8471072fc735df2d4941e16136d1d424` |
| 格式 | GGUF v3，小端，数据段 32 字节对齐 |
| 张量数 / KV 数 | 558 / 69 |
| `general.file_type` | 7（`GGML_FTYPE_MOSTLY_Q8_0`） |
| `general.quantization_version` | 2 |
| 架构 KV | `general.architecture = llama`，`voxcpm_architecture = voxcpm` |

⚠️ **`voxcpm_dtype = 'bfloat16'` 是从原始 checkpoint 继承的元数据，描述的是转换前的源权重精度，
与本文件内张量的实际类型无关。推理侧请以张量头的 `type` 字段为准，不要读这个 KV。**

## 2. 相对上一版产物（`voxcpm-0.5b-q8_0.gguf`）的唯一变化

**136 个张量由 F32 降为 F16**（由量化工具新增的 `--preserve-f16` 开关产生）。其余内容不变：

- 342 个 q8_0 / f16 张量与旧文件**逐字节一致**；
- 80 个 norm 权重保持 F32，与旧文件**逐字节一致**；
- 张量顺序、命名、KV 元数据均未变化。

降级范围（全部已逐张量数值验证，见 §6）：

| 类别 | 数量 | 示例 |
|------|------|------|
| `stop.*` | 3 | `stop.stop_proj.weight` (1024×1024), `stop_head.weight` (2×1024), `stop_proj.bias` |
| 全部 `.bias` | 75 | 各 transformer / audio_vae 偏置 |
| 全部 `.alpha`（Snake 激活参数） | 57 | `audio_vae.decoder.model.2.block.0.alpha` |
| 1 维张量 + `locenc.special_token` | 1 | `locenc.special_token` (1024) |

## 3. 张量类型分布规则（闭合规则，可据此写加载器）

558 个张量恰好被以下三条规则覆盖，无例外：

| 规则 | 输出类型 | 数量 |
|------|----------|------|
| 名称以 `_norm.weight` / `.output_norm.weight` 结尾（含根 `output_norm.weight`） | **F32** | 80 |
| ≥2 维的 `.weight`（norm 除外），含 `token_embd.weight` | **Q8_0** | 310 |
| 其余全部（bias / alpha / stop / special_token / audio_vae 特保权重） | **F16** | 168 |

### 按子系统 pivot（子系统 × 类型 × 数量）

| 子系统 | q8_0 | f16 | f32 |
|--------|-----:|----:|----:|
| `blk.*`（root LM，24 层） | 168 | 0 | 48 |
| `residual_lm.blk.*`（6 层） | 42 | 0 | 13 |
| `locdit.*`（4 层 + 前后投影/时间 MLP） | 35 | 7 | 9 |
| `locenc.*`（4 层 + in_proj 等） | 29 | 2 | 9 |
| `audio_vae.*` | 30 | 151 | 0 |
| `stop.*` | 0 | 3 | 0 |
| `proj.*` / `fsq.*` | 5 | 5 | 0 |
| `token_embd.weight` | 1 | 0 | 0 |
| 根 `output_norm.weight` | 0 | 0 | 1 |

> 各子系统 F32 全部是 norm：`blk` 48 = 24×2（attn_norm + ffn_norm）；`residual_lm` 13 = 6×2 + 1
> （output_norm）；`locdit` 9、`locenc` 9 各为 4×2 + 1（output_norm）。

### F32 张量的完整名称模式（共 80 个，无一例外）

```
output_norm.weight                                ×1
blk.<N>.attn_norm.weight                          ×24
blk.<N>.ffn_norm.weight                           ×24
residual_lm.blk.<N>.attn_norm.weight              ×6
residual_lm.blk.<N>.ffn_norm.weight               ×6
residual_lm.output_norm.weight                    ×1
locdit.blk.<N>.attn_norm.weight                   ×4
locdit.blk.<N>.ffn_norm.weight                    ×4
locdit.output_norm.weight                         ×1
locenc.blk.<N>.attn_norm.weight                   ×4
locenc.blk.<N>.ffn_norm.weight                    ×4
locenc.output_norm.weight                         ×1
```

### Q8_0 组成

所有 ≥2 维 `.weight`（norm 除外）都是 Q8_0：attn_q/k/v/o、ffn_gate/up/down、
token_embd、`proj.*`、`fsq.*`、time_mlp 权重矩阵、audio_vae 普通卷积核（30 个）。
本产物基础类型是 Q8_0，敏感层升档不生效（Q8_0 已是最高量化档），全部权重统一 Q8_0。

### F16 组成（168 个）

- 全部 `.bias`（75）与 `.alpha`（57）；
- `stop.*` 全部 3 个；`locenc.special_token`；
- audio_vae 特保组：深度可分离卷积 / 转置卷积 / 采样率条件嵌入 / 未使用的 `fc_logvar`（32 个权重）；
- `proj.*` / `fsq.*` 的 bias。

## 4. Q8_0 块布局（本仓库 ggml 实测定义，ggml-common.h:219）

```c
#define QK8_0 32
typedef struct {
    ggml_fp16_t d;      // 每块的 fp16 scale
    int8_t      qs[32]; // 32 个 int8 系数
} block_q8_0;           // 34 字节 / 32 元素
```

- 行字节数 = `ne[0] / 32 * 34`（所有 q8_0 张量 ne[0] % 32 == 0）。
- 反量化：`w[i] = fp16_to_fp32(d) * qs[i]`。
- `general.quantization_version = 2`。

### audio_vae 卷积形状折叠（推理侧必须知道）

audio_vae 的**普通卷积核**（q8_0 的 30 个）在量化时把 3 维核 `[K, Cin, Cout]`
折叠成 2 维矩阵 `[K*Cin, Cout]`，数据按行连续；F16 保留的深度可分离卷积 `[7, 1, C]`、
转置卷积、线性层保持原维度，未折叠。请对照 tensorlist 清单核对形状。

## 5. 推理代码修改检查清单

1. **加载器接受 F16 的 1 维/2 维张量**：上一版里 bias / alpha / stop / special_token 是 F32，
   本版全部是 F16。如果加载路径对 1-D 张量硬编码 F32，会在这里挂掉。
   受影响名字模式：`*.bias`、`*.alpha`、`stop.*`、`locenc.special_token`（共 136 个）。
   两种处理方式：加载时统一 F16→F32 转换，或计算侧直接支持 F16 输入。
2. **norm 权重仍为 F32**：`*_norm.weight` / `output_norm.weight` 共 80 个，无需改动。
3. **q8_0 反量化路径不变**：块格式、scale 类型、34B/32elem 均与上一版一致。
4. **不要用 `voxcpm_dtype` KV 判断精度**（见 §1 警告）。
5. **audio_vae 卷积形状折叠**：q8_0 普通卷积核是折叠后的 2 维布局，F16 卷积核是原 3 维布局，
   加载时按类型区分（q8_0 = 折叠，f16 = 原形状）。
6. **逐张量校验**：加载时对 558 个张量做 名称→类型 核对，清单在
   `models/voxcpm-0.5b-q8_0-f16.tensorlist.txt`（name \t type \t ne0xne1xne2xne3，ne[0] 为最内维）。
7. **文件完整性**：md5 见 §1。

## 6. 数值精度验证结论（F32→F16 降级实测）

对 136 个降级张量做逐元素对比（新文件 F16 vs 旧文件 F32），全部无溢出（原始 absmax ≤ 7.1 ≪ 65504）：

| 类别 | 最大绝对误差 | 最大相对误差 | 说明 |
|------|-------------|-------------|------|
| `stop.*` / `locenc.special_token` | 2.98e-08 | — | 误差全部来自近零元素 |
| norm 权重 | — | — | 未降级，逐字节一致 |
| 普通偏置 | ≤ 5.5e-04 | ≈ 4.7e-04 | 即 F16 舍入精度（2^-11） |
| alpha（Snake） | ≤ 5.9e-04 | 4.76e-04 | 同上 |
| q8_0 / 原 f16 张量 | — | — | 逐字节一致，零误差 |

结论：降级误差封顶在 F16 机器精度（~4.9e-4 相对），无溢出、无下溢清零风险
（近零元素绝对误差 ≤ 3e-8），推理侧无需额外补偿。

## 7. 复现命令

```bash
./build/voxcpm-quantize \
    --input models/voxcpm-0.5b.gguf \
    --output models/voxcpm-0.5b-q8_0-f16.gguf \
    --threads 4 \
    --preserve-f16
```

## 8. 附：逐张量清单

`models/voxcpm-0.5b-q8_0-f16.tensorlist.txt`：`name \t type \t ne[0]xne[1]xne[2]xne[3]`
（558 行，ggml ne 顺序，ne[0] 为最内维）。加载器实现后可用它做逐张量 diff 校验。

## 9. 推理侧落地结果（2026-08-30）

§5 检查清单第 1 条采用**方案一：加载时统一 F16→F32 上转换**，已在 `src/weight-store.cpp`
实现并验证：

- `VoxCPMWeightStore::load_from_file` 改为：gguf 仅做元数据初始化，在自建 ggml 上下文中
  重建张量（F16→F32，其余类型 q8_0/f32 原样），数据加载时对 F16 张量逐元素
  `ggml_fp16_to_fp32` 上转换。原因：vendored ggml 的二元算子（add/mul/div）没有
  F32(src0)+F16(src1)→F32 路径，`ggml_add(x_f32, bias_f16)` 会直接 `GGML_ABORT`。
- 数值验证（`tools/dump_tensor_check.cpp` + gguf-py 独立解析）：558 个张量全部符合 §3
  闭合规则；432 个逐字节一致，136 个为 F16 舍入（近零元素绝对误差 ≤3e-8，与 §6 一致）；
  norm 权重哈希两产物完全一致。
- 行为验证：同 `--seed` 下同产物两次运行逐位一致；新产物端到端合成正常。

⚠️ **行为级注意**：F16 降级虽只引入 ~4.9e-4 相对误差，但模型含离散环节——
LocEnc→LM 投影之间的 FSQ（`tanh×scale` 后 `ggml_round` 硬取整）与停止判据阈值。
bias/alpha 的微小扰动会翻转部分 FSQ 码字（每处 +1/scale 的跳变），经自回归放大后
**同 seed 下新旧产物合成出内容不同的语音**（实测旧产物 step56 停止、新产物 step63 停止，
第 0 个 patch 的 latent 相对差异即达 18%）。这是产物本身的敏感性问题（§6 只做了张量级
验证，未覆盖行为级），不是推理代码缺陷。评估音质请直接试听新产物输出，不要与旧产物
波形逐样本对比。
