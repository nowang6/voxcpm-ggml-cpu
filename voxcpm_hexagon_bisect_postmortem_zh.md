# VoxCPM Hexagon 数值发散二分排查复盘（2026-08-28）

> 任务：在 VoxCPM 上二分定位 Hexagon HTP（NPU）模式输出全噪音/数值发散的根因，
> 约束为不重量化（保持 GGUF Q8_0 原样）、不修改 `ggml-hexagon.cpp`（只读）。
> 结论：**HTP kernel 从头到尾是对的，根因是应用侧 `src/backend.cpp` 的两处
> scheduler 用法错误**，均已修复并验证（stop-logit 13.611 vs CPU 13.6256，
> Q8 噪声级一致）。本文记录排查方法、证据链与经验教训。

## 一、任务背景与初始状态

`--backend hexagon` = 仅 BaseLM 上 NPU（24 层 Q8_0 matmul 走 HTP，其余模块 CPU）。
集成完成后实测：prefill 第一个多行 matmul 即偏离（stop0 3.70 vs CPU 13.63），
decode 的 hidden 冻结为常数、输出全噪音。此前的判断是"v73 HTP MUL_MAT 数值错误"，
但该结论与 op-test 部分结果矛盾，需要系统性二分。

## 二、排查方法论（按实际执行顺序）

### 1. 先建立可靠的测量仪表

数值发散无法靠听音频定位，第一步是给管线装上"数字探针"：

- `VOXCPM_LOG_STOP_LOGITS=1`：在 decode 循环打印 stop 分类器 logits（pre/post_base 两个相位）
- 选择 position=4 的 `pre stop0` 作为主指标：CPU 基线 = **13.6256**，任何偏离即为坏

价值：一个标量指标，让每次实验的结果可比较、可记录、可判断修复是否生效。

### 2. 建立对照实验，把问题空间一分为二

| 模式 | 权重位置 | 计算路径 | 当时结果 |
|---|---|---|---|
| CPU 基线 | CPU | CPU | 13.6256 ✓ |
| no-offload（`VOXCPM_DISABLE_BASELM_OFFLOAD=1`） | CPU | sched 管线 | 42.0264 ✗（漂移但能跑） |
| full offload | HTP REPACK | HTP | 3.69596 ✗（冻结） |

no-offload 也错 → 问题不只是"权重进了 NPU"；full offload 错得最规整 → 输入丢了
（stop head 退化为只看 bias）。这提示怀疑方向转向**集成层（scheduler/拷贝/内存布局）**。

### 3. kernel 层与应用层解耦验证

构建独立工程 `ggml-hexagon-op-test`（`~/code/`），**链接与 VoxCPM 完全相同的
`libggml.so`/`libggml-hexagon.so`/`libggml-htp-v73.so`**，直接
`ggml_backend_graph_compute()` 提交到 HTP（不经 scheduler，杜绝静默 fallback）：

- 单算子（ADD/MUL/UNARY/RMS_NORM/SOFT_MAX/GLU/MUL_MAT）+ CPU 基准逐元素对比
- Q8_0@REPACK 三条拷贝路径字节级对比（api set/get、tensor_copy、图内 CPY 节点）
- 补齐 VoxCPM 生产形状的 matmul（K=1024/4096，M=64→4096）——**全部 PASS**

这一步把"kernel 错"从嫌疑清单上基本划掉，把火力集中到图调度与数据搬运。

### 4. 整图逐层对比（baselm_diff）

不做单算子，而是把 **BaseLM prefill+decode 整图**在 CPU 与 HTP 各跑一遍，
逐层对比 KV cache、逐层对比最终输出：

- 前 7 层 KV 逐位一致，输出 cos_sim 0.9997
- → BaseLM 整图在 HTP 上数值正确
- → 坏点在模型图之外（输入侧或调度侧）

### 5. 用中间值 dump 锁定坏点位置

`VOXCPM_DUMP_PREFILL=1` 打印 prefill 中间 tensor 统计（含 data 指针与 buffer 名）：

| 模式 | embed_in（copy 后） | embed_in（compute 后） | 结论 |
|---|---|---|---|
| CPU | 正常 | -80~194（合法 in-place 覆盖） | 基准 |
| full offload | 正常 | **全零**（指针不变、CPU buffer） | **compute 过程作废了输入** |

两阶段 dump（copy 后 vs compute 后）把坏点锁定在"图执行期间输入被清"。

### 6. 图截断二分（PREFILL_CUT）

`VOXCPM_PREFILL_CUT=1|2|3` 把 prefill 图截到不同深度，观察截断点 tensor 落在哪个 buffer：

- base_output 落在 **HTP0-REPACK** buffer 且全零 → **发现根因 A**（激活被分进 repack buffer）

### 7. 最小化复现

`baselm_diff` 本来不经过 VoxCPM 的 reserve 路径却能跑对；给它加上
`reserve_compute_memory()` 调用后**立即复现**（cos_sim→0，且随二进制内存布局时好时坏）：

- **发现根因 B**（reserve+alloc 重复 split，悬空 copy tensor）
- "随内存布局时好时坏"是典型的 **UB（未定义行为）特征**，与根因 B 的悬空指针机制吻合

## 三、证据链汇总

| # | 实验 | 结果 | 结论 |
|---|---|---|---|
| 1 | repack 三条拷贝路径 | api/tensor_copy 字节无损；图内 CPY 裸 memcpy 99.26% 差异 | 跨后端图内 CPY 有坑（但 full offload 不触发） |
| 2 | `GGML_SCHED_DEBUG=2` | MUL_MAT 8816 次 @HTP0，权重 0 条需要拷贝 | MUL_MAT 确实在 HTP、权重原位 |
| 3 | mm_q8 补生产形状 | K=1024/4096、M=64→4096 全 PASS | HTP matmul 大 M 多 tile 正确 |
| 4 | DSP 写→CPU 读一致性 | 两种读回路径一致 | ION cache 一致性无问题 |
| 5 | baselm_diff 逐层 KV | 前 7 层逐位一致，输出 cos_sim 0.9997 | 整图数值正确，坏点在图外 |
| 6 | prefill 中间值 dump | hexagon 模式 embed_in 全零 | 输入 embedding 丢失 |
| 7 | 两阶段 dump | copy 后正常 → compute 后全零 | 图执行作废输入 |
| 8 | PREFILL_CUT 截断 | base_output 落在 REPACK buffer 且全零 | 根因 A：激活进 repack buffer |
| 9 | baselm_diff + reserve | 复现，随内存布局翻转 | 根因 B：重复 split 悬空指针 |

## 四、根因与修复（均在 `src/backend.cpp`，未动 vendored ggml）

### 根因 A：scheduler 的 `bufts[0]` 误传 REPACK buffer type

- 现象：galloc 把所有 HTP 侧激活放进 repack buffer，DSP 写回的 F32 结果读回全零
- 机制：旧版 ggml 的 pass-3 buft 比较逻辑需要这个 workaround；现行 ggml 用
  `ggml_backend_supports_buft()` 匹配权重，REPACK 权重的 MUL_MAT 本就会落 HTP
- 修复：`bufts[0] = ggml_backend_get_default_buffer_type(backend_)`

### 根因 B：`reserve_compute_memory` 对真图调用 `ggml_backend_sched_reserve`

- 现象：输入 embedding 在 compute 后读回全零；输出随二进制布局时好时坏（UB）
- 机制：`split_graph` **永久改写原图 `node->src`** 指向 sched ctx 内的 copy tensor；
  reserve split 一次 + alloc_graph 再 split 一次，第二次看到的 src 已悬空 → 数据链断裂
- 修复：跳过显式 reserve（`ggml_backend_sched_alloc_splits` 首次 compute 会自动
  lazy reserve）；`VOXCPM_FORCE_SCHED_RESERVE=1` 可恢复旧行为做对照

### 排查过程中顺带修掉的坑

| 坑 | 修复 |
|---|---|
| sched hash 表容量 abort（`ggml-impl.h:316`，容量 2053 < 节点+leaf+边界拷贝数） | `scheduler_graph_requirement` 由 `n_nodes*2` 调到 `n_nodes*4` |
| CPU 未排最后的 assert（`ggml-backend.cpp:1640`：最后 backend 必须是 CPU 类型；hexagon 设备自声明 GPU 类型） | 后端顺序固定为 `{hexagon, cpu}` |

## 五、修复后验证

| 指标 | CPU 基线 | Hexagon 修复后 |
|---|---|---|
| pre stop0（position=4） | 13.6256 | **13.611**（Q8 噪声级） |
| no-offload 对照 stop0 | 13.6256 | **13.6256**（逐位一致） |
| decode stop 序列 | 正常收敛 | 正常收敛（不再冻结 7.6923） |
| 音频包络相关系数 | — | 0.96（内容等价） |
| 连续 3 次运行 | — | 完全一致（UB 消除，输出确定） |
| op-test 回归 | — | 与基线一致，无新增 FAIL |

性能现状：CPU decode ~12.5 it/s（RTF 1.958）vs HTP 混排 ~11.7 it/s（RTF 1.999），
**暂慢 ~6%**。开销来源：每步 decode 多张异形图交替触发 sched re-reserve、
微小算子（15×15 级）的 HTP dispatch 开销（5~8 μs/次）、FLASH_ATTN_EXT 留 CPU
导致每层 HTP↔CPU 边界搬运。优化方向：① 注意力上 NPU（KV F16 化）；
② 小张量算子钉回 CPU；③ 按 stage 拆分 scheduler。

## 六、经验教训

1. **先造仪表再动手**：一个稳定的标量指标（stop-logit）贯穿全程，所有实验可量化对比。
2. **对照组先行**：CPU / no-offload / full-offload 三档实验，第一轮就把问题空间砍掉一半。
3. **kernel 与集成解耦**：用同一套二进制做"不经 scheduler 的单算子直测"，
   是排除 kernel 嫌疑最硬的证据；单测必须覆盖**生产形状**（此前 M 只测到 64 差点误判）。
4. **中间值 dump 要带两个相位**（写入后 / 执行后），才能区分"没写进去"和"写进去后被作废"。
5. **图截断（cut graph）是定位坏点的利器**：观察截断点的 tensor 落在哪个 buffer，
   直接暴露了"激活进 repack buffer"这一根因。
6. **时好时坏 = UB 特征**，优先怀疑悬空指针/未定义行为，而不是数值精度。
7. **"上一版结论"要敢于推翻**：本次破案推翻了"v73 HTP matmul 数值错误"的既有判断——
   证据链完整后，旧结论只是新 bug 的表象。
8. **最小化复现是定案标准**：根因 B 的定案来自"原本正确的 baselm_diff 加一行
   reserve 调用即复现"，因果闭合。

## 七、相关文件

| 文件 | 角色 |
|---|---|
| `src/backend.cpp` | 两处修复所在（sched bufts / reserve） |
| `src/weight-store.cpp` | BaseLM 权重 offload 至 REPACK buffer |
| `src/voxcpm.cpp` | `base_backend_`/`lm_backend()` 路由、调试开关 |
| `docs/voxcpm_qcs8550_backend_strategy_zh.md` | 后端部署策略（已按本次结论修订） |
| `~/code/ggml-hexagon-op-test/README.md` | 独立验证工程与完整证据链原始数据 |
| `scripts/run-hexagon.sh` | NPU 模式运行入口 |

## 八、移植复现（voxcpm-ggml-cpu，2026-08-29）

上述方案已从 VoxCPM.cpp 移植到本项目（分支 `hexagon-baselm`，commit ae6ec02…71bcd8e），
全部指标复现通过：

| 指标 | 本项目实测 | 判定 |
|---|---|---|
| HTP stop0（position=4 pre，文本"你好"） | **13.611**（= 隔壁文档值） | ✓ 差 0.0047 < 0.02 |
| CPU 基线（build-hex gcc/armv8.6 `--backend cpu`） | 13.6256（= 隔壁文档值） | ✓ |
| no-offload 对照 vs 同二进制 `--backend cpu` | 16 条 stop-logit **逐位一致** | ✓ sched 管线零影响 |
| 旧 main vs 新代码 CPU 路径（同 clang/armv8.2 + 同 seed） | stop 序列逐位一致，**wav md5 相同** | ✓ 零侵扰 |
| op 分配（GGML_HEXAGON_PROFILE） | 1680× MUL_MAT 全落 HTP0（REPACK 零拷贝），FLASH_ATTN_EXT 0 次 | ✓ |
| 端到端（长文本同 seed） | 音频 14.08s vs 14.32s；对齐包络相关 0.52 > 重采样基线 0.20 | ✓ 内容等价 |
| 性能 | RTF 2.137（HTP）vs 1.944（CPU），暂慢 ~10% | 已知，待优化 |

注意：跨编译配置的 CPU 数值不逐位可比（gcc-generic 13.6157 / gcc-armv8.6
13.6256 / clang-armv8.2 13.645 是同一前向的三种内核实现），对比必须同构建目录。
