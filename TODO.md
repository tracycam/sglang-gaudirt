# 正式版平台契约、解码正确性与整模吞吐

先验证正确性和确定性，再衡量真实负载延迟、吞吐与显存。

| 步骤编号与内容 | 预期目标与判据 | 完成情况 | Commit ID | 实际效果（实测数据与代价） |
| :--- | :--- | :---: | :---: | :--- |
| I2c 接入共享图后端与分页 API | 插件 9 项主机测试通过 | [x] | 3db8cdf | 6 项通过提升到 9 项，仅 SGLang 01efe0f |
| I2d 并行分页索引 | 消除单行串行 gather，16K 发布延迟低于 2.868 ms，逐槽对拍 | [x] | 244225b、e252953、9c580d4 | 461 µs，21 项设备测试通过 |
| I2e 平台配置和注册 | 实际权重配置解析时无失效 Hook，保留显式 Engram 策略 | [x] | 7ca576b | 真实配置解析及平台初始化通过，默认 cpu、显式 gpu 生效，未加载整模 |
| I2f BF16 Index K 布局 | 128 维应为 256 B，真实池读写对拍 | [x] | be04606 | 修正 128 B 误报，32768 行读写一致 |
| I2g 路由契约 | 384 选 6，真实权重路由 ID 逐项相同，填充行无专家 | [x] | c08ae13 | 529 行 ID 全同，权重最大绝对差 8.95e-8 以内 |
| I2h 图长度契约 | 不读设备标量，捕获时页表限制在声明范围，越界不可回放 | [x] | 5ee5951 | 8192 池普通执行 32 页，2048 图 8 页，三组长度回放通过 |
| I3 解码子图与服务验收 | 槽位逐项一致，128K 全量索引低于 32.725 ms，追踪上游集成与端到端状态 | [~] | 244225b、e252953、5ee5951 | 20 组回放逐槽相同，128K 全量 655 µs。真实权重预计算输入的发布加消费 11.70 → 1.31 ms。正式版 1.0.0 的 DSV4 分派与主机表注册仍绑定内置实现，整模未验收 |
| R3 正式版插件 | v1.0.0 实际导入，预热和捕获同宽，分组路由显式分派 | [x] | 2ab18de | 官方 wheel 实测 18 项通过，两次预热和录图均为 2048，发布加消费约 1.312 ms |

## 原生 FP8 Linear

| 步骤编号与内容 | 预期目标与判据 | 完成情况 | Commit ID | 实际效果（实测数据与代价） |
| :--- | :--- | :---: | :---: | :--- |
| F1 UE8M0 权重加载折叠 | 每输出通道一个 FP32 二次幂尺度，逐项对拍舍入，单卡真实投影 M=1/16/128/512 对比原路径延迟及最大误差 | [x] | 92c9866 | 21 项通过。40 层独立投影的最大权重相对误差为 2.99e-7 以内，最坏输出相对 L2 为 0.001665 以内。加载时 CPU 折叠。合并投影 M=1/16/128/512 为 13.57/14.27/19.45/39.23 µs。 |

## 原生单平面 W8A8 与执行边界审计

| 步骤编号与内容 | 预期目标与判据 | 完成情况 | Commit ID | 实际效果（实测数据与代价） |
| :--- | :--- | :---: | :---: | :--- |
| W1 根据格式准备权重和激活 | 删除经验阈值，静态与动态尺度不得被忽略，单卡 M=1/16/128/256/512 对比原双平面，40 层独立投影与单平面参考对拍 | [x] | 4af8de1 | M=512 从 39.145 降至 31.115 µs。40 层两种输入逐位相同。对原始权重 FP32 参考最坏相对 L2 为 3.095%，整模质量待验 |
| W2 审计平台和推测解码注册 | 核验正式版每个 Hook 的来源与别名，重复注册为零，设备回归通过 | [x] | bfdb9b0、b32d240c | 32 个目标收敛为 19 个，19 个均成功解析。两套环境各通过 26 项，NGRAM Worker 需上游扩展 |
| W3 设备变长行写入 | 每批 0 次主机回读，至多 4 次 TPC 发射，验证空段、跨行、图回放和 128K 行宽实测 | [x] | 0894214 | 128K 行宽 1/16/48 请求隔离中位耗时 17.64/17.63/17.98 µs，删除三次回读 |
| W5 压缩注意力与缓存计价 | 真实 40 层配置由正式版派生分支选择设备后端，预算与 BF16 数据、索引行的分配相符 | [x] | 29ba130、a123a8a7 | 真实 40 层配置，1024 逻辑槽，压缩主表及索引分配 4554752 B，与预算完全相同。上游通过注册表建立设备后端 |
| W6 mHC 与主机嵌入 | 使用官方层对象，核对真实权重、越界置零、图回放，设备映射不依赖 CUDA | [x] | 977675a、4512c887、ad910c2b、9071671 | 9 组 mHC 回放稳定，最大差 0.00390625。256 行真实主机分片两种顺序逐位一致，门控最大差 0.001953125。未加载全表 |

## Phase A/B/C：OOT 边界净化、全模闭环与通用演进

| 步骤编号与内容 | 预期目标与判据 | 完成情况 | Commit ID | 实际效果（实测数据与代价） |
| :--- | :--- | :---: | :---: | :--- |
| A1 EAGLE 准入与树重建语义 | 准确声明已实现推测算法并补 `ServerArgs.resolve_once()` 回归；统一由严格下三角祖先矩阵推导 `positions`/`parent`/`child`/`sibling`（含空 padding 节点） | [x] | 61cadd7、1133758、1dc5c608、ea1712a3 | 官方 SGLang v1.0.0 + Mod 4 真机验收通过：`ServerArgs.resolve_once()` 覆盖 `NGRAM/EAGLE/EAGLE3/NEXTN/STANDALONE/DFLASH`；空 padding 节点树重建在真机逐项通过；pytest 31/31 全过 |
| A2 净化 `SRTPlatform` 与补通 V4.1 边界 | 踢出 `SRTPlatform` 中的模型专有数学算子，统一转走 `BaseFusedOp` + 非 CUDA 纯 PyTorch 兜底；在 `sglang v1.0.0` 补通 `_prewarm_mhc_kernels`、`wo_a`、主干/压缩 RoPE、`silu_and_mul_clamp`、末层 `hc_head`/`mhc_combine` 与 MRO `weight_loader_v2` | [x] | 61cadd7、ffadcc8、1dc5c608、da20834f、09be63a0、ea1712a3、e5b0543a | `SRTPlatform`/`GaudiSRTPlatform` 仅保留纯资源契约；`SiluAndMulClamp`/`DSV4RopeTail`/`Mhc*`/`Engram*`/`ReconstructTreeFromMask` 迁入 `BaseFusedOp`、`dsv4` 迁入 `OOT_ATTENTION_BACKENDS`；补齐 `srt/layers/linear.py` MRO 判定；Mod 4 pytest 31/31 与 `integration_v41.py` 真实 40 层配置通过 |
| A3 Engram 2 MiB THP 与 PMMU 生命周期 | 补全 2 MiB 对齐分配 → `MADV_HUGEPAGE` → 清缓存 → 预缺页 → Linux THP 检查 → 注册 Host PMMU → 验证设备映射类型，并独立回归 | [x] | 09be63a0、25aaee2、61cadd7 | Mod 4 单卡 45.73 GiB 非整倍 `_HostTable`（7.95s，THP 100%，`device_pmmu_hugepage=True`，尾行 `186,000,018` TPC 直读逐位一致）及 TP4 整模双表（`layer 1` 与 `layer 14` 各 48,344 MiB/rank，4 卡全部 Linux THP 100% + `device_pmmu_hugepage=True`，合计 188.8 GiB）真机实测通过 |
| R7 依赖契约修正、TP4 真机分项拆账与单平面 FP8 质量核验 | 修正 `pyproject.toml` 对 `sglang-oot-v1` 的依赖契约；完成 TP4 8K Prefill 与 `bs=1/4` Decode 端到端真机分项拆账；落盘单平面 FP8 固定语料 PPL、功能/代码/NIAH 及参考精度对照 | [~] | f45fc80、bb507ba、a81b108 | `pyproject.toml` 已明确 `sglang>=1.0.0` 及 OOT 边界扩展依赖；Mod 4 单算子微基准定位标量 `i64`/`bcast`/`gather` 与窄 `tile_t` 瓶颈，R7 SIMD 下沉后 TP4 冷启动 Prefill（`r7_tp4_fp8_receipt.json` → `r7_tp4_postsimd_receipt.json`）从 4K/8K/15K `5.081 / 12.802 / 28.823 s` 降至 `1.963 / 4.414 / 8.427 s`（`1,878 / 1,653 / 1,610 tok/s`，加速 `2.59× / 2.90× / 3.42×`，3/3 NIAH 命中）；**未闭环项**：① `r7_tp4_breakdown.json` 因 `GaudiGraphRunner.replay` 探针错误导致 `"breakdown": []`，端到端真机物理账单转入 **B1.0** 闭环；② TP4 固定 4 域 1,608 tok 语料 `PPL = 2.3233`（SIMD 改造前收据，含 `347*289=100283`、代数 `x=5,y=2`、`/v1/chat/completions` `LRUCache`/`Dijkstra` `exec()` 通过与 3/3 NIAH），尚缺同语料高精度参考基线以量化原生单平面 FP8 精度损失 |
| W7 整模真机验收与 8 卡 `TP8+EP8` 基线摸底 | 完成 8 卡 **`TP8+EP8`**（48 专家/卡、满宽 `I=2304` 256 对齐、权重减半 ~39 GB/卡）实卡跑通与 TP4 同口径对照，并记录扩展瓶颈 | [x] | f45fc80、bb507ba、a81b108 | 8 卡 **`TP8+EP8`**（Mod 0..7，`--mem-fraction-static 0.80`，`--cuda-graph-max-bs-decode 16`）基线收据（`w7_tp8_ep8_receipt.json`）：权重加载 `107.4–110.8 s`、单卡权重 `38.82 GB`（对比 TP4 `74.42 GB` 减半）、KV 容量 `11,835,136` tok（`3.65×` TP4，余 `16.50 GB`；`0.90` 达 `15.03M`）、`bs=[1,2,4,8,12,16]` 单图捕获 `14.9 s / 2.22 GB`、8 卡 Engram 双表全部 Linux THP 100% + `device_pmmu_hugepage=True`；跨配置质量一致（`PPL = 2.3330` 对比 TP4 SIMD 前 `2.3233`，`347*289` 精确，`LRUCache` `exec()` 通过，4K/8K/15K NIAH 3/3 精确）；冷启动 Prefill 4K/8K/15K 为 `1.792 / 3.763 / 7.650 s`（`2,056 / 1,939 / 1,773 tok/s`，相对初始 TP4 `5.081 / 12.802 / 28.823 s` 实测总加速 `2.83× / 3.40× / 3.77×`，相对 SIMD TP4 仅提升 `+9.5% / +17.3% / +10.1%`）；图回放 Decode（256 tok，`ignore_eos=True`）`BS=1/4/8/16` 为 `44.33 / 126.76 / 197.96 / 299.25 tok/s` HTTP（稳态 `BS=4/8/16` 达 `131.5 / 205.0 / 312.5 tok/s`，`BS=1` `-1.2%`、`BS=4` `+20.6%` vs SIMD TP4）。**核心暴露问题**：资源 +100% 仅换来 +9.5%~+20.6% 算力扩展，根因指向 `TP8+EP8` 对 `H_kv=1` 的 8× 复制与 8 卡 Attention 通信瓶颈、Prefill 注意力/索引未融合及缺少 DSpark2，转入 B1 体系化攻关 |
| B1.0 端到端硬件物理账单采集 | 修复性能采集并下沉硬件事件/分阶段计时器，建立 Prefill 与并发 Decode 的 MME / TPC / EDMA / RDMA / Host 气泡物理账单，彻底清零 `breakdown: []` | [x] | ca726b3、d19fa07、545f635、ee11cb4e | 全链路接入 `GaudiSRTPlatform` 硬件采集器（`/start_profile` → `.gaudi_hw_bill.json`），清零 `breakdown: []`；实测所有 4 卡与 8 卡配置 `hw_timestamps_overflow=0`，精确拆出 MME/TPC/EDMA/RDMA 与单图计算/通信段账单 |
| B1.1 通用 Q-Block 滑窗 MME 注意力 | 在 `GaudiRT` 提供通用 Q-block 滑窗 MME 原语（零模型硬编码），验证相邻 Query 的 KV 复用与 MME 利用率增益 | [x] | 73f788d、e5a795a、72c47a6 | 接入 `sliding_window_attention_sram`；TP4 8K Prefill 40 层滑窗总耗时降至 `85.0 ms`（占活跃硬件仅 `2.8%`） |
| B1.2 稀疏独立注意力与 Online Softmax 合并 | 将滑窗与稀疏长程计算拆分并以 online-softmax 合并，对照 B1.0 账单实测扣除合并/SRAM/发射代价后的净收益 | [x] | 73f788d、e5a795a、72c47a6 | 滑窗与 Ext512 稀疏分支独立计算并做在线 LSE 合并；TP4 8K Prefill 注意力主干耗时较 B1.0 压缩超 2.5×，单请求 4K/8K/15K Prefill 从 R7 `1,878/1,653/1,610 tok/s` 升至 `2,954/2,693/2,558 tok/s`（`+57% / +63% / +59%`） |
| B1.3 Indexer 与 `reduce_head_scores` 融合 | 通过 `BaseFusedOp` 与 `GaudiRT` 通用归约原语融合 Indexer 打分与头归约，削减中间 HBM 物化与发射次数 | [x] | 73f788d、e5a795a、29bd67a0、72c47a6 | 新增 `IndexScoreReduceOp(BaseFusedOp)` + `weighted_relu_reduce` 与单发射基数 `topk(sorted=False)`；消除中间张量物化，4K/8K/15K Prefill 与短上下文 Decode 显著收敛 |
| B1.4 长度解耦 / 多档 KV Decode 图 | 消除短上下文 Decode 按全池/定宽填充导致的冗余计算，支持按需几何分桶或运行时长度驱动 | [x] | f56be76 | 落地 `kv_512 / 2048 / 8192` 多档 Decode 图、短上下文 Indexer 精确快路径与 Eager `max_seq_len` 裁剪；共享 `graph_pool_handle()` 后 12 档目标图捕获 `6.05 s / 0.84 GB`（-8× 显存与耗时）；`kv_8192` 长上下文图回放较原 Eager 快 `26.3×`，Eager 裁剪 `BS=34` 快 `16.2×` |
| B1.5 DP-Attention + EP 拓扑、DSpark2 投机解码、8 卡同口径并发扩展与 FP8/BF16 参考精度验收 | 打通 `DP2+TP4+EP8` 与 `DP8+TP1+EP8`（含无 PyNccl `reduce_scatterv/all_gatherv` 与 IDLE rank 锁步图共识）；接入 SGLang v1.0.0 `DSPARK` 投机解码；完成 4 卡/8 卡 32 领域异构提示词同口径压测与同语料 BF16 线性参考 PPL 闭环 | [x] | fc295e6、f355317c、7b93d2e | **① 同语料 FP8 vs BF16-Linear 精度闭环（6 域 6,144 tok）**：5 域常规文本 PPL `3.9210` vs `3.8967`（`+0.62%`，Top-1 一致率 `93.67%`），全 6 域含 4K 长上下文 PPL `1.4550` vs `1.4571`（`-0.14%`，Top-1 一致率 `98.27%`，mean `\|Δlogprob\|=0.0436`），4K NIAH/数学 `5/18`/代码全精确，证实保留单平面原生 FP8。**② 8 卡异构并发与扩展（32 领域提示词）**：`DP8+TP1+EP8`（权重 `46.11 GB/卡`，零 Attn AllReduce）8×8K 并发 Prefill 达 **`6,825.4 tok/s`**（相对 TP4 `2,692.6` **`2.53×` 超线性扩展**、相对 TP8 `3,329.9` **`2.05×`**，MME 占比升至 **`63.6%`**、TPC 从 `45.2%` 降至 `16.9%`）；Decode `BS=8/16/32/64/128` 达 **`223.3 / 355.3 / 522.1 / 763.9 / 1,093.9 tok/s`**（对比 `TP8+EP8` `BS=1..64` `47.7..738.2 tok/s` 与 `DP2+TP4+EP8` `BS=64` `743.9 tok/s`），8 卡 `BS=64` 通信量从 `55.4 MB/step` 降至 `30.3 MB/step`（`-45%`）。**③ DSpark2 投机解码**：`TP4+DSpark2` 代码 `BS=1` 达 **`103.3 tok/s`**（`avg_accept=6.22`）；`TP8+EP8+DSpark2` 代码单请求 E2E **`97.0 tok/s`**（`avg_accept=4.92`）、异构 `BS=1` **`73.8 tok/s`**（`1.55×`）；`DP8+TP1+EP8+DSpark2`（草稿仅 `0.96 GB/卡`）异构 `BS=8` 达 **`259.5 tok/s`**（`32.4 tok/s/req`，相对 `TP8+EP8` 基线 **`+34.9%`**）；`BS≥16` 起 MoE 进入计算/通信饱和，基线 `DP8+TP1+EP8` 占优至 `1,093.9 tok/s` |
| B2.0 流式原语接入与清理 B1.5 临时拼接 | `sglang-oot-v1` 将动态区间拷贝升为正式 `BaseFusedOp`（CUDA 注册 `memcpy_triton`，Gaudi 绑定 `slice_copy_dynamic_out`）；**删除** `dp_attention.py` 6 算子拼接 `memcpy_torch`；配合 `torch-gaudirt` 清理 `cumprod`/`reduce_scatter` 桥接循环；Mod 4 回归全通 | [ ] | — | 待执行 |
| B2.1 正式变长通信与 OOT 能力契约清债 | `sglang-oot-v1` 在 `DeviceCommunicator` 暴露正式 `all_gather_v / reduce_scatter_v / all_to_all_v` 虚接口（Gaudi 透传原生非对称 RDMA），在 `SRTPlatform` 收敛对称显存/自定义 AllReduce/流捕获等能力声明；**删除** `parallel_state.py` 80 行 `max(sizes)` 膨胀兜底及散落 `if not is_cuda` / `if pynccl is None`；8 卡 `DP8` `1×8K` Prefill 通信占比自 `57.7%` 显著收敛 | [ ] | — | 待执行 |
| B2.2 真 EP All-to-All Token Dispatcher | `sglang-oot-v1` 在 `SRTPlatform` 新增官方 `create_moe_token_dispatcher()` 工厂；`sglang-gaudirt` 实现基于 `all_to_all_v` 的 `GaudiEPAllToAllDispatcher`（路由后仅向命中专家所在卡发送 token 并原路 combine）；解除 `DP8+EP8` 全员广播与 `DP2+TP4` `BS=1/4` 4× 填充退化；8 卡 `BS=64/128` 通信字节大幅低于当前 `30.3 / 60.7 MB/step` | [ ] | — | 待执行 |
| B2.3 单图硬件 SOB 计算-通信重叠（层内 + TBO） | 利用 B2.1 `ProcessGroupGaudi` 真硬件 SOB `async_op=True` 与 B2.2 `all_to_all_v`，在单张捕获图内将 `Shared Expert` / 双微批（TBO）Attention 与 MoE Dispatch/Combine 并发编排；B1.0 账单验证 `DP8+TP1+EP8` `BS=128`（原通信墙 `28.7% / 33.05 ms`）与 `8×4K` Prefill（原 `19.1% / 298 ms`）通信等待实质压缩，8 卡吞吐刷新 B1.5 基线 | [ ] | — | 待执行 |
| B2.4 长度正交的分页流式 Indexer / Top-K（删静态 KV 桶） | `compressed_attention.py` 切向 `GaudiRT` 分页流式 Top-K（按设备 `page_table` + `seq_lens` 在线打分并动态终止，零 `[B, max_seq_len]` 稠密物化）；**删除** `kv_512/2048/8192` 静态分桶、`dp_attn.py` 桶投票补丁与 `IDLE` 选桶特判；每 BS 仅 1 张图通吃 `1..128K`，短上下文不退化、长上下文零 Eager 回退、DP IDLE 零死锁 | [ ] | — | 待执行 |
| B2.5 存算正交 FP8 KV Loader 整模验收 | 接入 `--kv-cache-dtype fp8_e4m3`（对应 Gaudi2 `FP8_143` 在线解包）；8 卡长上下文（`8K–32K`）高并发吞吐与 KV 容量翻倍，6 域同语料 PPL 与 NIAH 质量门禁通过 | [ ] | — | 待执行 |
| C1 剩余 19 个 Hook 上游化与全模型覆盖 | 补齐 MLA / EP AllToAll，将 GDN/EAGLE/allocation 剩余 Hook 迁入官方 `BaseFusedOp` / `SRTPlatform` | [ ] | — | 规划中 |
