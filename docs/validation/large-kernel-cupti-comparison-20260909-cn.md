# 大规模 Kernel 的 TileSight 预测与 CUPTI 对比结果

> 日期：2026-09-09
>
> 代码基线：`62201aad51c7bc5651879e8d7aad7e1d063a7bee`
>
> 精度问题线：绝对相对误差 `10%`
>
> 本轮性质：只测量、复算和归因；没有修改 adapter、TileOps、TileSight、测试或测量工具

## 1. 结论

本轮把原先的 25% 分界线收紧到了 10%。结果不是“小幅超线”，而是暴露出两种性质完全不同的问题：

1. GEMM 和 Attention 的巨大误差首先来自 adapter 的执行结构投影，而不是单凭现有证据就归因于 TileSight 的 H200 吞吐表。已经确认存在 parallel tile 多乘、互斥 stage 分支多乘，以及本应重叠的 producer/consumer 或 periodic pipeline 被串行组合的问题。
2. 正确的大型 Add kernel 没有上述结构错误，模型稳定高估 15%–17%。现有总时间只能把差异缩小到官方 DDR service、`resident_ctas_per_sm=1` 的空间并发假设、以及三个 memory phase 的固定串行组合，不能唯一指定其中一个原因；launch 噪声或 L2 热缓存不是主要候选。

严格按照冻结计划，只有两个 Add case 同时满足正确性、三组稳定 CUPTI session、且不需要尚未完成的软件流水搜索。两项都超过 10%，本轮正式精度通过数为 `0/2`。

GEMM、MHA 和 GQA 仍然保留数值差异并完成归因，但它们的 pipeline projection 不完整，因此是诊断性对比，不计入正式精度分母。两个 Neg case 因 TileOps kernel 本身计算错误而退出精度统计。`16384³` GEMM 还额外存在锁频漂移；另外两组仅通过了前后时钟检查，组内分布仍不稳定，不能称为有效 session。

## 2. 实验条件

- 服务器：183，主机 `hd03-gpu2-0031`；
- GPU：physical index 1，UUID `GPU-3a3112ff-837c-3b87-38d1-cb203d656589`；
- 设备：NVIDIA H200，132 SM，MIG 关闭，ECC 开启；
- 锁频：SM 1500 MHz，显存 3201 MHz，功耗上限 700 W；
- 计时：CUPTI Activity，由 Nsight Systems 采集；没有使用 CUDA event；
- 每个正式 case：3 个独立进程和 CUDA context，每组固定捕获 20 次目标 kernel；
- capture launch 使用地址不重叠的 tensor clone，不显式刷新 L2；这排除了刻意制造的跨 launch 同地址复用，但不宣称物理入口 L2 全冷；
- 正式实测值：三个 session median 的中位数；
- 模型：官方 TileSight `48e4158459bee5df830ae4ab7dda541edaa3dc4d` 的 `H200_SXM.microbench` 数据；编译产物不是模型输入；
- 模型和 CUPTI 都不扣除 device admission。对这些大测例，已观察到的差异远大于固定启动成本。

全部原始模型、正确性和 CUPTI 文件已归档在服务器：

```text
/home/ang.gao/tilesight-large-cupti-20260909/evidence-formal-gpu1-20260909.tar.gz
SHA-256: 0f40c699208771f754357018dd86bae570209741ade3ed2bcaf22b574d12c667
size: 12,943,216 bytes
```

机器可复算摘要见 [JSON](../manifests/large-kernel-cupti-comparison-summary-20260909.json) 和 [CSV](../manifests/large-kernel-cupti-comparison-summary-20260909.csv)。逐 session 的 min、max、p10、p90、mean、median、标准差、补算 MAD、grid、block、寄存器和 shared memory 见 [session statistics](../manifests/large-kernel-cupti-session-statistics-20260909.json)；完整 20 次 duration、设备监控、phase resource 与 cache 明细保存在原始归档中。所有 case 的 worst prediction 都等于 best prediction，因为当前路径只形成一个固定 finite source order，没有得到多个可搜索顺序。

### 2.1 与冻结执行顺序的偏离

冻结计划的 Stage 2 规定 `SEARCH_INCOMPLETE` 不进入正式 CUPTI 候选。实际执行中仍额外采集了 7 个这类 case，用于回答“当前固定顺序数值为什么与执行相差很大”。这是超出正式候选集合的 diagnostic capture，不进入 10% 分母，也不改变冻结 case、阈值或模型。该偏离应被保留为执行记录；后续正式验收不应把 diagnostic capture 计作合格候选。

## 3. 结果总表

表中的误差为 `(预测 - CUPTI) / CUPTI`。正数表示模型比实际慢。`SEARCH_INCOMPLETE` 仍展示诊断误差，但不进入正式 10% 分母。

| Case | TileSight | CUPTI | 相对误差 | 状态 |
|---|---:|---:|---:|---|
| GEMM 8192×8192×8192 | 609.460 ms | 2.419 ms | +25097.3% | SEARCH_INCOMPLETE；诊断上超线 |
| GEMM 16384×16384×16384 | 2448.320 ms | 20.643 ms，两组探索性中位数 | 参考值 +11760.3% | SEARCH_INCOMPLETE + DEVICE_UNSTABLE |
| GEMM 16384×4096×8192 | 613.227 ms | 2.414 ms | +25301.3% | SEARCH_INCOMPLETE；诊断上超线 |
| MHA，S=8192 | 38.649 ms | 0.868 ms | +4352.1% | SEARCH_INCOMPLETE；诊断上超线 |
| MHA，S=16384 | 80.014 ms | 3.356 ms | +2284.3% | SEARCH_INCOMPLETE；诊断上超线 |
| GQA，S=8192，Hkv=4 | 38.649 ms | 0.874 ms | +4320.1% | SEARCH_INCOMPLETE；诊断上超线 |
| GQA，S=16384，Hkv=4 | 80.014 ms | 3.379 ms | +2267.9% | SEARCH_INCOMPLETE；诊断上超线 |
| Neg，2²⁶ elements | 71.988 µs | 39.552 µs | 不计 | CORRECTNESS_UNVERIFIED |
| Neg，2²⁷ elements | 143.687 µs | 77.712 µs | 不计 | CORRECTNESS_UNVERIFIED |
| Add，2²⁶ elements | 112.971 µs | 97.855 µs | +15.45% | COMPARABLE / EXCEED |
| Add，2²⁷ elements | 225.715 µs | 193.199 µs | +16.83% | COMPARABLE / EXCEED |

三组 session 的漂移很小。以 Add 2²⁶ 为例，三个中位数为 97.855、97.888、97.791 µs；其整个测量区间对应的误差仍为 15.41%–15.52%，因此 10% 判定不受采样波动影响。其他有三组有效 session 的数值结论同样不在 10% 边界附近。

## 4. GEMM：已确认的结构投影错误

### 4.1 输出 tile 被计算了两遍

以 8192³ GEMM 为例，输出 phase 已经带有完整 tile 工作量：

```text
domain_shape = [128, 128]
logical_elements = 16,384
output bytes per phase occurrence = 32,768
phase latency = 1.144279 µs
```

adapter 先从 TileSight 官方 cost 接口取得这一 phase 的 service，随后 RegionIR 完整延迟组合器又对它施加两个 `finite_loop(128)`。最终组合为：

```text
1.144279 µs × 128 × 128 = 18,747.873 µs / CTA
```

这个单一条目占该 case 每 CTA 模型时间 19,045.626 µs 的 98.4%，随后又被 32 个 grid wave 放大。Python 源中对应的是：

```python
for i, j in T.Parallel(block_m, block_n):
    c[...] = c_local[i, j]
```

这里的 128×128 是完整 tile 的并行工作域，不是 16,384 次串行 phase。该多乘可以由冻结的 Work、RegionIR 路径和 TileLang Python 源直接证明，证据强度为 `confirmed`。

### 4.2 三个 ring slot 被当成三次都执行

GEMM 的 TMA 和 WGMMA phase 位于 `K-iteration × 3` 的有限循环下。Python 源实际是：

```python
for ki in T.serial(k_iters):
    stage = gi % num_stages
    for s in range(num_stages):
        if stage == s:
            ...
```

`s=0,1,2` 是静态展开后的互斥选择，每个 `ki` 只执行一个分支。当前执行树却把三个分支顺序相加，因此 TMA/WGMMA 工作量额外乘 3。例如一个 128×128×64 WGMMA phase 的官方 service 为 331.534 ns；8192³ 中正确的 K tile 次数是 128，当前 RegionIR 使用了倍率 384。

这也是 `confirmed` 的多乘，不是吞吐定标误差。

### 4.3 producer 与 consumer 没有进入流水调度

该 kernel 的 producer warpgroup 负责 TMA，consumer warpgroup 负责 WGMMA，两者通过 barrier 和三槽 ring buffer 重叠。当前报告却显示：

```text
periodic_projection = not_applicable
source_graph_diagnostic = VNEXT_RESOLVED_SCHEDULE_PARTIAL
```

因此当前完整 latency 走的是 recursive finite RegionIR 的固定 source order，不是 TileSight 的 periodic DAG 搜索。producer 和 consumer 的 service 被顺序组合。这一点解释了为什么即使去掉明显的输出多乘，仍不能把剩余数字称为可靠预测。

### 4.4 跨规模证据

- 8192³ 与 16384×4096×8192 的 FLOP 完全相同，CUPTI 都约 2.42 ms；模型也都约 0.61 s。这排除了矩形 grid 或 tail 是 250 倍误差的主因。
- 8192³ 到 16384³，理论 FLOP 增加 8 倍，两个有效 CUPTI session 的参考时间约增加 8.53 倍；模型只增加约 4.02 倍。原因是错误的输出 phase 随 CTA 数量增长，而不随 K 工作量按正确比例增长。
- 16384³ 在四次尝试中有两次观察到 SM 频率从 1500 MHz 漂移；另外两组虽通过了采集器的前后时钟快照，其各自 `p90-p10` 仍达到中位数的 9.75% 和 8.10%，超过冻结的 5% 稳定性线。因此不选择性保留“看起来较好”的样本组成正式结果。

### 4.5 被当前多乘掩盖的 tensor-capacity 差异

修复结构多乘并不保证 GEMM 自动达到 10%。使用冻结台账中的 `2MNK` 与 TileSight 官方 `arch.fp16_tensor_flops=927.754 TFLOP/s` 做独立下界检查：8192³ 的纯 tensor 下界约为 1.185 ms，而 CUPTI 为 2.419 ms；实际只达到官方整机 tensor capacity 的约 49%。等 FLOP 的矩形 case 也约为 49%，16384³ 的两组参考数据约为 46%。

TileLang Python 源明确写有一个 producer warpgroup 和一个 consumer warpgroup，且每 CTA 只有 consumer 执行 WGMMA；这与“整机峰值不能直接代表该 CTA 布局的可达吞吐”相容。但本轮没有硬件 counter，不能把剩余约 2 倍唯一归因于 WGMMA issue、occupancy、barrier stall 或其他实现细节，证据强度为 `strongly_supported`。当前 250 倍的结构性高估恰好掩盖了这一方向相反的潜在低估，后续不能只删除倍率便宣布问题解决。

## 5. MHA/GQA：parallel 多乘与 periodic DAG 缺失

四个 Attention case 都成功从 Python/TIR 建树，也都由官方 TileSight cost 生成了正数。但它们没有完成本轮真正需要的软件流水分析：

```text
periodic_projection = unsupported
reason = pipeline buffer has multiple periodic endpoints
```

当前路径将 periodic region 按固定 source order 处理，而不是提交给 TileSight 的 DAG scheduler。

同时存在与 GEMM epilogue 相同的多乘。多个 phase 已经声明 `domain_shape=[64,64]`、完整 4096 元素和 8192 bytes 的 tile workload，却又位于两个 `finite_loop(64)` 下。主要条目包括：

```text
286.070 ns × 4096 = 1,171.742 µs / CTA
 94.176 ns × 4096 =   385.744 µs / CTA
 94.176 ns × 4096 =   385.744 µs / CTA
 94.176 ns × 4096 =   385.744 µs / CTA
```

S=8192 时，这些常数型重复项把每 CTA 模型时间推到 2.416 ms，再乘 16 waves 得到 38.649 ms。它们也压过了随序列长度增长的真实 QK、softmax 和 PV 成本，导致尺度趋势错误：

| 对照 | CUPTI 增长 | 模型增长 |
|---|---:|---:|
| MHA：S 8192 → 16384 | 3.87× | 2.07× |
| GQA：S 8192 → 16384 | 3.86× | 2.07× |

MHA 与 GQA 在相同 S 下的实测差异不足 1%，所以当前官方路径给二者相同预测并不是这些 case 巨大误差的主要来源。主要问题仍是 Work 与 RegionIR 的倍率所有权，以及 periodic DAG 没有建立。

同样，机械地去掉所有 64×64 倍率也不是最终答案：S=8192 的所有唯一 phase timing 直接串行相加约为 22.36 µs，乘 16 waves 约为 0.358 ms，反而低于 0.868 ms 的 CUPTI。后续必须区分并行 tile axes、KV 串行迭代和已经投进 Work 的倍率，再让 TileSight 对保留下来的真实周期依赖求 II；不能用统一“删循环”规则修正。

## 6. 大型 Add：结构正确后的 15%–17% cost 差异

Add 是本轮最干净的对照：两项正确性精确通过，三组 CUPTI 稳定，模型结构也可以逐项复算：

```text
每 CTA：read A 2048 B + read B 2048 B + write C 2048 B
每个 memory phase：71.517 ns
每 CTA 总模型时间：227.306 ns
grid：65,536 / 131,072 CTAs
resident_ctas_per_sm：1
```

模型对三路访问都预测 `ddr_miss_rate=1`、`l1_5_hit_rate=0`，与远大于 L2 且跨 launch 地址不重叠的 streaming 测例一致。因此这里没有证据表明 15%–17% 来自错误的 cache hit。

按总逻辑流量除以时间计算：

| N | CUPTI 有效带宽 | 模型等效带宽 |
|---:|---:|---:|
| 2²⁶ | 4.115 TB/s | 3.564 TB/s |
| 2²⁷ | 4.168 TB/s | 3.568 TB/s |

两种规模给出一致结论：当前提交给完整延迟组合器的访存 Timing 与空间策略，对这个 TileLang 合并访存 kernel 总体偏保守。候选原因至少包括官方 H200 DDR service、`resident_ctas_per_sm=1` 没有表达实际并发、以及 read A/read B/write C 三个 phase 的固定串行组合。没有 NCU counter 或独立的空间敏感对照时，三者不能进一步唯一分解；“联合差异存在”的证据强度为 `strongly_supported`，单项根因仍是 `hypothesis`。但无论是哪一种，10% gate 已经明确失败。

## 7. Neg：不是模型精度样本

两个 Neg case 的输出都没有通过冻结的 PyTorch 精确比较：最大绝对误差 5.6875，平均绝对误差约 0.399。原因已定位到 TileOps 的 builder 生命周期：

1. `UnaryKernel.__init__` 在 `init_config(config)` 之前调用 `_build_kernel()`；
2. `_make_unary_regcopy` 的 closure 因此用默认 `num_per_thread=8` 固化 `block_size=2048`；
3. 随后 JIT loop 接收用户配置 `num_per_thread=4`，每个 CTA 只写 1024 个元素；
4. grid 仍按 2048 元素/CTA 生成。

CUPTI 也直接证实 N=2²⁶ 的实际 grid 是 32,768，而冻结台账按配置预计 65,536。结果是一半输出未初始化。这个问题属于被测 TileOps kernel，不属于 adapter 或 TileSight；本轮按约定只记录，不修复，也不拿错误 kernel 的时间评价模型。

## 8. 10% 线下的差异清单

| 优先级 | 差异 | 证据 | 影响范围 |
|---|---|---|---|
| P0 | Work 已含完整并行 tile，RegionIR 又重复 parallel axes | confirmed | GEMM epilogue、MHA/GQA 多个 pointwise/transfer phase |
| P0 | 互斥 stage selector 被按三个分支全部执行 | confirmed | 手写三槽 GEMM producer/consumer |
| P0 | 软件流水没有形成可提交 TileSight 的 periodic DAG | confirmed | GEMM、MHA、GQA |
| P1 | producer/consumer 被固定 source order 串行组合 | confirmed | 手写 warp-specialized GEMM；Attention 也缺少相应 schedule |
| P1 | 访存 service、空间并发与三 phase 串行组合的联合结果偏保守 15%–17% | strongly_supported；单项原因仍是假设 | 大型 coalesced elementwise |
| P1 | 官方整机 tensor capacity 高于该 GEMM 实现观察到的有效吞吐约 2 倍 | strongly_supported | 三个大型 GEMM；当前被结构多乘掩盖 |
| P1 | 16384³ 持续负载下发生锁频漂移 | confirmed | 该 case 的正式可比性 |
| 被测对象问题 | Unary closure 与 JIT specialization 的 npt 不一致 | confirmed | 两个 Neg case |

这些问题不是互相替代的解释。前四项必须先修复，才能用 GEMM/Attention 的剩余误差评价 TileSight cost 数据本身；Add 已经能够独立检验访存 cost，说明 10% 线还能发现原先 25% 会放过的系统性偏差。

## 9. 本轮没有做什么

- 没有用 CUPTI 数值拟合或回填模型；
- 没有修改 Work、RegionIR、periodic projection、cost 或 occupancy；
- 没有修复 Neg kernel；
- 没有为了凑齐三组数据而接受 16384³ 的漂移 session；
- 没有使用 NCU counter，也没有把 cache 或真实 overlap 的假设写成已证实事实；
- 没有把诊断性的 GEMM/Attention 数字伪装成通过正式精度合同的结果。

下一轮应基于本报告单独形成系统修改设计；本报告本身不包含 hotfix。
