# GQA：已验证的周期路径与单 stage 串行路径对照

日期：2026-09-10。只读排查；未修改 kernel、解析器、成本参数或调度代码，未重测 CUPTI。

## 1. 不是普通 Attention 准、GQA 不准

此前变量表修复后的 8K/16K MHA 和 GQA 都较准。它们均使用 TileOps
`tileops.kernels.attention.gqa_dense_prefill.GQAPrefillDenseFwdKernel`。

| 测例 | Hq/Hkv | stages | 模型 / µs | 冻结 CUPTI / µs | 误差 |
| --- | --- | ---: | ---: | ---: | ---: |
| 之前 MHA 8K | 16/16 | 2 | 851.598756 | 868.106000 | -1.9015% |
| 之前 GQA 8K | 16/4 | 2 | 851.598756 | 874.394000 | -2.6070% |
| 当前 GQA 8K，af789b3a82ecc22f | 8/4 | 1 | 563.404612 | 407.405000 | +38.2910% |

共同参数：B=1、S=8192、D=64、FP16、非 causal、tile=64×64、threads=128。
此前与当前头数、流水配置不同，不能直接将完整时间相除判断算法性能。

## 2. 已确认的组合区别

从实际保存的 phase timing 核对：两组 GQA 各有 17 个非零阶段，按 latency 排序后，
全部 Python 浮点值完全相等，最大绝对差为 0。该检查只证明耗时多重集相等，
不是完整图、访问路径或成本证据相等的证明。

主要阶段每次模型时间：K load=94.175681 ns，V load=94.175681 ns，
QK=88.200151 ns，PV=82.883580 ns，矩阵 exp2 阶段=146.761976 ns。

| 时间组合 | 之前 stages=2 | 当前 stages=1 |
| --- | --- | --- |
| 周期结果 | II=410.617575 ns | not_applicable，无 II |
| 完整区域边界策略 | finite_witness | source_program_order_serial |
| 每 CTA 的 KV 轮数 | 128 | 128 |
| 每输出工作块时间 | 53.224922 µs | 70.425576 µs |
| wave 数 | 16 | 8 |

当前一轮有限循环的各阶段 latency 串行和是 545.300683 ns。
乘 128 并计入循环前后阶段得到 70.425576 µs，再乘 8 波得到 563.404612 µs。
它不是该 kernel 的周期最短 II 搜索结果。

## 3. 代码中的原因链

1. `semantic_extractor.py`：仅当 `num_stages > 1` 时设置 `loop_kind=pipelined`。
   当前 TIR 明确为 `T.serial(128, annotations={"num_stages": 1})`，因此记录为 finite。
2. `periodic_projector.py`：默认只选择 pipelined/persistent 或显式 hint 指定的循环。
   当前循环没有周期请求。
3. `backends/tilesight_h200/native.py`：当前 finite 区域进入源码顺序串行组合，
   输出 `ii_mode=not_applicable`、`boundary_policy=source_program_order_serial`。

因此，优先问题是：**将“只有一个软件流水 stage”解释为“不进行依赖驱动的重叠分析”是否过强。**
单 stage 限制缓冲区复用和跨轮预取，但不能单凭该数字证明所有独立资源必须完全串行。
必须根据已捕获的 buffer 读写、依赖与生命周期验证合法重叠，不能直接将 stages 改成 2。

## 4. 量级检查，不是新预测

仅将之前每工作块 53.224922 µs 乘当前 8 波，得到 425.799378 µs，
相对当前 CUPTI 是 +4.5150%。这说明时间组合差异的量级值得优先检查。

但这不是给当前 kernel 重新求解后的结果：stages、头数及允许的缓冲区复用不同，
不能将这个数字发布为正式预测，也不能宣布已经解释或解决全部 +38.29% 误差。

## 5. 下一步验证

- 按操作来源对应两份图，核对工作量、资源时间和访问上下文，而不仅是排序后的耗时。
- 区分真实数据依赖、同 buffer 复用约束与仅由源码顺序形成的串行限制。
- 验证在保持单 stage 约束下，有限区域能否由官方 DAG 分析合法重叠。
- 若确认需要修改，形成通用有限区域组合方案；不增加 Attention/GQA 类型路由，
  不修改官方 H200 成本表，不回退已有 GEMM 与 stages=2 Attention/GQA 结果。

## 6. 证据

- 之前结果：[变量表验证](semantic-variable-table-20260909-cn.md)、
  [原始汇总 JSON](../manifests/large-kernel-variable-table-cupti-20260909.json)。
- 当前结果：[误差复查](source-error-followup-20260910-cn.md)、
  [捕获归档](../manifests/source-error-followup-20260910.tar.gz)。
- 当前原始 TIR：`artifacts/workload-values-20260910/final-v2/af789b3a82ecc22f/observation.tir.txt`。
- 当前阶段说明：`artifacts/workload-values-20260910/error-analysis-final/af789b3a82ecc22f.json`。
- 最近 atomic 修复的最终回放也确认该 GQA 的完整 periodic/native payload 不变，
  见 [atomic 验证](atomic-execution-count-20260910-cn.md)。

测量来自 183 H200 的既有冻结 CUPTI。未引入 CUDA、PTX、SASS 或二进制作为分析信息源。

## 7. Extern、线程分工与同步检查

进一步核对同一测例的固定 TileOps Python 源码、原始 TIR 和最终 semantic bundle：

- 没有 `call_extern`。记录的调用是 copy、fill、gemm、reduce、exp2、if_then_else、log2、infinity。
- 没有源代码显式 warp specialization。block=128 threads，未见 producer/consumer 分支；
  `infer_warp_specialized_partitions()` 返回空，resolved graph 只有 `actor:generic`。
  这是 source-level 结论，不是对未检查的生成机器代码作断言。
- Q/K/V copy 均显式 `disable_tma=True`，不能套用之前 TMA producer/consumer 的同步结构。
- Python 原文使用 `T.Pipelined(..., num_stages=num_stages)`，本例传 1；高层 TIR 为带
  `num_stages=1` 注解的 serial 循环。不能说原 Python 没有使用 Pipelined。
- 原始高层 TIR 没有显式 barrier/wait/sync。规范化后的 semantic controls 为空，
  不能将它解释为真实执行无需同步：tile primitive lowering 引入的同步没有被观测。

已捕获 49 条依赖：29 RAW、9 WAR、11 WAW；Q/K/V shared buffer 的生产/消费关联存在，
但三个 `ResolvedPipelineBuffer.capacity` 均为 None。
当前 7 条 semantic carry 所属轴是内层 i/j，不是外层 128 轮的 k_idx；
不能仅凭“有7条carry”宣称已经正确表达跨 KV 迭代的状态和 buffer 复用限制。
外层 k_idx 的记录为 `loop_kind=finite, pipeline_stages=None`。

因此，“显式 barrier 没有漏抓”和“依赖 DAG 已足够表达所有同步约束”是两件事。
当前完整时间使用串行区域，仍由顺序限制执行；将其改成重叠 DAG 之前，必须单独核对：

1. K/V 写入完成后 QK/PV 才能读取；
2. 单份 K/V shared buffer 在被读完前不得被下一轮覆盖；
3. running max、logsum 和 acc_o 的跨 KV 轮依赖归属外层循环；
4. tile primitive 内部完成语义与 phase completion 的约定，不逐条复刻底层 barrier 指令。

此检查没有发现“显式 barrier 被收取过多时间”的证据，也没有证明当前同步图已经完备。
上述是有限区域重叠方案的前置核对项，不能通过直接将 stages 改为 2 跳过。
