# 上下文循环执行设计独立审阅

2026-09-20；初审对象为 `contextual-loop-execution-20260920-cn.md` v0.2，复核 v0.3，源码基线 `9065a32`。仅审文档和现有源码，未修改产品，也未运行性能测试。

结论：**v0.3 的 A（递归上下文执行分析）通过设计审阅，本次批准实施 A。** 两处初审接入问题均已闭合；不需要增加另一套解释器或扩大调度范围。§7 新证据另有 named-barrier 到达数不完整及同步事件环，尚未裁决属于源协议还是建模语义；**B/C 保持未完成，须先独立核清此同步阻断，再继续实施。** A 的次数核实成功不等于正式 latency 成功，不得通过删规则、改成功预期或合成 Timing 绕过。

## 已确认的设计边界

- `synchronization._Builder.walk` 本来就是递归遍历。扩展该遍历并让边界模块只负责求值，可支持任意有限嵌套深度；预算限制与未知输入仍可明确拒绝。CTA 来自 block-binding fact ID 和 launch domain，不能按最外循环或变量名判断。
- `WorkloadValueResolver.at_axis_values(...).with_finite_state(...)` 已有上下文求值能力。`FiniteScalarState` 已提供 actor 私有状态及操作前快照；原边界表达式补入根集合即可复用，不必新建算术解析器。循环进入时固定 for 范围、按 loop ID 捕获退出、保持其他 actor 与外层循环继续，语义正确。线程不一致的私有状态/退出继续受原支持边界约束。
- `maximum_workload` 保留为上界证据，LoopVisit 记录 actual 执行，二者不能互换。所有已实例化时间轴外提到 `externally_iterated_axis_ids`，包括零次轴，能够避免 Work 再乘全局次数；空间 tile 轴继续属于单次 Work。
- 后端已有有限 DAG 和按完整 CTA 取最大时间的组合。`source_pipeline_classes.py:105` 现有准入确实检查 residency=1、CTA 数不超过 SM 数、完整 CTA 域和 singleton cluster；`model_partitioned_pipeline_grid` 取完整 class completion 最大值。v0.2 保留这些检查，明确静态内存近似及非实测报告，范围恰当。132 CTA 是目标输入证据，不应变成实现常数。

## 两处初审问题及 v0.3 处理

### 1. 动态起点与正式入口边界：已明确

现有 `model/api.py:250` 先调用 `prepare_source_values`，后者在 `model/values/analysis.py:197` 对非全局精确的 axis minimum 直接报 `loop origin must be exact`；在第 242 行清空 normalized loop 的 `trip_count_expr_id`。v0.2 已提出从数量证据恢复次数表达式，但尚未说明上下文相关起点怎样到达新遍历。只新增后端准入分支，无法处理在数量准备阶段就拒绝的起点。

v0.3 §3.1 已明确本轮只支持固定起点或已绑定输入可全局精确求值的起点；仅外层上下文可求值的动态起点保留 `SOURCE_VALUE_UNSUPPORTED`，不绕过前端。目标所有时间轴起点为 0，因此不影响本轮目标。任意有限递归深度与动态起点是独立维度，当前收窄可接受；定向测试应覆盖这个明确拒绝边界。次数仍必须由原表达式按上下文精确求值，不能将已有上界标成 exact。

### 2. 实际访问与零次覆盖的统一证据：已明确

现有 `model/graph/cta_memory_independence.py:217` 按全局 `_axis_range` 构建 serial ranges，第 225 行再作笛卡尔积枚举；该入口也不携带 actor 的动作前状态。它不会自动理解 LoopVisit 的实际范围、提前退出和标量状态。继续直接使用这份固定上界访问集合，可能将未发生的访问当作越界/跨 CTA 冲突而拒绝目标输入。

另外，`model/graph/pipeline.py:122` 的 `complete_source_phase_instances` 当前通过全局 `axis.extent == 0` 判断零次 body。全局上界非零、某 CTA/外层访问实际零次时，需用 LoopVisit/实际动作覆盖记录判定，不能触发缺失 active operation，也不能补出默认一次。

v0.3 §4 已将两者列为明确接入范围：零次、退出后缀、动态未选分支的覆盖消费同一 walk 的访问/不活跃记录；跨 CTA 保守范围证明成功可复用，否则使用实际 action 坐标和操作前状态求地址后沿用原冲突判断。不能把证明失败改成默认成功。这足以补齐成本路径的前置关系，不需要第二次解释语义树或动态缓存模拟。

## 后续实现审阅关注点

已有验收项足够：嵌套退出后外层继续、actor 状态不串扰、零次不补实例、所有时间轴只计数一次、删改上下文证据不能放行、完整 CTA 最大值及单波约束。实现时确认 class 分组与 synchronization 使用同一份执行证据；若仍重算，应核对其结果身份而不是仅比较总次数。单次 Work 与官方静态成本签名不同仍明确处理，不能为了通过旧输入删掉该证明。

本审阅未独立复算真实 95ba 输入的 256 assignment / 4352 KV 次数；这些属于并行输入核实和后续端到端验收，不据此反向增加 kernel 特例。

## A 实现独立代码审阅

结论：**A 的当前实现通过本次独立代码审阅，没有剩余阻断性发现。** 此结论仅覆盖循环执行分析与证据记录，不批准 B/C，不代表全 CTA 验收或正式 latency 已完成。

已核对新增 `contracts/source/iteration.py`、`model/values/iteration.py`，以及 quantity normalization、FiniteScalarState、synchronization walk/codec 的增量和新测试。主要核对结果如下：

- 初稿固定循环回归已修复：原本固定整数的轴没有 QuantityResolution 也能接受；动态次数则由 `analysis.py` 在 normalized axis metadata 保留原 `extent_expr_id`，要求记录与该根、loop region、selected axis extent 匹配。缺失/过期 context 和被删改记录均有定向拒绝测试。metadata 进入模型 digest 属于明确的来源变化，不意味着数值成本应变化。
- 范围求值复用同一 resolver 和操作前有限状态快照；边界在 loop entry 锁定。状态重入测试独立期望为内层次数 2、4、8，最终 counter=16，共 14 次更新，没有因每轮重建 actor 状态丢失进度。
- break 使用专用 `_LoopExit`，仅对应 loop 捕获，finally 恢复嵌套栈。内层退出后外层及另一 actor 继续；入口即退出记录一次 body entry，但不生成尚未执行的 Work。`tl.break_loop_if` 明确拒绝，不误当无条件 break。
- 零次访问保留 trip_count/executed_iterations=0；访问数与 body-entry 数均受预算约束，空嵌套循环也不能绕过预算。空间轴不展开为时间事件，CTA 绑定保持 fact ID。
- 固定旧入口不发布可选 visits；payload 在 visits 为空且 context digest 为 None 时省略两个新增 key，from_payload 补默认值。含实际 visits 的新记录经过 JSON 往返测试。现有成本、uniform guard 和 named-barrier 规则没有被放宽。

审阅者独立运行：

```text
python -m pytest -q tests/test_contextual_loop_execution.py tests/test_source_synchronization.py tests/test_source_finite_state.py tests/test_source_pipeline_quantity_context.py tests/test_workload_values.py
73 passed, 3 skipped in 7.04s
```

其中新增上下文测试 14 项；3 个 skip 来自本地缺少 TileLang 依赖，不是对旧失败添加跳过。未重复运行全套。

另只读检查 183 原生结果 `/home/ang.gao/tilesight-preview-20260920-r29R3c/contextual-a-real-cta0-124/summary.json` 及两个 audit：CTA 0/124 分别为 2/1 assignment、4/2 query 子工作、34/17 个逻辑 KV 迭代；各 actor 的访问与私有状态分开记录。129 项单次 compute 完整，contraction 为 2,097,152 FLOPs。该材料明确 `all_ctas=false`，本审阅不把两个代表 CTA 的验证扩写为已遍历 132 个 CTA。

两者仍分别保留 `named:1` 最后一代 arrivals=128/256 及 `synchronization_event_cycle`，没有产生 latency。完整依赖环境回归与其他正式示例由主 agent 继续验证；这与上文只批准 A、B/C 等待独立同步核查的结论一致。

## 完整依赖环境 XML 差异复核

审阅者只读解析了仓库同级 `contextual-loop-validation-20260920/contextual-a-full.xml`、`.log`，与 `tilesight-preview-validation-20260920/contracts-candidate-final.xml` 比较，未重跑测试。结果与 `product-suite-comparison.json` 一致；七个被验证文件的当前 SHA256 也逐项匹配 `validated-source-hashes.txt`。

本次命令从仓库根发现测试，没有显式限定 `tests/`，因此原始日志是 **54 failed、1537 passed、7 skipped、312 subtests passed**。XML 共 1593 个 testcase 节点；其中额外 41 个节点均来自明确的 `tools.fixtures.*` 测试模块，全部失败。失败原因分别为无 CUDA GPU 25 项、缺 `workloads` 5 项、缺 `tests.ops` 6 项、缺 `tests.kernels` 4 项、旧 TileOps attention 导入接口 1 项。它们不是基线产品测试集合中的节点，但仍是这次根目录测试命令的真实失败，不能隐去后声称全仓通过。

按原有产品集合比较，仅剔除上述明确的 41 个 tools fixture 节点：

| 比较项 | 结果 |
| --- | --- |
| 基线产品 testcase 节点 | 1538 |
| 本轮产品 testcase 节点 | 1552 |
| 丢失基线节点 | 0 |
| 新增节点 | 14，全部为 `test_contextual_loop_execution.py` |
| 失败函数 / failure 元素 | 两轮均为 10 / 13 |
| 失败标识与 message 差异 | 0（按 classname、test name、failure message 比较） |
| 新增产品失败 / 消失的旧失败 | 0 / 0 |

因此本轮产品回归差异可接受，A 的代码审阅结论不变；结论是**基线产品节点全部保留且无新增失败**，不是产品全绿，也不是全仓测试通过。旧 persistent 失败仍保留，B/C 仍未完成。后续同范围对比应显式运行 `tests/`。

四个正式示例的原始预测数值一致已记入[实施与验证记录](../validation/contextual-loop-execution-20260920-cn.md)；本次复核没有重跑示例或 GPU 测量。
