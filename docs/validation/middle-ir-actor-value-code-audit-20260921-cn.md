# Actor / value / shuffle 独立代码审阅

日期：2026-09-21。结论：**REQUEST CHANGES**。发现两个 P1：多片段 actor 遗漏片段之间的通用标量写；单独细分某个片段后产生参与线程重叠的不同 actor。前者已有真实 TIR 解析级反例，后者已有直接调用生产分区算法的 typed semantic-contract 反例。

本结论限于本页范围，不替代 async/TMA、周期模型和工具的其他独立审阅。

## 范围与审阅方法

基线为 `7cfa9f45d634f98d724848d5fe62c2e66c954077`，审阅冻结 dirty tree；输入文件清单见 [本轮冻结清单](middle-ir-code-audit-input-20260921.json)。没有修改产品实现或测试，没有提交、推送、全仓扫描、GPU 执行或新增性能采样。新增内容仅为审阅文档和仓库外的两个诊断脚本/证据。

完整检查了以下增量及所在函数上下文：

- `contracts/source/partition.py`：actor fragment 合同。
- `model/graph/partition.py`：同父、同轴、同域合并、共享交换、嵌套细分、片段排序。
- `model/work/cta_census.py`：片段遍历、通用入口写、有限状态和循环次数。
- `model/values/resolver.py` 与新增 `model/values/guards.py`：条件等价、分支侧、写顺序、地址与循环上下文。
- `model/semantics/catalog/shuffle_calls.py` 及其登记、提取、Work 和成本消费者。
- `tests/test_middle_ir_semantics.py` 的两个 actor 测试、全部 `test_split_guard_values.py`、`test_middle_shuffle_alias.py`；并检查相关既有 sibling、finite-state、CTA 和 shuffle 测试。

追查受影响既有消费者：`actor_projector.py`、`dependency_projector.py`、`periodic_projector.py`、`synchronization.py`、`backends/tilesight/native.py`、`validation/resolution.py`、`values/finite_state.py`、`values/iteration.py`、`lowering/work.py`、`backends/tilesight/operation_costs.py`。读取了实验说明和 work gaps 说明；源码结论不以文档的成功数替代。

本地没有 TileLang（`find_spec('tilelang')` 返回 `None`）。本地只运行 typed 合同级最小诊断；真实 TIR 反例交由主 session 在现有 183 环境执行，未靠 mock 宣称完整 IR 行为。

## P1-AV-1：片段之间的 generic 写被遗漏，错误次数仍返回 complete

主要位置：[cta_census.py:161](../../src/tilesight_for_tilelang/model/work/cta_census.py#L161)、[cta_census.py:165](../../src/tilesight_for_tilelang/model/work/cta_census.py#L165)；同样的问题位于 [synchronization.py:397](../../src/tilesight_for_tilelang/model/graph/synchronization.py#L397) 和 [synchronization.py:412](../../src/tilesight_for_tilelang/model/graph/synchronization.py#L412)。

最小触发顺序：

```python
if tx < 32:
    state[0] = 1
state[0] = 2
if tx < 32:
    for i in range(state[0]):
        exchange[tx] = float(i)
if tx >= 32:
    output[tx - 32] = exchange[tx - 32]
```

第一和第三个语句属于同一个 producer actor 的两个片段。中间的无条件写应在该 actor 进入第二片段前把状态更新为 2。目前两个有限解释器只在第一个 root 前应用 generic 写，然后直接串接 actor 自己的 fragment roots。中间的 generic 写虽然被 Work 单独计数，却没有进入 producer 的有限状态。因此“保留状态”保留的是过时的值 1。

真实证据：[诊断脚本](../../../gemm-lowering-inspection-20260921/audit_actor_intervening_write.py)、[183 原始日志](../../../gemm-lowering-inspection-20260921/audit-actor-intervening-write-r1.log)。执行路径是 `build_source_dag → prepare_source_values → build_source_synchronization_plan / project_source_work + count_source_cta_work`，没有修改 graph 来绕过检查。日志确认：

- 原始和 prepared assessment 均为 `complete`。
- 静态 quantity resolution 正确得到 `selected_value=2`。
- 同步仍为 `complete`，没有 unresolved，但 producer 的 `loop_visits.trip_count=1`、`executed_iterations=1`。
- producer 的 `state_writes` 只有 `operation:0000` 写入的 1；中间 `operation:0001` 的 2 仅在后面的 consumer 入口被应用。
- CTA census 为 `complete`，统计 `iterations=1`，循环体对应 phase count 为 1，应为 2。

这是解析与有限 Work/同步执行语义的确定错误，不是单纯 unsupported。反例中的共享交换仅用于建立 actor；未加入跨 warp barrier，也未证明该构造可直接作为正确 GPU kernel 执行。本结论不声称实测 GPU 错误或 latency 偏差。标量写顺序与期望循环次数不依赖共享交换是否有 barrier。

建议修复边界：在合法执行顺序上合并影响该 actor 的通用状态更新，或者明确拒绝存在此类片段间写的结构；不能只把中间写提前到第一个片段入口，因为它还可能依赖前一片段状态。

## P1-AV-2：同一 actor 的片段被分别细分，重新制造重叠 actor

主要位置：[partition.py:659](../../src/tilesight_for_tilelang/model/graph/partition.py#L659)–同域合并，与既有 [partition.py:139](../../src/tilesight_for_tilelang/model/graph/partition.py#L139)、[partition.py:154](../../src/tilesight_for_tilelang/model/graph/partition.py#L154)–逐片段递归细分的组合。

触发结构：两个兄弟片段均由 `tx < 32` 选中；第一个片段内部只有 `if tx < 16 / else`，第二个片段含整个 32 线程域的操作；另有 `32 <= tx < 64` 共享数据 consumer。第一片段可以独立满足旧细分函数的“无共享 prefix/suffix”检查，但这个检查没有看到同 actor 的第二片段。

实际返回的 actor 域：

| actor | region | 线程 |
|---|---|---|
| `nested_control.true` | `yes` | 0–15 |
| `nested_control.false` | `no` | 16–31 |
| `control:0.true` | `side1` | 0–31 |
| `control:2.true` | `side2` | 32–63 |

前两个 actor 各自和第三个 actor 重叠 16 个线程。第二片段已经不再与第一片段共享 actor 状态和顺序，违反新增合同以及“部分重叠线程域不作为独立 actor”的声明。上游 siblings 的互斥校验发生在 refine 之前，不能防住这个结果。`actor_projector.py` 按返回分区赋予 actor 身份；同步合同的 actor 域字典也没有全局拒绝此类重叠的校验。

证据：[可重放 typed 诊断](../../../gemm-lowering-inspection-20260921/audit_actor_nested_fragments.py)、[本地输出](../../../gemm-lowering-inspection-20260921/audit-actor-nested-fragments-r1.log)。该诊断基于既有 `sibling_fixture` 构造语义事实，直接调用生产 `infer_warp_specialized_partitions` 和 `partition_thread_coordinates`，没有 monkeypatch。它证明分区输出不健全；不宣称已经验证 TIR extraction、完整 native 路径或 GPU 执行。基线不会接受这两个相同域 sibling 为独立候选；本轮合并后与旧 refine 的交互才暴露该路径。

建议修复边界：嵌套细分必须以整个 actor 的所有片段为单位决定；如果不能把全部片段统一分配给互斥域，应保留原 actor 并按既有规则明确拒绝非均匀分支，不能生成重叠的独立 actor。

## 其他检查结论及明确边界

`guards.py` 的新增规则限定为不可变表达式的结构等价：使用轴事实 ID 和 dtype，不按打印名字；同条件相反侧、mutable load、未知调用不建立等价。`resolver.py:544` 只移除匹配的 branch 上下文，loop 上下文仍存在；候选写继续按先后、同地址、atomic/未知写及进入循环后的潜在写检查。没有找到这部分增量可独立复现的错误传播。P1-AV-1 中静态解析正确得到 2，明确把故障定位到有限 actor 遍历，而不是把它错误归咎于 guards。不同 BufferFact 的物理别名属于既有地址模型问题，本轮没有证据支持将其提升为新增 bug。

shuffle 五参数顺序已对照本地固定 TileLang 源码 `tilelang/language/tir/op.py:591` 以及 `src/cuda/codegen/intrin_rule_cuda.cc:112`。接受条件保留全 mask、32 位值、合法 width、warp_size=32；第五参数仍在 `operand_expr_ids`。TL 四参数 surface ID 保持不变，`_BY_OPCODE` 仍只指向原 TL cost rule。表达式提取和 Work representative 去重沿用既有路径；未发现 alias 自身增加第二个 Work 或第二份成本的代码路径。这里只登记 `tirx.tvm_warp_shuffle_up`，其他 shuffle 名称和不合法/动态 warp_size 明确不支持；没有理由把支持范围扩展当作必修复项。

跨片段的其他消费者仍有范围限制：`backends/tilesight/native.py:278`–281 用单个 fragment 的 region 寻找其 loop，init 在一个片段、loop 在另一个片段时会明确报 `boundary phase has no unique partition loop`。这是可解释的 unsupported，不与 P1 的静默错数混为一谈。`periodic_projector.py:88`–104 将 proofs 按 actor 聚合又按 control 取用，对“同 actor 的多个片段各含 selector loop”可能重复组合；当前没有单独复现其完整后果，列为后续精准边界验证项，不计作本页已证实 bug。

## 测试真实性、缺口与不通过条件

本页没有把历史通过测试重跑一遍，也没有新增测试来改变冻结输入。`middle-fix-tests.log` 的原文确为 `151 passed in 18.61s`，但该简短日志没有测试 node ID，不能仅凭它验证文件集合或用例语义。文档所述 `146 passed + 1 skipped` 后另跑 9 项、累计 147 个不同通过项，在“原先包含 8 个 guards 项、后来增加 1 个真实 TIR 项”的条件下算术一致；本地未找到完整 node-ID 日志，因此没有独立确认 147 的去重集合，也不能把 146 和 9 相加成 155。

本次负责的新测试中，actor 部分有 2 项，guards 有 9 项（8 个 typed fixture + 1 个 `importorskip('tilelang')` 的真实 TIR），alias 有 8 个参数化项。guards 覆盖相反分支、不同轴、不同阈值、跨出 loop、atomic 干扰、mutable guard 和无条件 reader；没有证明任意状态合流/物理别名都受支持。alias 测试标题提到 cost，但实际验证的是 canonical cost-rule 查找，没有跑真实 alias 的 extraction → Work 数量链。

现有 actor 测试只检查直接同域合并和一条跨片段 pending/issue 顺序；没有覆盖 generic 写夹在片段之间，也没有覆盖同域多片段与 nested refinement 的组合。缺口对应本页两个已复现错误，而不是仅凭想象要求更全面的防御。

不通过条件：P1-AV-1 的真实 TIR 应得到循环次数 2，或返回明确 unsupported；不能继续以 `complete` 返回 1。P1-AV-2 必须保留所有同线程片段的执行关系，或者明确拒绝；不能把相互重叠的参与域当作可独立执行的 actor。既有测试通过数和代表 latency 不足以豁免这两条。

最终裁决：**REQUEST CHANGES**。修复与新的验证均留待用户解除本轮“仅审阅”冻结后进行。
