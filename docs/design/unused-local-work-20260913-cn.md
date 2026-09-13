# 无用局部操作的 Work 处理

版本：v0.2，独立设计审阅通过后实施。范围是 Python / 高层 IR；不读取 CUDA、二进制，不修改 TileSight、定标或 kernel。

## 1. 问题与证据

101 全仓中的 Lerp 两项异常均捕获官方测试的首个 `weight=0` 特化，并非通常的 `weight=0.5`。

| case | dtype | 当前模型 µs | 原 101 CUPTI µs | 误差 |
|---|---|---:|---:|---:|
| daa3039a847d4958 | FP32 | 213.050514 | 131.7135 | +61.75% |
| 09574f0353c9e0c8 | BF16 | 106.632533 | 67.633 | +57.66% |

N=67,108,864；FP32 为 128 threads × 4 elements，BF16 为 128 × 8。
模型与 CUPTI 的特化身份和 TIR 摘要一致。当前含 PReLU 修复的版本已重算，原 TIR 摘要和预测值不变。

```python
copy(a, a_reg)
copy(b, b_reg)  # 写入的 b_reg 没有消费者
y_reg = a_reg  # 高层 IR 已将 weight=0 化简
copy(y_reg, y)
```

当前两项有 5 个 phase、2 条 dependency，三次 global copy 都被计费。
FP32 模型按 768 MiB 计费，有效输入输出仅 512 MiB；同一官方带宽下约 142 µs。
这个数字是流量核算，不是修复后测试；也不宣称已观测到编译器的删除结果。

## 2. 设计边界

- 不按 Lerp、weight 或变量名判别，不在 cache / cost 中扣除某个 case 的字节。
- 保留全部 semantic operations、accesses、regions、phase IDs 和依赖边；不改原始 IR。
- 只在 source Work 投影中排除可证明无可观察用途的局部工作，保留 accounting 记录。
- 没有参与计费的 phase 仍可作为零 Timing 节点保留。同步和循环结构不删除。
- 不实现编译器完整 DCE、寄存器活跃区间或 partial-write 覆盖求解。
- 本轮不调节带宽、驻留数、固定开销，不做全仓 CUPTI 重测。

## 3. 统一事实和判断

### 3.1 存储身份

现有 BufferFact 区分 shape/stride/offset 视图，但没有显式的底层存储关系。
提取时在 `buffer.source.details` 增加版本化信息：

- `storage_identity`：按 IR data Var 的对象身份建立的本次提取内 ID，不使用显示名称。
- `allocation_origin`：`parameter` / `local_allocation` / `unproven`。

只有明确由 IR alloc_buffers 声明、scope 为 local/fragment/register 的存储才可能排除写入。
同一 storage_identity 有多个 BufferFact 视图时，首轮保留全部相关写入，不猜别名覆盖。
缺少新信息的旧事实仍可分析，但不启用局部存储排除；不改变旧 schema 的必填字段。
参数、shared、barrier、scalar_state、tensor_memory、unknown scope 都不作为可排除写入目标。

### 3.2 一个判断组件

新增 `model/queries/observable_work.py`，复用 `SemanticValueIndex` 的定义引用和表达式遍历。
输入：规范 semantic facts；输出：确定性的操作可观察性记录。不重复解析 TIR 或建立第二套表达式解释器。
不能将旧 `unused_definition_operation_ids` 当作新固定点：旧查询把所有 access 地址作为根；新查询只复用遍历能力，自行从本节列示的可观察根传播。
`SourceDAG.observable_work` 用缓存属性持有这个结果；Work 投影和正式 profile 的 `work_observability` 复用同一个查询结果，不在报告里另起判断规则。

候选操作限于：

1. 已有纯值定义，以及无控制/未知副作用的纯算术操作。
2. 明确普通 `tl.tileop.copy`，有完整读写 access，唯一写目标为已证明局部分配；不包括 TMA/异步/带 barrier 的 copy。
3. 普通 elementwise BufferStore / fill：仅写上述局部分配，表达式只含已知读、算术、转换、SFU，没有原子或未知调用。

contraction/reduction、atomic、同步、外部调用、未知效果操作首轮都保留。普通 global read 作为无用 copy 的一部分可不计费，前提是遵循现有模型对合法、非 volatile 内存的假设；显式 volatile/未知指针效果不适用。
现有 AttrStmt 的 annotation 目标只有 region；首轮出现 volatile annotation 就全函数停用新排除，不推断其精确作用域。未知地址表达式、无完整 access 的内存副作用同样保留。

### 3.3 可观察性传播

以“必须保留”的操作、控制条件、loop 次数、layout/annotation 表达式、独立 access 为根。
从根反向传播：

- 值依赖：复用 definition/reference 与表达式 owner；
- 读缓冲区：保留该缓冲区的所有写操作；不根据顺序或部分覆盖删除早期写；
- 保留一个操作后继续追踪其值、地址、谓词与输入 access；
- 所有分支和迭代的使用都纳入，不以当前单一路径“没读到”判死；
- 不明调用/副作用导致存储用途不可闭合时，停用本轮局部排除，继续既有计费。

求固定点后，只排除不在可观察集合中的候选。没有外部用途的局部链可整体不计费。
比如 A→tmp1→tmp2（tmp2 无消费者），可以排除整条链；若 tmp2 用于输出、地址或条件则整条保留。
分析按完整 buffer 保守传播，不能把“某条 dependency 没有后继”等同于无用。

## 4. 接入点与可解释性

`project_source_work` 调用一次判断组件，并形成统一 active operation 集合。
`SourceWorkProjection.interpreted_operations` 保留原始解释记录；phase.operations / operation_ids 只包含实际计费操作。

新增 Work disposition：`unused_local_work`。记录 operation、phase、关联 buffer/access、规则版本与原因。
已有 `unused_pure_definition` 保持兼容；新增纯值链排除使用同一判断结果，不在不同下游重算规则。

Memory `_access_dispositions` 新增相同 disposition，不要求这些 global access 拥有 cache timing owner。
现有 `_phase_access_work` 应将非 active 操作传为零字节；generic cache projector 已支持零字节过滤。
核对 streaming fallback、shared cost、standalone access、compute cost 和完整 TileSight native 路径都消费同一个 active Work。
不能只清空 phase.operations 而仍把原 access 投给 cache。

原始事实与排除记录可一起审计；计费后的 cache traffic 和 Timing 必须吻合。
如果现有正式 payload 未暴露 Work accounting，应在模型结果中添加可 JSON 编解码的排除记录（有排除时提供），避免只在内部对象保留。
`work_observability` 是计费活性的权威。旧 `semantic_values.live` 是原始纯定义引用信息，保留以兼容审计，并明确它不是计费选择。更换 bundle / replace SourceDAG 时重新生成查询，不能复用旧缓存。

## 5. 实施和验证

### A. 设计审阅

独立 session 检查：是否足以覆盖 Lerp、alias 与同步保护、下游单一计费集合、公开解释记录。
通过后再改实现。

### B. 实现与合同测试

局部存储事实、统一查询、Work 过滤、memory disposition、结果解释一次接通。
测试不使用 kernel family 名称作为条件。

必须覆盖：

- 无用 copy、两级局部链、无用局部 elementwise/fill；
- 有消费者、分支中的消费者、控制/地址消费者、循环 carry 使用；
- global 写、atomic、同步、异步/TMA、未知 call 不删除；
- 缺少 allocation 信息、多视图 alias、volatile 不删除；
- 同名变量不同存储、改名不改变判断；
- 原始树/phase/依赖不变，active Work/DDR 字节/最终 Timing 一致；
- 默认 cache 与 no_reuse_streaming 两条现有 cost 路径；
- disposition 与正式 payload 的 JSON round-trip，原 accounting 每操作一次。

### C. 101 验证

不新建 GPU 定标，不读编译产物。使用既有 101 source-only 环境。
对冻结 Lerp FP32/BF16 重算，TIR 摘要不变；B copy 不计费，FP32 DDR traffic 少 256 MiB、BF16 少 128 MiB。
与已有 CUPTI 比较仅用于解释误差，不承诺必须落在某个阈值；绝不为达标调系数。
补 weight=0.5 源码用例，确认 B 的真实消费者存在，不能被排除。

回归 WS GEMM、GQA、Sum、GELU、BMM、已修复 PReLU，以及 ReLU direct/explicit：预测数字、phase/dependency/region 数量保持不变；新增 source metadata、解释字段导致 digest 改变是预期，不能用旧 digest 等同数值回归。
复用上一轮基线，不重复完整扫描。执行相关 semantic/work/cache/pipeline 合同测试，披露既有失败。

### D. 独立实现审阅与交付

独立 session 审阅实现与测试；修正必需问题后通过。
新增验证记录，保留原 case/TIR、before/after 数值、测试命令和已知限制。
不自动 commit/push，等待用户授权。

## 6. 暂不处理

精确别名分析、被后续覆盖的写入、shared/异步指令删除、部分 buffer 活跃区间、已消除工作对寄存器驻留的影响，以及更广泛的编译器优化等价性。本轮不扩大成编译器重写工程。

独立实现审阅补充的开放项：未来新增 exact call handler 时，若仅通过 `argument_fact_ids` 传递 buffer，而没有对应 access/value-root，需要同步补齐用途合同。现有已注册 handler 已核对，不因此新增第二套调用解释器。
所有已提取 carry 都保留；不在本轮进一步证明一个内部闭环状态是否可删除。
