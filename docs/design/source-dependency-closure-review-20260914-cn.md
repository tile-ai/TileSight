# 剩余依赖顺序闭合：独立设计审阅

审阅基线：`474b45b1c8c027c8d722ebcc00cb7722a6d95fed`，分支 `fix/source-shuffle-dependencies-20260914`。审阅对象为 `source-dependency-closure-20260914-cn.md` 全文。本次仅新增本报告，没有修改实现、运行新全仓扫描或改写冻结证据。

结论：**DESIGN PASS。** 已复查主会话在本轮审阅后对第3、4节的修订：单位 loop 同时检查 minimum 不变性；主操作 `structural_zero` 不再自动抹去附属访问，整操作可消除性和完整零执行域另行证明。两项原阻塞已闭合。三部分拆分和共同查询的总体结构成立，可以按修订后设计实施；不需要扩展到通用可变状态求值器。

## 1. 已闭合：单位 loop 必须同时证明最小值不变

原稿第4节把“已证明 extent=1 的坐标”列为可放行条件，但单位长度不意味着该坐标在未对齐外层迭代间不变。例如，local 分配在循环外：

```text
for k in range(2):
    for j in serial(k, k + 1):
        if j == 0:
            local[0] = value
        else:
            use(local[0])
```

`j` 的 extent 始终为1，其值分别为0、1；同一线程需要保留从第一次写到第二次读的依赖。仅沿 `j` 的 axis ID 检查 extent，会遗漏它通过 minimum 对 `k` 的依赖。这与草案上文“条件在相关生命周期/未对齐循环中不改变”的要求不一致。

已核对修订：单位 axis 的不变性还必须验证 `axis_min`，或递归验证 `axis_min_expr_id` 的不变性；未知 minimum、可变 BufferLoad minimum、未对齐外层变化 minimum 均返回未证明。最小实现可以只接受整数常量 minimum，无须先支持一般 symbolic minimum。实施时将上例加入反例，并保留零起点单位 loop 正例。

真实代码已提供所需事实：`model/semantics/extract.py:2370` 保存 `axis_min` 和 `axis_min_expr_id`；`model/queries/values.py:99` 的 `bound_axis_ids` 沿表达式/词法定义找 axis，但不会自动展开某 axis 的 minimum。不能把该 API 的结果直接等同于条件的全部动态依赖。

冻结 TopK 的两段 `for j in range(1)` 最小值为0；增加此前提不妨碍目标正例。BMM 的外层 thread 分区也不需要该放宽。

## 2. 已闭合：主操作 structural_zero 不能独自证明附属访问为零

原稿第3节要求 global/shared 附属 load 继承父操作的已有 `structural_zero`，同时第2节明确将它们排除在 `SemanticOperationFact.access_ids` 之外。当前 `model/work/source.py:412` 的 `structural_zero` 只检查该主操作已解释的 compute 和 access 字节均为零；`model/lowering/work.py:1538` 的主 access 投影按 `operation.access_ids` 计算。因此，这个结果并未检查新发现的附属 load。

若实现直接用该结果取消附属 load，证明会形成循环：主 footprint 没有包含它，所以主操作为零；又因为主操作为零，把它取消。比如具有已求值地址参数的零长度主访问，是否仍需求值参数中的 BufferLoad，不能从零长度主矩形本身推出。这里要求澄清的是源执行/Work 合同，不要求为了这种输入构造额外 FLOPs，也不认定所有零长度 tileop 都一定执行地址读。

已核对修订：区分“已证明整个 operation 的执行域为空或执行被关闭”与“当前主数据 footprint/compute 恰为零”。前者可以取消由其执行的附属地址访问；后者独立投影该 access，若非零则保留 work。`unused_local_work` 还须有包括附属访问的整操作可消除性证明。`_access_dispositions` 和 service 生成使用相同决定，不得仅凭 `structural_zero` 字符串继承零服务。

增加一个定向合同：主 compute/access 为零、附属 global/shared load 自身执行域非零时，不能仅根据主 footprint 将其标为零；另测已证明零执行域时确实不产生服务。

没有对 `predicate_disabled` 提出同样阻塞：当前 `model/queries/semantics.py:468` 的 `operation_enabled` 检查零 trip 和所属 region；控制条件/header load 保持独立执行 owner 后，实际未执行 body 的附属地址可以继承禁用。实现仍须保留这种区分，不要把“求值某谓词得到 false”扩大解释成“求值谓词本身没有发生”。

## 3. 已通过的设计判断与实施约束

- 地址归属缺口与真实代码一致。`AccessUseIndex` 当前仅为显式 `operation.access_ids` 建 operation owner，并为未归属访问补 control/header；`_region_access` 会在生成主 access 前创建 minimum 内的 BufferLoad。`extract.py:2735` 的 operation action 当前只取主 access IDs，末尾孤儿分支会暴露这些遗漏。扩展同一个索引并在 action 并入附属访问是合理修复。
- 直接求值与值依赖必须分开。真实 BufferLoad 表达式没有把自己的 indices 加入 `operand_ids`，所以 walker 必须通过 `access_leaf_id` 进入访问事实的 index/predicate roots；只扩展普通 expression operands 不够。遇 `definition_id` 停止，可避免把 Bind 的已执行 load 迁移给后续 copy。这些前提已写进草案。
- owner 唯一性应按去重后的执行 owner 身份判断，不能把同一 owner 的 address/predicate 两种 role 当成两个互不兼容的执行者。直接 owner 优先、跨 owner 多义不选首个的原则正确。新增 evidence 不应新增 access 或 operation 实体。
- 维持主 tile operands 与附属执行访问分离是必要约束。`model/lowering/work.py:1650` 的 copy conversion 检查一读一写；把地址读直接追加到主列表会改变既有语义。`memory_costs.py:158` 的补充访问投影和 `:305` 的 disposition 必须共同更新，单改 action 不能完成一般 global/shared 附属 load 的计数合同。
- local 私有实例证明应进入 `AccessRelationIndex`，不能只改 projector 的 `regions_mutually_exclusive`。当前 projector 的 hazard 与 frontier 均消费关系查询；`model/validation/resolution.py:2133` 和 `model/graph/partition.py:482` 也复用它。仅最终诊断过滤会使这些消费者不一致。限定 `scope == local` 加 `allocation_origin == local_allocation`，排除 fragment 和 scalar_state，符合提取事实的边界。
- 同一 conditional 的相反两臂、每线程条件在相关实例间不变，足以排除 local 冲突；不同 actor 标签本身不构成证明。typed dependency 在 `dependency_projector.py` 的访问分析前独立投影，保留该路径可避免私有分支证明吞掉显式 carry。
- 全局同余方案数学上成立。两侧可以有彼此无关的商；模128的 `[0,64)` 与 `[64,128)` 无交集，无须对齐 thread 或 `w`。冻结 BMM 源的两个输出点分别位于第114、152行，其本 actor 的 `ms = swz_m * 128` 分别位于第92、130行。第65行是 producer 的写，不能给 consumer 充当初始化。
- 唯一支配 store、精确元素、同一私有实例、没有可能介入写/未知 effect、循环和歧义返回 unknown 的约束必要。实现必须检查同 `storage_identity` 的别名，而非只比较 buffer fact ID；提取器会为同一 storage 的不同 view 建不同 buffer ID。此要求是草案“无未知别名”的具体落点。
- 二次幂模数、显式位宽、拒绝未经证明的 cast，足以构造本轮保守闭包。不要将现有 `_form` 的无界仿射算术直接当新同余证明的位宽依据。同余不相交结果的 `left_covers_right=False` 正确，不应借它删 frontier writer。

## 4. 范围与验收

已读冻结的两个目标 TIR，并交叉核对 BMM thread 分区、局部坐标赋值及输出矩形，以及 TopK 单位 loop 和两臂。未重建 bundle，因此本次不独立背书草案中64/4及36/27的逐项统计；它们继续由草案第6节的两个目标 bundle 重建、原 SHA 对照及逐 hazard fact-ID 处置表验收。无需再次扫描全仓或运行 CUPTI。

三个查询缺口分开处理不过度复杂。建议维持当前有界实施：直接 owner walker、条件不变证明、源 store 结构的同余查询；不要抽成通用符号执行框架。`region_shape_expr_ids` 中若将来出现运行时 load，本轮未承诺遍历该元数据，仍应保持明确未归属，不能按 occurrence 模糊归入 operation；这不阻塞两个冻结输入的 minimum-load 修复。

实施验收仍须覆盖修订后草案既有正反例、Work/access 守恒、header 次数及 typed carry，并新增本报告的 minimum 变化和主 footprint 为零两项合同。设计通过不等于代码通过，也不等于两个输入已有完整官方时间；最终应分别报告语义、成本与时间状态。
