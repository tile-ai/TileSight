# 第 1 步设计：工作量、访问使用位置与区域关系

状态：v0.2 独立设计审阅 PASS；实现与独立代码审阅 CODE PASS。
版本：v0.2，补充独立审阅提出的坐标、覆盖与计数合同。
总目标见 [完整流水计划](gqa-dense-ws-pipeline-plan-cn.md)。第 0 步已经独立审阅通过。

## 已检查的真实事实

调用现有 `prepare_source_values`，只提供 seq_len_q=8192、seq_len_kv=8192，即可得到：

- producer 的 KV 循环为 64 轮；
- 两个 consumer 的主循环各 63 轮，尾部循环各 0 轮；
- 原始图保留所有节点，计数绑定不会删除条件和未启用的 loop body。

不需要按 eff、nu、nu_wg1 的名称补值，变量表在这里已经能完成求值。
因此本阶段不重写变量求值系统。

当前 18 个 generic phase 中，有 9 个 access-only phase 没有 semantic_region_ids。
这 9 个访问全部是循环边界表达式中的 BufferLoad，可通过现有 typed loop fact 与 access 的
相同 occurrence identity 唯一定位到 5 个循环：

| 访问 | 缓冲 | loop |
|---|---|---|
| access:0007 | eff | loop:0006 |
| access:0040 | nu | loop:0012 |
| access:0072/0073/0074 | nu/eff/nu | loop:0019 |
| access:0151 | nu_wg1 | loop:0038 |
| access:0183/0184/0185 | nu_wg1/eff/nu_wg1 | loop:0045 |

表内名字只用于人工阅读；实现使用 fact ID、表达式引用和 occurrence identity。
另外两个 consumer 写同一个 Os / O buffer 的不同区域，目前仍触发同-buffer 未知顺序。
并列线程分区已经正确，问题在访问的使用位置和区域粒度，不需要再识别 kernel 类型。

证据：`artifacts/gqa-dense-ws-20260910/stage1-facts/{facts,bundle}.json`。
工具：`tools/inspect_source_pipeline_facts.py`，仅值绑定与事实盘点，不编译、不计算时间。

## 统一接口

新增小型、只读的访问事实查询模块（建议 `access_relations.py`），不新增硬件模型。

```text
AccessUse
  access_id
  owner_fact_id            operation / control / loop
  region_id
  role                    operation_operand / control_operand / loop_bound
  evidence_ids

AccessRelation
  left_access_id, right_access_id
  relation                disjoint / may_overlap / unknown
  reason
  evidence_ids
```

`owner_fact_id` 表示直接使用该访问的事实，不转移通过定义引用找到的较早 load 的执行所有权。
header 的 occurrence 回退仅使用当前 extractor 的 For identity，不使用名称或 source_ref 前缀。

`AccessUseIndex(semantic)` 统一供候选 action、phase 来源、actor 归属、依赖 projector、
依赖 validator 和后续边界解释消费。不在每个使用者中重新按名称或源码文本查位置。

### 使用位置的确定顺序

1. 操作明确声明的 access_ids 和 value/address 表达式引用。
2. ControlFact 的 condition / token 等表达式引用与 occurrence identity。
3. SemanticLoopFact 的 trip-count 和 axis minimum 表达式引用；采用循环的 occurrence identity
   保留绑定后表达式被具体 trip_count 替换的来源关系。
4. 多个合法使用位置全部记录；不能以“第一个匹配”静默截断。
   若不能确定唯一 executable owner，不造一个确定位置，保留未解析记录。

候选 action 仍守恒：不删除访问以消除错误。可确定的 access-only action 获得 loop/control 来源区域。
phase projector 与 validator 通过同一索引复算 canonical origin，不能仅信任 action 自报的 region。
对于一个 access 在多个位置合法复用的情况，使用位置与唯一 action ownership 分开，
不得重复创建多个 action 并重复计费；若现有单 action 无法表达则显式标注，交给后续设计。

### 循环边界不是循环体工作量

loop_bound 使用必须显式标记，来源是 loop header，不是每轮 body 中的一次 load。
本阶段保留其可追溯的结构 phase，不根据 loop extent 给它重复乘次数。
这些结构量的精确求值不依赖 tensor 内容时，不新增访存或计算 cost。
如果循环边界确实依赖输入 tensor 的内容，继续遵循显式输入与未解析错误合同，
不能把数据相关访问一概当作免费 metadata。
其正式 finite-region 放置由第 3 步消费 role=loop_bound 完成；本阶段不得先用错误的 body 位置计算 latency。

来源、频率、定价是三个独立结果：header 每次进入该 loop 求值，不乘本 loop 次数，但仍乘外层循环次数；
零轮 body 的 header 仍会求值。由参数与纯定义推导的结构量不单独计价，是公开的模型假设；
输入 tensor 的 load 即使已有显式输入值也不能因此免费。local scalar-state 辅助操作不单独计价的策略
必须记录，而不能由 `loop_bound` 标签直接豁免任意访存。
`source_work` 的访问工作量投影消费这个区分；测试要检查输出 workload，而不仅是 actor 归属。

## 访问区域关系

只做本目标所需的可证明区域不相交，不求完整地址别名。

- 不同 buffer ID：不相交（沿用当前 buffer identity 合同，未证明的外部别名不额外猜测）。
- 相同 buffer：消费 index_root_ids 与 region_shape，处理零区域、常量区间。
- 同一 CTA 中形如 `base + c0` 与 `base + c1`：从 typed expression / definition 构建有限的仿射形式；
  支持字面量、身份明确的变量、加减、常量乘法与别名定义。共同符号系数相同则比较常量偏移和长度。
- 不支持的表达式、不同线程/循环坐标无法对应时返回 unknown，不把不相等索引自动当作不相交。
- 多维访问只需一个维度证明区间不相交。证明中保存使用的表达式与域事实。

上述符号消去还要求共同的动态坐标：查询明确以同 CTA 为范围，只有 block 坐标、相同输入参数及其
纯定义可作为跨 actor 不变的共同基址。thread axis、时间循环轴、可变 scalar state 不默认消去；
同一 fact ID 不代表不同 actor 或不同循环实例中的值相同。没有显式对齐证明则返回 unknown。
projector 和 validator 使用同一比较范围。本轮不求解任意循环坐标关系。

区域查询也提供完全覆盖证明（第一轮可以只证明相同区域）。依赖 frontier 仅在后写完全覆盖前访问
时移除早期 writer/reader；不同或部分切片不能遮蔽整个 buffer 的早期访问。
RAW/WAR/WAW、未知顺序诊断以及 frontier 都消费同一关系。不能仅过滤不相交边而保留旧覆盖规则。
无法证明覆盖时保留候选依赖，不需要实现区域减法。

此功能不是另建一套任意 Python 表达式解释器：沿用 SemanticValueIndex 的定义引用与作用域，
只添加仿射区域关系查询。branch role 中已有常量切片排除迁移到同一查询，避免维护两套规则。

对 thread-local / scalar_state，线程域和词法使用位置用于说明哪个线程的状态，
不能因 buffer 名称相同推断跨 actor 通信；全线程初始化到分区内读取仍有来源关系。
本阶段只消除可证明的不相交或错误归属导致的假 hazard；真实 shared producer/consumer 依赖保持，
ready/free、异步结果可用性仍待第 2 步解释。

## 接线范围

1. semantic_extractor 的候选 action 分类：补充 loop/control 使用位置；如需新的说明字段，
   优先由共享索引从既有 facts 派生，避免为了一个例子添加难迁移的 schema 字段。
2. phase_projector：使用统一 AccessUseIndex，覆盖旧 access-only origin 空缺。
3. dependency_projector：用相同 access uses 确定 region；用 AccessRelation 排除明确不相交访问，
   并由完全覆盖证明约束 writer/reader frontier 的淘汰。
4. validator：复用上述接口验证，不单独实现第二份地址或作用域判断。
5. branch_partition：复用统一区域关系，保持第 0 步已验证的分区与角色。
6. 结构量与可执行工作量的区分向后传递，不能只让诊断消失、实际计数仍旧错误。

## 本阶段验收

- 9 个 loop-bound 访问均获得正确的 loop/region 使用位置，保留所有访问，不造名字特例。
- 两个 consumer 的 Os/O 不同切片不会产生相互数据交换和 WAW；真实 K/V 数据依赖保留。
- 精确计算本例每个 consumer 的 QK=64、PV=64；不重复乘线程数或把 0 轮 tail 纳入工作量。
- 172 是修改前静态图计数，不强制作为修改后的 expected；任何变化须说明事实归属和工作量原因。
- 字段/查询合同测试覆盖常量与共同基址的区域关系、未知关系、使用位置守恒、绑定前后稳定性、
  两个不同循环/线程变量同名时不混淆。
- 同一 thread-axis ID 在不同 actor、同一时间轴在不同实例中不得直接消去。
  写 A[0:64]、写 A[64:128]、读 A[0:64] 必须保留第一写到读的依赖；部分覆盖同样保留。
- header 在绑定前后来源一致；外层次数生效、本层次数不生效；显式值不抹除输入 tensor load 工作量。
- 真实 TIR fresh capture 与记录的 bundle 检查一致；既有 GEMM、Attention/GQA、elementwise/reduction
  的可执行工作量与 TileSight 时间不退化。若仅结构说明变化，单独展示，不静默刷新基线。
- 不要求本阶段整个 GQA complete：同步和周期仍未接入。必须区分已解决与剩余 diagnostics。
- 独立代码审阅通过后，进入第 2 步。
