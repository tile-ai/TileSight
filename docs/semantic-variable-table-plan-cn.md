# 变量定义与引用表接入解析流程

版本：v0.3，2026-09-09。状态：独立设计及代码审阅 PASS；最终验证记录见文末。

## 1. 问题和本轮目标

本轮修复的是通用表达式解析与计费契约，不是 Attention 特例。

现有 `ValueExpressionFact` 保存表达式、类型、操作数和来源。变量引用通过
`operand_ids` 指向定义表达式，便于解释值。但是 `_expression_histogram()` 在每个
operation 中重新遍历这些定义：定义自身收费，引用它的消费者又重复收费。
`semantic_extractor.bindings` 还按字符串变量名维护，不能作为作用域安全的绑定身份。
`LetStmt` 与 `Bind` 的处理也不统一。

另外，原始高层 TIR 保留的恒假越界判断尚未统一化简。8K/16K noncausal Attention 的
整块 mask 属于这种情况。诊断副本只使用 TVM `tirx.transform.Simplify`，未改官方 cost，
四个测例的最佳预测误差由 +32%～+37% 降至 −2.61%～+0.87%。这是诊断证据，不是正式验收。
诊断仍留下无用局部变量，不能简单复制这四个时间作为修复目标。

目标：统一定义、引用、执行域和计费归属；保留原始 IR 供审计，采用同一份分析事实驱动
dependency、work、cache 和 TileSight。用户仍只指定 Python 文件、函数与参数。

不做：kernel 分类、CUDA/PTX/SASS 分析、新定标、吞吐拟合、全仓 CUPTI 重扫、任意跨循环
公共表达式优化、任意数据相关分支的求解。未证明的部分保留并报告，不按实测结果删减。

## 2. 唯一数据流

```text
Python 参数 → 原始 PrimFunc（保留摘要与来源）
  → source IR 规范化（仅 TVM 语义化简；不做硬件 lowering）
  → 完整 semantic tree
       ├─ 原有 expressions：唯一表达式节点表
       └─ 新增 variable_definitions：定义身份、来源、执行范围
  → SemanticValueIndex：只读查询索引，不复制表达式
  → 活跃定义与唯一计费归属
  → 同一套阶段、依赖、work、cache 输入
  → TileSight 官方 cost → DAG / finite / grid 分析 → 报告
```

规范化必须在 census、semantic、schedule 之前统一执行，不能仅让 cost 使用化简后的树，
让 cache 或 dependency 继续消费旧树。原始 IR 是审计附件，不是并行计算路径。
保留规范化前后摘要、TVM/TileLang 版本、pass 名称和是否改变；阶段来源明确指向分析 IR。
不假装被删除的节点仍与原树一一对应。初期保留整份原始/分析 script 作为可比较证据即可。

## 3. 数据设计

### 3.1 定义表

在 canonical `KernelPlan` 中增加冻结的定义记录，暂定接口：

```python
@dataclass(frozen=True)
class VariableDefinitionFact:
    id: str
    stable_id: str
    source: FactSource
    occurrence_ids: tuple[str, ...]
    name: str                         # 只用于展示
    binding_kind: str                 # bind / let_stmt；表达式 Let 另见下文
    value_expr_id: str
    owner_operation_id: str
    region_id: str
    domain_id: str | None

# KernelPlan.variable_definitions: tuple[VariableDefinitionFact, ...]
# ValueExpressionFact.definition_id: str | None
```

定义 ID 由确定性的 occurrence/作用域身份生成，不使用内存地址，也不以变量名作唯一键。
抽取期间使用 TVM Var 对象身份及词法作用域；序列化只保留稳定的定义 ID。
参数、循环轴不是局部计算定义，仍由已有 launch/axis/参数事实拥有。
BufferLoad/BufferStore 仍是访存事实，不把可变 buffer 伪装成不可变变量。

`Bind` 和 `LetStmt` 都登记定义，后者进入 body 前绑定、离开后恢复作用域。
内层同名变量不能覆盖外层绑定，兄弟分支不能互相泄漏。表达式级 Let 首轮至少显式识别，
无法建立等价 owner 时报告未支持，不能静默复制有副作用的 RHS。
表达式 Let 是否可安全规范化，由实际 TVM 节点测试决定并在实现记录中明确。

### 3.2 原有 semantic expression 表如何处置

**保留 `KernelPlan.expressions` 和 `ValueExpressionFact`，不新建第二套表达式 AST。**

- 增加显式 `definition_id`，区分定义引用和普通表达式子节点。
- 首轮保留引用节点的 `operand_ids=(定义根,)` 作为可追溯语义边；若同时存在，必须与定义表一致。
- 变量定义表只引用 expression、operation、region、domain ID，不复制表达式内容或维护第二份 cost。
- 参数、轴、普通字面量、算术及访问节点继续使用现有字段。
- 对新抽取事实，禁止仅按 `var:name` 反查局部定义；名字仅用于显示和外部参数绑定。
- 旧报告保留历史证据，不静默补出无法证明的定义身份。结构版本升级，历史 bundle 如需用于
  新数值计算，要求从原 PrimFunc 重新抽取；不开发第二套长期 legacy 计费路径。

更新 codec、事实引用校验、digest 和冻结合同；版本变化与兼容行为须在实施记录明确。
旧的直接递归消费者在本轮迁移后退出，不保留两种正式自动路由。

### 3.3 统一查询接口

`SemanticValueIndex` 是基于 canonical facts 构建的只读索引，可缓存，但不能独立修改事实。

```python
index.definition(definition_id)
index.references_to(definition_id)
index.value_dependencies(expression_id)   # 解释值、地址与条件，允许沿定义查询
index.owned_compute_nodes(operation_id)   # 计费，遇到外部定义引用停止展开
index.live_definition_ids()               # 从可观察效果和控制/地址/形状需求反向追踪
index.payload()                           # 稳定、可审计的定义/引用/计费归属表
```

接口实现可合并，但两种遍历语义必须显式分开。访问分析必须能穿透定义找到实际地址轴；
成本统计不能因此再次收取定义的计算成本。现有 `SourceSemanticIndex` 组合使用此索引，
不再维护独立的局部定义解释规则。静态整数绑定也从该表查询，歧义名字不能合并为一个常量。
特别要求：有 `definition_id` 的引用先解释定义，不允许同名 Python 参数或轴范围覆盖它；
局部变量常量不再注入全局 name→value 字典。没有 definition 的参数/轴才使用外部绑定。
已有只读 walker 可以继续沿经校验的 operand 边追溯，不要求为形式统一改写所有遍历器。

## 4. 成本和依赖规则

### 4.1 唯一成本归属

```text
q_pos = bx*64+i             → D1 拥有乘、加
masked = q_pos >= length    → D2 只拥有比较，依赖 D1
out = select(masked, ...)   → 写入拥有 select，依赖 D2
```

定义在什么 region/domain 内执行，由现有 multiplicity 账目决定。不能把函数内所有同类
表达式全局去重；不能跨迭代、分支或可变内存读写合并。两处独立写出的相同 `a+b` 默认仍是
两处计算，除非规范化已建立共享定义。赋值形式差异测试只要求不发生错误的引用展开，
不要求所有编译优化前的语法形式得到完全相同成本。

一个定义被多个 phase 使用：成本归属于定义所在 phase，消费者有真实的依赖边。
若定义和使用位于同一 phase，则不产生自环。无计算的常量定义可以保留零服务依赖节点。
不根据四个测例的时间手动合并、删除 phase。

另外，抽取器可能已为 RHS 中的 effectful call 建立独立 operation。统一索引也必须在
这种已有 owner 的根处停止重复计费：call 由已有 operation 拥有，变量定义只拥有外围
算术，二者保留依赖。同一 RHS 同时出现在 Bind 与 call operation 中不代表执行两次。

### 4.2 活跃性和副作用

只有不可观察且证明纯的定义才可不计费。活跃根包括：buffer 写入、返回/输出、effectful 或
unknown call、同步、控制条件、访问下标、动态形状和流水参数。沿定义引用反向追踪到闭包。
纯且无活跃引用的局部定义保留审计记录，明确标为 `unused_pure_definition`，不是丢失。
包含 buffer 读取、volatile、atomic、随机数、外部调用或未知 effect 的定义，首轮不因未使用
而删除，避免把可能有作用的计算收费为零。不能仅信任现有 Bind operation 的 `pure` 标志：
必须检查 RHS 的访问、未知表达式及 call effect 记录；任何证据不全都不按死纯定义删除。

活跃性由统一表得出，work 和 schedule 使用同一结果。保留零成本结构节点也可，但不得
继续带有错误资源 service。凡改变依赖必须保留跨被省略节点的必要先后关系。

### 4.3 常量和范围化简

优先使用 TVM 的纯 IR Simplify，不自建另一套 Python 解释器。范围来自 IR 轴上下界与
明确 specialization；不能把数据值假设为常量。样例：

```text
bx ∈ [0,127], i ∈ [0,63] → bx*64+i < 8192 恒真
```

只能在适用的域内使用结论。非整除尾块、causal 和数据相关条件不能沿用整块结论。
浮点不额外开启 fast-math，不手动做不满足原语义的代数变换。
规范化失败应明确报告，不能静默切换到旧的重复计费模式。

## 5. 需要迁移的组件

| 组件 | 本轮职责与变更 |
| --- | --- |
| source DAG 入口 | 统一分析 IR 规范化；保留前后来源；所有下游只读同一树 |
| semantic_extractor | TVM Var 身份绑定、作用域、Bind/LetStmt、显式定义引用 |
| vnext_schema / codec | 定义表、引用字段、交叉引用检查、版本与往返 |
| SemanticValueIndex（新增） | 唯一定义/引用查询、拥有的计算、活跃性 |
| source_semantics / source_work | 查统一表解析值；定义执行域与原 multiplicity 接合 |
| lowering/work | 移除“沿引用重复收费”的遍历，记录成本归属 |
| dependency / schedule | 定义→使用关系；引用自身不收费；共享活跃性结果 |
| cache / branch 分析 | 仍可追溯定义中的地址轴和条件，不退化成仅看引用名字 |
| source report | 输出规范化依据、定义表和计费结果；Timing 与实际 TileSight 输入一致 |

TileSight 的计算、cache、memory、Timing 组合和调度算法不在本轮修改。
没有可靠来源的新的物理假设不在本轮加入。

## 6. 分步实施与验收

### A：定义表和查询合同

实现字段、Var 身份绑定、只读索引、编解码与引用校验。原 expressions 保持唯一节点表。
小测试覆盖同名不同 Var、嵌套和兄弟作用域、Bind/LetStmt、多个消费者、未知引用错误。
验收：所有新引用能定位唯一合法定义；序列化往返一致；相同输入重复抽取 ID/digest 确定。

### B：统一计费与 IR 规范化

接入统一入口；迁移 work、条件/地址查询和依赖消费者，补活跃性及归属说明。
验收：显式定义只计一次；消费者不重复收费但依赖仍在；循环内外次数正确；纯死定义不收费；
有副作用/未知定义不删除；原始与分析 IR 来源清楚。禁止用全局字符串或表达式文本去重。

### C：针对性合同测试和正式入口验证

1. `t=a+b; u=t*c; v=t*d`：a+b 在定义域计一次；直接写两处 a+b 不自动合并。
2. 外层定义与循环内定义：分别按正确次数收费；同名变量及跨分支引用不串线。
3. 整除 mask 可化简；真实尾块、causal、数据相关 mask 保留必要计算。
4. 下标经局部变量间接引用：cache 坐标、访问字节、依赖轴与直接下标一致。
5. 活跃控制/动态形状、未知调用、随机数/atomic 等不能被当作死定义清除。
   包含独立 call operation 的定义，call 只收费一次，外围计算和依赖不丢失。
6. existing source binding、cache、schedule、official capability 合同测试运行一次。
   阶段 ID/数量允许因合法化简改变，必须说明差异；tile 计算量、访问语义、循环与 grid 不能丢失。
7. wheel 构建及隔离安装完成一次；无新增第三方依赖；正式 source 入口不调用 GPU 编译。

### D：冻结测例与交付

183 环境运行 source 正式模型，不重新做全仓 CUPTI：

- GEMM：8192³、16384×4096×8192；最佳预测与已有身份一致 CUPTI 误差 ≤10%。
- MHA/GQA：B1/Hq16/Hkv16或4/S8192和16384/D64，四个最佳预测误差 ≤10%。
- Add 两个大测例：必须继续返回时间，工作量与访存不得退化；已有 +15%～+17% 偏差不在本轮
  强行修成 ≤10%，若数值变化逐项解释。
- 16384³ GEMM：模型可用性回归，不使用原来不稳定 CUPTI 作精度依据。

采用正式源码抽取，不把诊断中改过的 PrimFunc 冒充原输入。不输入 CUPTI 参与模型计算。
若唯一计费和纯死定义处理后误差重新超线，保留真实结果并定位，不退回已知重复收费以求吻合。
调度搜索未穷尽必须继续披露；数值门槛针对搜索结果，不宣称全局最优。

完成后独立 session 复审实现、来源、旧路径退出与验证证据；通过后更新正式架构说明。
不在每个小阶段重复全套扫描。设计审阅后的变更记录放在本文末尾。

## 7. 旧表和旧路径退出清单

- 保留：`KernelPlan.expressions`、表达式 ID、类型、原始操作数和访问叶节点。
- 新增：定义事实和显式引用；统一索引；成本归属与规范化证据。
- 替换：字符串名字 binding → Var 身份/作用域 binding。
- 替换：消费者各自展开并计费 → 语义追溯与成本遍历分离。
- 删除：本轮迁移完成后用于恢复局部定义的重复 name-based 逻辑，不保留自动旧路由。
- 历史 JSON：留作归档；不能从名称猜出新定义表后宣称与新报告等价。
- 不改：TileSight cost 数据和接口、原 runtime/CUPTI 原始记录。

## 8. 有界的后续问题

任意循环间公共表达式提升、任意表达式级 Let、复杂数据相关控制和 buffer SSA 均不是
本轮无限扩张的理由。实际碰到的未支持结构要列出影响及阻塞范围；不能因为它们不是本轮
目标而错误收费为零。暂不推断编译器究竟将每个可复用表达式提升到哪一级硬件执行。

## 9. 独立审阅与实施记录

独立 session `review_variable_table_plan`：DESIGN PASS。已纳入身份优先于名字、已有 call
owner 不重复收费、纯性递归检查三项具体约束。认可保留语义 operand 边及原样低层抽取 API，
不要求迁移所有只读 walker。

### 实施结果与范围校正

- A、B 已实现：结构版本 1.36；变量定义身份、引用表、只读索引、唯一计算归属、控制引用依赖及
  正式入口 TIR Simplify。旧 expression 节点表保留，局部变量 name-based 恢复退出。
- 独立代码审阅提出的控制 token/工作分派引用、纯调用 effect、atomic 参数计算已补齐。
  expression Let 明确 unknown；固定 TIRX 无 LetStmt 构造器，对应真实节点测试明确跳过。
- GQA 的 head 索引和 Add 的 idx 被 Simplify 内联到地址。地址及访存事实保留；不再单独计算死定义。
  沿用现有“地址 ALU 不独立计时”粒度，不把这种省略解释成硬件不执行地址指令。
- persistent Attention 的既有合同没有全部通过。独立 session 使用本轮前的 cache-axis-fix 源码
  与相同 fixture 对照，访问顺序诊断的 23 个三元组和 3 个未解决 periodic loop 完全相同。
  因此本轮不扩展新地址别名证明，也不改测试预期；该限制列入后续问题。
- 九个正式源模型全部返回时间；两组稳定 GEMM 和四组 Attention/GQA 达到本轮 10% 精度目标。
  Add 和不稳定的 16384³ GEMM 按原计划分别处理，不冒充额外精度通过测例。

详细测试、源码身份、wheel、数值及未通过项目见
[实施报告](validation/semantic-variable-table-20260909-cn.md)；独立复审的前后对照见
[复审记录](validation/semantic-variable-table-independent-review-20260909-cn.md)。
