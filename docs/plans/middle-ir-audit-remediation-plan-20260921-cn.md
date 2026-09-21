# 中间 IR 审阅问题修正方案

日期：2026-09-21。版本：v0.4。R1 已通过[独立设计审阅](middle-ir-audit-remediation-design-review-20260921-cn.md)，实施验证见 [R1 记录](../validation/middle-ir-actor-remediation-20260921-cn.md)；R2a 也已通过[专项设计复核](middle-ir-transport-remediation-design-review-20260921-cn.md)，尚未实施。R2b 仍未获产品接线授权。

依据：[代码审阅汇总](../validation/middle-ir-code-audit-summary-20260921-cn.md)。范围仅为 AV-1、AV-2、SY-1、SY-2 四项已证实问题，不扩展为新一轮通用解释器重构。

## 1. 目标和不变的边界

继续以 LowerTileOp 前的中间 IR 提取结构、语义、逻辑地址和工作量。同步和实际搬运方式必须与官方 lowering 相符；不从 CUDA 文本、PTX 文件或二进制提取，不运行 NVCC。

修正分两组，允许分步验收：

1. **R1：actor 全片段执行与状态。** 可直接在现有语义树上修复，先实施。
2. **R2a：消除未证明传输请求的错误接受。** 仅阻断两种新增请求路径，不禁止独立显式 arrive 的 TMA 或普通 copy。可以独立实施。
3. **R2b：恢复有编译事实支持的传输路径。** 依赖可靠来源关联；现有 Stage A 未通过，不以请求属性充当证明，不提前宣布可接线。

不按 kernel 名称或算子类型处理。工作量仍归原 Phase 所有，不按线程或展开后的指令再计一次。不改变 TileSight 成本数据、驻留策略或 DAG 调度算法。

全部工作留在 `experiment/middle-ir-semantics`；正式仓库、旧实验记录不变。本方案不包含 commit/push 或 NCU/CUPTI 重采集。

## 2. R1：统一 actor 的执行片段视图

### 2.1 问题与选择

现状将同一线程域的多个片段连起来执行，只在首片段前初始化通用标量写，因此中间的写被遗漏。同步解释与 CTA 工作量统计各维护了一份这个逻辑。

不采用“每进入一个片段就重新初始化所有先前写”：它会覆盖上一片段产生的状态，也会错误提前执行依赖上一片段的更新。

采用一个小型的共享执行视图，在原语义树上按结构顺序列出：

```text
通用状态操作（只更新该 actor 的私有标量状态）
actor 片段（沿原树解释，保留循环和分支）
通用状态操作
下一个 actor 片段
```

这是现有树的只读视图，不建第二棵树，不改 region ID，不为通用操作复制 Phase 或同步动作。

### 2.2 视图接口和顺序规则

实现放在 `model/graph/actor_execution.py`，由同步解释器与 CTA census 同时使用。内部冻结记录可形如：

```python
ActorExecutionStep(kind, source_id)  # kind: "fragment" 或 "state_operation"
actor_execution_steps(semantic, graph, fragments, *, state, index=None)
```

该记录是内部遍历辅助对象，不增加公开 JSON schema。原分区合同 `WarpSpecializedActorPartition` 和语义事实 ID 继续作为权威输入。

规则：

- 同一 actor 的片段必须有相同参与线程域，片段之间必须存在可证明的结构先后关系。不能只按数字 ID 或遍历序号猜测可执行顺序。
- 结构先后不证明祖先控制已经执行。片段根以外的执行上下文必须已由既有调用者兑现或证明可省略；未兑现的时间循环、非线程条件明确不支持。片段内部的循环/分支仍由原递归 walk 执行，不受此限制。
- 用现有 `semantic_region_precedes` 和祖先关系确定操作位于哪个片段之前/之间；preorder 仅用于对已证明顺序排序。
- 通用操作仍由 graph 中的 `actor:generic` 归属确定。第一轮只复用现有支持的无条件、非时间循环内通用状态操作，不展开新的跨 actor 循环或分支合流。
- 每个有关的通用操作，在一个 actor 的执行视图中最多应用一次；发生在最后片段之后且无后续该 actor 消费者的更新不提前应用。
- 具体哪些定义或本地整数标量需要跟踪，由现有 `FiniteScalarState` 的依赖闭包决定。普通 tensor 数值不进入标量解释器。
- 消费者先创建自己的 `FiniteScalarState`，将其传给共享视图；共享逻辑只读其 tracked buffer/definition ID 与 by-operation 关系来选择有关状态操作，不执行 apply、不修改 state。同步和 census 不各自维护一份相关性规则。
- 若有关状态写处于未支持的条件/时间循环，或无法证明与片段的顺序，返回明确的解析未完成原因；不能悄悄略过。
- 本视图不吸收通用同步操作或共享数组写入成为“私有状态初始化”。此类跨域语义仍按既有合同处理；若现有消费链不能解释，保留明确的不支持，不能借新视图放行。

`state_operation` 仅调用现有状态更新；`fragment` 仍调用各消费者已有的递归 walk。状态更新在片段遍历之间按需发生，不能先把全部步骤执行一遍再遍历片段（同步 walk 是生成器，尤其要保持惰性执行顺序）。

### 2.3 工作量与同步消费

- `model/graph/synchronization.py` 删除重复的“仅首片段前”初始化选择逻辑，按共享视图遍历。通用状态操作不新增 issue/completion、不清空 pending copy/提交组、不重建 actor 状态。状态写继续进入已有 `state_writes` 和 before-state 查询序列。
- `model/work/cta_census.py` 使用相同视图。通用操作的逻辑工作量仍按既有通用归属统计一次；为多个 actor 更新私有状态不额外累计 Work。
- 单个完整 CTA、单片段 actor 的既有路径必须保持；不额外对每个 CTA 建图，不增加 GPU/编译步骤。
- 不重写值解析器；AV-1 已证明静态值解析是正确的，修复对象是消费它的执行顺序。

### 2.4 嵌套线程域细分

分区细分必须以同一 actor 的全部片段为单位决定。

第一轮选择简单且明确的策略：**多片段 actor 保持已经证明的整个参与线程域，不单独细分其中一个片段**；单片段仍允许原有纯嵌套 if/else 细分。

这不是把内部 if/else 当成所有线程都执行：内部线程条件保留，由现有 walk 判断参与域。现有消费者不支持非均匀工作时，应明确不支持，不能扩成逐线程成本模型。

返回分区时核对：同 key 的片段域一致；不同独立 actor 的域不因此次细分而重叠。若出现非法分区，不返回空分区假装普通 CTA 路径。共享 prefix/suffix 不复制；不移动循环边界。

## 3. R2：请求属性不再自动生成实际协议

### 3.1 接受合同

四件事必须分开：

| 信息 | 来源 | 能否直接形成同步事件 |
|---|---|---|
| 希望使用何种 copy、是否自管 commit、是否请求 emit_arrive | 中间 IR 属性 | 不能 |
| 逻辑访问范围、字节数 | 中间 IR 的访问事实 | 用于 Work，不证明实际 async |
| 实际 ordinary / async / mixed，以及实际 arrive | 同次官方后续 IR，经关联确认 | 可以，满足参与域和位置合同后 |
| 最终 Phase Timing | 原 Work 与官方 TileSight 成本消费 | 不负责反推协议 |

`leader_scope_threads` 保存在现有 primitive arguments 中，不丢失、不按 actor 名称推断。缺省值与显式值分开保存；允许通过现有表达式接口保留非字面量，但在实际参与者求值前不能假装已知。`emit_arrive` 表示请求，不能由 `expected_arrivals == 1` 反推出一次实际到达。

bulk1D 的输出 `tma_store_arrive` 不等于读取侧 mbarrier arrival。managed-copy 标记不证明 injector 已将它变成异步访问。

### 3.2 R2a：收窄错误接受，不删除逻辑工作量

本轮可先修正不依赖来源关联的接受边界：

- 在实际执行到的 TMA 操作请求 `emit_arrive=1`，而没有认可的编译证明时，明确返回 bundled-arrival 未证明；不能仅忽略属性、仍声称同步完整。
- managed-copy 请求执行到时，同样明确返回实际完成语义未证明；不生成 `cp_async_issue` 或将它加入提交组，也不擅自当成普通同步 copy。
- 值解析已经证明不会执行的操作不触发此错误；不在初始化时对整个语义树做一刀切拒绝。
- 属性仍由 extractor 保存；逻辑访问与 Work owner 不删除。请求字段可以继续表示“请求 cp_async”，但不能同时被当成已确认完成语义；成本入口不得越过同步未完成直接接受它。
- 普通 copy、独立显式 arrive/wait、既有非 managed `T.async_copy` 合同不因此改变。这不是“全部 TMA 不支持”。
- 保留 `leader_scope_threads` 的显式值，缺省保持缺省；它在本轮不用于构造一个猜测的到达次数。

已做只读影响核对：四个代表例中的手写 WS GEMM 与 GQA 使用独立 arrive；GELU、Sum 未见两种请求属性。因此不应受本收窄直接影响，仍须实际回归核实。已有自动 WS GEMM 诊断例确实依赖 `emit_arrive`，可由 complete 转为有解释的 unsupported，登记为 R2b 恢复目标，不能当作无关回退隐藏。

证据口径：已存公开 GQA IR 为 D64/sm90，r3 四例 GQA 是 D128/sm90a。后者只读核对固定 builder 与结果，不把前者的 IR 当成后者同次编译证据。正式回归使用 r3 的精确 case 配置。

R2a 验收是“错误不再被当成完整”，不是“所有 managed/自动 WS 路径已经支持”。必须同时有独立 arrive 的 TMA 和普通 copy 正例，不能只增加拒绝测试。

### 3.3 R2a 的统一接受入口与 inactive 证明

在 `model/graph/transfer_requests.py` 集中实现内部判定，不新增公开 schema：

```python
request_gap(operation) -> str | None
unproved_transfer_requests(source, *, parameter_bindings=None,
                           scalar_buffer_values=None) -> tuple[tuple[str, str], ...]
```

属性解释仅由 `request_gap` 负责。有限同步 walk 在实际 yield 出操作后调用它；periodic/native 入口则用后一函数检查当前消费范围，**在选路以及接受调用者提供的 periodic_projection 之前**检查。旧 annotation periodic 路径即使不调用有限同步也不能绕过检查，context digest 或 phase coverage 不替代当前策略核验。直接 finite cost 入口仍通过同步检查，局部 Work/成本诊断可以保留，但不能包装成完整流水或完整 kernel latency。

inactive 过滤复用现有 `SourceSemanticIndex.region_enabled` / `condition_truth`、`resolve_source_integer_bindings` 与已有 quantity resolver。只有明确 False 的分支证明才豁免；True 可能含未知，不能据此证明已执行。zero-trip 沿用已有祖先 axis.extent 为零的规则；符号量用现有求值器，不能证明零则不豁免。不调用 observable_work 代替可达性，不新增状态或循环解释器。

当前消费包含多个 CTA/执行类时，接受判定必须覆盖该范围；不能由某个代表 CTA 不执行请求而豁免另一类的请求。保留已有 entered/inactive 覆盖检查，不能由未生成 action 反推不会执行。

不将 extractor 的全部 candidate completion 改成 unknown：当前 source assessment 对全树 unknown 会提前拒绝已证明不执行的分支。保留 requested 字段并在消费时应用本节检查。

同步器的静态 managed 请求集合只能提示检查入口，不能再决定实际 mixed 协议、wait limit 或 commit 权限。逐一审查这些使用点，防止死分支请求改变实际执行的非 managed async 协议。空提交组仍按既有 CopyGroups 合同处理，不靠静态请求存在性授权。

必要验收补充：

- 请求全部处于旧 periodic annotation 内仍不得绕过；native 传入旧的 complete projection 仍重查。
- inactive managed 请求与 active 非 managed async_copy 的合法协议共存不误拦。
- inactive emit_arrive 与 active 独立 arrive TMA/普通 copy、常量或绑定分支、zero-trip 请求不误拦。
- active 或无法证明 inactive 的请求给出具体 operation ID 和原因；不借删操作、删依赖或改变 assessment 使其通过。

### 3.4 R2b：依赖已有编译事实方案，不建立第二套选择规则

复用 [编译同步补充方案](middle-ir-compiled-sync-plan-20260921-cn.md) 的来源验证和中央合同安排，不在 R2 另建并行 overlay。

但该方案第 6 节“原 source-only 模式按 managed 请求继续建模”的描述，**不能用来豁免本轮新增错误接受路径**。本轮属性驱动的增量必须接受修正；旧实验数值保留为历史证据，不作为继续误接受的理由。

R2a 之后的独立恢复工作顺序：

1. 核对四个代表例哪些依赖新属性路径，登记将受影响的具体调用/属性；不重新扫描全仓。
2. 解决来源探针的布局对象比较/检查点保存问题，明确自由变量绑定与检查点完整性。先说明比较为何失败，再修探针；不能删 `layout_map`、忽略同步或只比较打印文本。
3. 通过关联验证后，使用同一份实际传输记录决定同步协议和成本入口。只有一部分范围通过时，只授权该范围接线。
4. 实际 ordinary copy：保留逻辑 Work 和普通完成语义，不加入 async 组；实际 async 才进入提交/等待协议。TMA 仅计入实际存在且归属明确的到达事件。无法确认或同一逻辑操作 mixed，明确报告未完成，不静默退回请求语义。

未知时拒绝是错误保护，不等于完成正向支持。**不能仅把四个代表例或整个 TMA/managed-copy 路径全部拒绝，就宣布 R2a 验收通过；也不能用 R2a 的通过宣称 R2b 已完成。**

如果来源验证依旧不能成立，R2b 停在有证据的实验结果与方案修订；R1/R2a 可独立验收，四项错误可以被消除，但实际传输的新增支持尚未恢复。不能在 probe 未通过时新增可任意手填“已确认”的产品字段来绕过证明。

## 4. 分步验收与独立审阅

| 步骤 | 最小验收目标 | 不应做的重复工作 |
|---|---|---|
| 设计审阅 | R1 的顺序与唯一计费闭合；R2a 接受边界、R2b 前置条件清楚 | 不以更多无关反例拖延设计 |
| R1 实施 | AV-1 真实 TIR：同步与 census 均得到 2，不能改成统一拒绝；AV-2 不产生重叠独立 actor | 不跑全仓 |
| R1 回归及代码审阅 | 下述针对性测试；四代表例一次；独立检查实际代码及计费 | 审阅不重复整套相同测试 |
| R2a 实施 | 四个审计对照不再按请求错误 complete；inactive 请求不误拦；独立 arrive 的 TMA/普通 copy 正例通过 | 不跑全仓，不做临时可信字段 |
| R1/R2a 合并回归及审阅 | 针对性测试和四代表例合并一次；自动 WS 新的不支持原因列明；独立代码审阅 | 两组并行修改不同模块时不各自重跑同一四例 |
| R2b 来源验证 | 修订后的探针标准先经独立审阅；真实 ordinary/async、bulk/descriptor TMA 与代表例关联明确 | 不在关联失败时先做产品接线 |
| R2b 接线及代码审阅 | 四个审计对照的实际协议正确；获得证据的正例可消费；四代表例无未解释退化 | 不改 TileSight 模型/系数来保数值 |
| 后续合并验证 | 相关合同测试合并跑一次；恢复工作审阅通过后全仓模型扫描一次 | 本轮 R1/R2a 不提前重复全仓，不重采 NCU/CUPTI |

R1 针对性测试仅围绕已证实缺口：

- 两片段间 `state = 2`；间隔更新 `state = state + 1`（必须依赖前片段值）；三个片段保证更新不重复。
- 通用状态在多个 actor 中应用，逻辑 Work 仍只计一次。
- 原单片段嵌套分区、同域片段带嵌套子条件，以及原跨片段 copy pending/issue 顺序。
- 不可证明的条件/循环内通用状态写明确未完成，不借忽略写回旧值。
- 同步 state_writes/before-state 重放与 census 一致，原树与 operation/region 身份不改。

R2a 对照沿用现有四个小反例和已有实际 IR，在当前修正的解析入口各运行一次；R2b 后续使用修订探针。不扩充为逐 kernel 定标。

四代表例基线（µs）：GEMM 2356.0859203220186；GQA 856.0179174004867；GELU 71.2313904761905；Sum 36.0492。比较 semantic/work/sync/native 分层状态，不能只比较最终数字。无事实变化时 Timing/依赖/Work 不变，数值容差沿用旧方案；若真实编译事实证明旧数值有误，列出具体事实变化并独立审阅，不能为了保值忽略真实事件。

## 5. 文件范围、证据与耗时

实施记录：R1 已完成并通过独立代码审阅；R2a 实施、145 项合同测试和四代表回归已完成，详见 [R2a 验证](../validation/middle-ir-transport-remediation-20260921-cn.md) 与 [独立代码审阅](../validation/middle-ir-transport-remediation-code-review-20260921-cn.md)。R2b 来源验证未通过，未接线。以下保留原文件范围约定。

R1 拟修改：`model/graph/actor_execution.py`（新内部共享视图）、`partition.py`、`synchronization.py`、`model/work/cta_census.py`、对应测试和验证文档。不改 Work schema、公开报告格式或值表达式词表。

R2a 拟修改 `catalog/tma.py`、`catalog/async_copy.py`、`semantics/extract.py`、新增内部 `graph/transfer_requests.py`、同步入口接受判断、`backends/tilesight/{periodic,native}.py` 入口检查及相关测试；与 R1 同改 `synchronization.py` 时顺序应用，不允许两个实施者同时覆盖该文件。同步未完成必须阻止成本消费，必要时在既有成本入口补合同断言，不引入新路由。

R2b 的编译捕获和中央合同继续归已有补充方案；通过来源实验后再细化实际字段和产品修改清单，另行审阅。当前只确定必须保存请求属性、实际语义及来源，并保证下游唯一消费。

以 [审阅冻结清单](../validation/middle-ir-code-audit-input-20260921.json) 为修正前基线，不覆盖该清单或旧反例。每组保存新文件摘要、测试命令/结果、耗时、远端环境及已知 preview 兼容覆盖；不声称整个远端安装与本地 wheel 一致。

逐例记录 lowering、建树/工作量、TileSight 分析和总耗时；测试仅有总耗时时明确标注，不能混为 kernel 执行时间。无关历史路径清理、性能校准和其余未支持范围列后续工作。
