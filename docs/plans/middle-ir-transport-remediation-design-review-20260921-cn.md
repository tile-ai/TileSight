# R2 传输接受合同修正：独立设计审阅

日期：2026-09-21。对象：[修正方案 v0.4](middle-ir-audit-remediation-plan-20260921-cn.md)，仅审 R2a/R2b；R1 由另一份审阅负责。保留 v0.2 首轮意见及本次闭合记录。

结论：**R2a DESIGN PASS：v0.4 已闭合两项设计修订，可按该范围实施。R2b 仍未获产品接线授权。**
本结论只通过 R2a 设计，不是实现 CODE PASS，也不表示 actual transport 支持已经恢复。R2a 不依赖 Stage A 先通过。
本次只更新审阅文档，没有修改产品、测试、运行新实验或 GPU。

### v0.4 复核闭合记录

- **R2-DR1 已闭合。** 第 3.3 节指定内部 `transfer_requests.py` 为属性判断的单一所有者；有限 walk、旧 annotation periodic、native（含 supplied projection）均受约束，检查位于选路/消费之前。context digest 和 phase coverage 明确不替代当前策略核验；多 CTA/执行类必须覆盖当前消费范围。第 5 节已纳入 periodic/native 修改范围。
- **R2-DR2 已闭合。** 第 3.3 节明确复用 `region_enabled`/`condition_truth`、整数绑定和 quantity resolver；仅明确 False 或已证明 zero-trip 豁免，未知保留未完成；不引入新有限解释器、不用 observable_work 替代可达性、不把 candidate 全树设 unknown。静态 managed 集合不得决定 mixed、wait 或 commit 权限，entered/inactive 证据规则保留。
- **验收已补齐。** 旧 periodic 全覆盖和 supplied complete projection 负例、inactive managed 与 active 非 managed async 的组合正例、inactive emit/独立 arrive/普通 copy，以及常量、绑定条件、zero-trip 均在第 3.3 节明确列出。已有四个反例和四代表分层回归继续适用。

剩余工作是按这些合同实施、针对性测试及独立代码审阅，不需再为同一设计问题增加额外探针。下文第 2、3 节保留首轮 v0.2 的问题推导，已由上述修订闭合，不代表仍有未决设计阻断。

## 1. 已成立的方案选择

v0.2 正确地区分属性请求、逻辑 Work、实际编译事实和成本消费。将实际执行到的未证明 emit_arrive/managed-copy 请求阻断，可以先消除旧实现的错误 complete，不依赖来源探针通过。

以下边界可直接保留：

- 保存原请求和 leader_scope_threads；缺省与显式值分开，不把 expected==1 当实际 arrival 证明。
- 不生成猜测的 arrival/cp_async_issue，也不将 unknown 改称普通同步 copy。
- 保留语义操作、逻辑访问和 Work owner；同步未完成不等于需要从语义树删掉工作。
- 独立显式 arrive/wait 的 TMA、普通 copy、非 managed `T.async_copy` 沿原合同处理。
- 自动 WS GEMM 的暂时 unsupported 明确登记；四代表例的手写 GEMM/GQA 不因这个属性合同被一概禁止。
- R2b 继续依赖原来源验证方案，不复制 TileLang 选择启发式、不按 kernel/形状路由、不提供任意手填的“可信”产品字段。

## 2. 首轮修订项 R2-DR1：有限同步之外还有旧周期成本入口（v0.4 已闭合）

仅在 `synchronization.py::execute_actor` 中对执行到的请求抛出未证明错误，不能实现 v0.2 的“成本入口不得越过同步未完成”。

现有调用链存在两个不同分支：

| 入口/条件 | 实际路径 | 单改同步 walk 是否足够 |
|---|---|---|
| `periodic.py:551` 的 uncovered 非空 | `bind_official_pipeline_costs` → 有限同步 → 事件/数据证明 | 对 fresh 绑定足够；还要保持 class/context 覆盖 |
| 请求全位于既有 periodic annotation 内，uncovered 为空 | `periodic.py:610` 直接绑定 phase operation/memory costs，再 `_schedule_loop` | 不足；没有调用新的有限同步拒绝点 |
| `native.py:3230` 消费周期结果 | 检查 context digest 和异步 phase 覆盖 | phase 覆盖不证明 actual completion |
| `native.py:3195` 使用调用者传入的 periodic_projection | 可直接消费 `_source_pipeline`，不重新 schedule | 仅 source/context hash 不能表示当前接受策略已核验 |

`synchronization.py:873` 的 context digest 包含语义、graph 和参数，不包含接受策略版本。若请求字段保留原样，旧 complete 对象的 context 可能仍匹配；不能将 hash 相同等同“已经通过本轮修正后的接受合同”。这里不要求设计通用缓存迁移，只要求相关消费入口重新执行当前请求边界检查。

应在计划中补明：

1. R2a 的请求接受判断必须成为有限 pipeline、旧 annotation periodic 和 native 消费（含 supplied projection）共同遵守的前置条件；检测到相关请求时不能仅因 phase 已覆盖就放行。
2. 复用现有值/执行上下文与 inactive 覆盖依据；不为每个下游复制一份属性解释规则，也不新增 overlay。具体内部函数名不是审阅门槛，但规则应有单一所有者。
3. 普通 operation/memory Work 或局部成本诊断可保留；禁止的是将未证明协议包装成完整 schedule/whole-kernel latency。这样不误删逻辑工作量。
4. 分 CTA/执行类的接受结果必须覆盖当前实际消费范围；一个代表 CTA 的 inactive 不能豁免另一执行类中的 active 请求。

最小验收补充：已有四个小反例之外，增加一个“相关请求全部在 periodic annotation 内”的入口反例，以及一个 native 传入旧/预构造 complete projection 的反例。两者均不得绕过拒绝；无需全仓扫描或新编译实验。

## 3. 首轮修订项 R2-DR2：inactive 不误拦不能只落实为延迟一次 raise（v0.4 已闭合）

v0.2 要求“已经证明不会执行的操作不触发错误”是正确的，但实现有两个现成陷阱。

第一，`analysis.py:95` 对整个 bundle 的 candidate actions 做 `any(requested_completion_semantics == "unknown")`，将 source assessment 置 partial；`native.py:3216` 随后可直接拒绝。
因此不能通过在 extractor 把所有相关 candidate 全局改成 unknown 来补上 DR1 的成本缺口。这会在执行覆盖生效前拒绝 inactive 请求。
现有字段名是 requested completion，可以保留请求性描述；实际拒绝应由带当前执行上下文的接受合同负责。若实施另选表达方式，仍必须证明不触发这一全树副作用。

第二，`synchronization.py:113` 的 `self.managed_copies` 是静态全树集合；它还被用于：

- `:428` 拒绝显式/隐式混合协议；
- `:502` 选择 wait limit 的接受范围；
- `:507` 允许 commit；
- `:366` full-CTA pipeline 接受、`:814` 入口选择和报告 assumptions。

即使把未证明请求的 raise 放到 walk yield 之后，死分支里的 managed-copy 仍可使另一条实际执行的非 managed async_copy 被 `:428` 当作混合协议拒绝；反过来也可能改变 wait/commit 允许范围。
静态请求集合可以帮助选择检查入口，但不应授权实际协议、修改组成员或断言执行中的 mixed 状态。

应在计划中补明：

1. 区分“语义树中存在请求”和“当前上下文确实执行请求”，所有影响协议接受的旧静态集合使用点均需检查；不是只移动新增错误的位置。
2. 至少复用已支持的常量分支、绑定值分支与 zero-trip 证明；对于不能证明 inactive 的情况保留未完成，不能由没有生成 action 反推不会执行。
3. 保持原 inactive provenance；`pipeline.py:204` 的“某次 entered 不能被另一次 skip 擦掉”规则不可削弱。`observable_work` 是可观察性/DCE 查询，不是执行到达性证明，不能替代它。
4. 不要求 R2a 支持新的线程分区/运行时控制种类；但现有值解析已经证明 inactive 的范围，必须在相应支持入口中保留。

最小正例应包含“inactive managed 请求 + active 非 managed async_copy 的合法 wait/barrier 协议”，不能只测死分支孤立请求；另测 inactive emit_arrive + active 独立 arrive TMA/普通 copy，以及 zero-trip 请求。
与 DR1 的 annotation periodic/native 入口组合覆盖，确保没有用全树拒绝弥补成本旁路。

## 4. 属性保留与 R2b 边界

leader_scope_threads 保留在现有 primitive arguments 的方向可行。固定 TileLang 当前 public 参数要求正的 32 倍数整数；v0.2 允许借现有表达式接口保留非字面量，只能视为保留输入事实，不是扩大已支持编译合同。
R2a 不需要求值并兑现它；malformed 输入仍可有明确解码错误，这与“合法但 inactive 的请求不误拦”不是一回事。

R2b 仍没有来源关联通过证据，故本审阅不授权任何实际传输/arrival 产品接线。尤其不能：

- 将旧 automatic GEMM 的一次正确 descriptor lowering 外推到全部 emit_arrive 请求；
- 使用 bulk/descriptor 选择规则的本地副本恢复支持；
- 以 origin probe 进程成功、存活标记数量或 JSON/context hash 代替完整来源验证；
- 因 R2a 已有统一请求检查就直接添加可由调用者手填的 confirmed transport。

两个执行边界已在 v0.4 补明并通过本次复核；继续顺序为 R2a 实施与针对性回归 → 独立代码审阅。与 R1 共用的 `synchronization.py` 按方案顺序修改。
R2b 的来源探针标准修订和阶段验收独立推进；仅对获明确授权的关联范围，后续再审产品接线方案。

## 5. 审阅范围和实施授权判断

首轮完整阅读 v0.2，并沿 `analysis.py`、`synchronization.py`、`pipeline.py`、`periodic.py`、`native.py`、`source_pipeline_costs.py`、`source_pipeline_classes.py` 的相关接受与消费路径只读核对；本次完整读取 v0.4，逐项复核两个修订项的闭合。
本次不重做旧反例、四代表扫描或 Stage A 实验，也不评估 R1 的实现细节。

两个修订项均已闭合，没有剩余 R2a 设计阻断。当前 **R2a DESIGN PASS，可以实施 v0.4 限定的接受边界修正**；不授权扩大到新的控制流支持或猜测 actual transport。实施结果仍须针对性回归和独立代码审阅。**R2b 仍未获产品接线授权。**
