# 通用 actor / loop / selector 周期归属修复计划

日期：2026-09-22。状态：**方案待独立审阅；未实施**。

## 审阅修订 R1（以本节收窄下文原方案）

独立 reviewer 指出：旧 static 周期路线不会自动经过 finite synchronization。下文 D 的“既有门自动兜底”假设撤回；不得仅凭候选注解恢复 static complete。冻结 baseline 的正式 CPU prepare 后已单独验证既有 `build_source_synchronization_plan` 可处理本例：finite expansion complete、synchronization complete、无 unresolved；1924 actions、4107 events、259 generations。此只证明接口可用，尚不授权修改后的周期投影。

拟定的明确后置接线：在 `model/backends/tilesight/periodic.py::schedule_source_dag` 与 `model/backends/tilesight/native.py` 的 native 入口进入 static 路线前，共同调用新的有限授权 helper。不得只检查前者，否则调用者可传入旧 projection 绕过。helper 消费同一 SourceDAG 和当前 parameter/scalar context 的有限同步结果，不修改解释器；要求完整结果，并逐 barrier generation 对照 actor、两个真实 loop 的 iteration coordinates 和 slot：发布 producer(i)→consumer(i)，槽复用 consumer(i)→producer(i+stages)，初始等待只能来自已证明的 bootstrap。再核跨 actor RAW/shared slot-family 对应的异步 completion 及后续读取/释放顺序；complete 本身不是静态 DAG 等价证明。条件不满足时返回稳定 unsupported reason，不能退回两循环静默相加。

本轮候选识别进一步收窄为现有同一个 thread if/else control 下的两个已识别 actor、每 actor 一个真实周期 loop；不扩展 sibling actor 联合。if/else/sibling 判据差异只做审计和边界测试，不重构既有 actor 推断；selector 的 axis identity 和 state proof 可靠性仍修。允许改 periodic/native 的局部门控，不改它们的 cost/composition公式。若有限授权发现静态 DAG 无法覆盖同步约束，暂停而非将其标为 complete。

实施需处理被拒绝 selector 的显式归属：新增内部 selector assessment（成功 proof + 被拒绝 loop/control/reason），保持 `prove_parameterized_selectors` 兼容视图；一组有被拒绝成员时将实际 loop 标 unresolved，不允许过滤失败后以剩余 proof 完成归组。测试应检查 reason 和最终 status。

### R1 接线定案补充

两个后端入口均在既有 device-execution validation 之后、官方成本/旧 static 路线选择之前调用同一 helper；native 即便收到 `periodic_projection` 也重新按当前 source/semantic graph/parameter/scalar context 校验。失败分别返回 `TileSightPeriodicProjection(status="unsupported", _source_pipeline_error=...)` 和 `SourceNativeLatencyProjection(status="unsupported", reason=...)`；禁止把未授权 async 联合拆回串行并声称 complete。不做跨调用全局缓存。

后置 helper 复用原 `build_source_synchronization_plan` → `project_source_event_phases` → `complete_source_phase_instances` → `prove_source_pipeline_data`，要求 identity 一致、sync/finite/data complete、无 unresolved，保留 coverage；这条无成本 CPU 链在冻结 middle bundle 实测成功，总耗时（含重新 capture）8.16秒。memory 实例、读版本和 completion 顺序由既有 data proof 核实，不新写按 barrier 名配访问的证明。

再检查候选联合结构与这些有限证据对应：从 action/source_fact/instance 查实际 actor 和 loop axis；候选轴只检查 selector/slot，不当作另一个时间轴。跨 actor shared read_versions 的实际写/读实例必须属于本对 loop、同轮 slot；发布代的 completion→wait 坐标同轮，复用代 consumer→producer 的坐标差等于 stages。只核有限范围内存在的实例和真实前驱；初始 slot 等待必须由 sync 的合法 bootstrap 证据覆盖，尾部没有后继就不虚造 release。所有源内实例/关键约束保留，不用中间两轮样本代替完整有限范围。

通用 `fold_source_pipeline` 对 candidate+time 双坐标仍拒绝 `nested_async_time_axes_not_aligned`；本轮不改该通用 fold，也不把它的失败忽略后作为成功凭据。新门只为这类已证明 selector/carry 的窄 static 联合路径核身份/轮次/槽与访问正证，未满足其条件就 unsupported。若出现超出该边界的结构，留下 reason，不扩展解释器。

工作目录：`tilesight-gemm-diagnosis-20260922`，冻结基线 `e4f60976be09d8d7bc50c31002b8f8c889af6fa8`。官方 TileSight `7dd2179f0e8f89039cd1296b184750cde759fa5d`。前置诊断见 `gemm-overestimate-diagnosis-20260922-cn.md`。不修改主仓库，不引入主 session 正在处理的 generic 遍历或 S2 访问集合变更；无 commit/push、NCU/CUPTI 或新硬件采集授权。

## 1. 目标与非目标

修复编译器拆分等价 guard 后，同一实际循环的多个 selector 证明不能共同归属的问题；同时补齐联合周期分组的必要防误合并条件。识别来自线程域、真实循环身份、共享数据/同步和状态轮次，不来自 kernel 名称或成本值。

三个概念严格分离：

| 对象 | 身份依据 | 不可用作身份 |
| --- | --- | --- |
| actor | 同一受控词法作用域内、已证明的 threadIdx 参与域；保存每个有序 fragment | stage、slot、selector 分支编号、kernel 名称 |
| semantic loop | `periodic_loop_id` 和对应 `periodic_region_id` | 相同 trip count、stages 或 loop 变量显示名 |
| buffer slot | state carry 的到达值、每轮递推及 `% stages`；selector axis 只枚举候选槽 | thread binding、独立 actor、额外 Work 倍数 |

同 actor 多个 fragment 共享执行身份，但不能移动、合并或删除源操作；同 loop 多个 proof 共享周期身份，但必须保留全部谓词、操作、访问、状态更新和证据。联合多个 loop 是另一层有条件的执行组合，不是把它们改为同一个 semantic loop。

不调整成本、资源参数、缓存、grid/residency、phase Timing 或 GEMM 配置。3302.427094→约2671.962441 µs 是结构恢复后的核对预期，不是优化目标或通过门限；仍余约267.130441 µs 的历史 NCU 残差不在本轮宣称解决。

## 2. 已核实代码缺口

1. `model/graph/periodic_projector.py` 以 `control_fact_id` 收集 partitions，要求 proof 数等于 unique loop 数；middle 的 4+5 个 proof 对应仅两个真实 loop，因此跳过联合分组。fallback 又只保留同 loop 的首份 proof evidence。
2. 同文件目前把相同 `(periodic_iterations, stages)` 作为主要跨 loop 兼容条件。即便删除重复检查，也不能证明独立循环是同一个流水过程。
3. `partition.py` 已有 sibling 相同线程域 fragment 归属规则和 `ordered_actor_fragments`，但 if/else 使用 shared buffer ID 相交，sibling 使用既有 `AccessRelationIndex` 的非 disjoint 判据，两者不一致。buffer ID 相同不是同步或轮次对应证明。
4. `prove_parameterized_selectors` 的候选轴、比较操作数及 candidate 使用检查仍有 `var:<name>` 匹配；当前 canonical value schema 已提供 `bound_axis_fact_id` 和 `SemanticValueIndex.bound_axis_ids`。
5. `_initial_and_step` 当前收集初值/步长的集合，不能据此排除一轮内两个 `state += 1` 或 selector 片段之间的状态更新。重复 proof 汇总必须解决这个漏洞，不能把“同一个 carry ID”误当到达值相同。

## 3. 拟议实现：先证明，后投影

### A. 线程域和片段归属

复用 `partition_thread_coordinates`、`prove_thread_coordinates` 和既有 fragment 有序分组，不另建线程解释器。同一作用域内完全相同的已证明参与域可以指向一个 actor；不把部分重叠域视为独立 actor，不跨不相关词法作用域按坐标碰巧相同而归并。非线程 guard 留作执行条件。

在 `partition.py` 内提取/复用同一共享数据交换筛选 helper，if/else 与 sibling 均消费现有 access relation 查询。`disjoint` 不证明交换；`unknown` 至多允许候选 actor 分类，不授权联合周期。if/else 也须检查实际线程域非空、互斥以及父域约束；对 canonical facts 只按 axis identity，旧 schema 无 identity 时仅保留有明确边界的兼容路径。当前 actor contract 可以保持一个 actor_key 多个 region 的形式，不重写执行器。

### B. 每个 selector 的可靠性

当前 schema 改用 axis identity 检查 candidate 引用，穿过已有 value-definition 引用；名称仅用于没有 canonical 绑定信息的历史 fixture，且要求词法唯一，嵌套同名/歧义拒绝。不得在绑定信息存在但不匹配时退回名字。

对 state carry 证明一轮恰有一个已识别的 `+1` 更新，初值唯一且到达循环；所有待归组 selector 读取该轮相同状态版本，更新位于它们之后。使用 semantic region 的结构顺序和已有访问/carry事实，不用 ID 字典序模拟执行。若出现 selector 之间的状态写入、条件更新、多次更新、未知别名/控制导致无法证明到达值，则不授权这一组共同 slot schedule。原更新操作留在执行图中。

本轮先支持当前“独立初始化、轮内 selector fragments、尾部 unit-step carry”的 producer/consumer 模板。不会引入通用 SSA 构建、符号循环求解或任意状态递推。

### C. 同 loop 证明组：保留成员，不做列表去重

增加内部不可变 proof-group 记录（可放新的 `model/graph/periodic_grouping.py`，不改变公开 capture schema），键是 `(actor_key, periodic_loop_id)`，并保存有序 member proofs。检查：

- 唯一真实 loop/region、actor 归属和候选轴身份；一致的 candidate domain、stages、iterations、carry 和规范化 modulo 关系；
- candidate counts 与相同到达状态相容；不同条件、不同 carry、不同 candidate 轴本轮保守拒绝为同一 selector 组；
- 保存所有 operation/access/control/region/evidence ID；每个 phase 的原有 owner 不变，重叠模板不能重复拥有同一操作或产生第二份 Work；
- 无 proof 的普通操作、barrier 和 state update 仍由完整 loop region 归属，不能用 member proof 的 body 列表代替完整循环。

有效组只投影一次单 loop annotation；汇总所有成员证据，不再取第一个 proof。无效组记录稳定 reason 和全部涉及 loop/proof ID，进入已有 unresolved 路径；不能静默丢掉冲突 proof 后给出 complete。

### D. 跨 actor loop 联合：独立于上面的汇总

从同作用域的 actor groups 寻找候选，不以控制节点相同或 trip count 相同直接授权。此轮只接受明确的一对 producer/consumer actor、每方一个对应周期 loop；多 loop 同 actor、多个可选伙伴、复杂 mixed 角色保守留在未联合状态并说明原因。

联合必须同时具备：

1. 参与线程域已证明互斥，actor fragments 的词法次序和 enclosing scope 相容；
2. 两方 loop 的迭代域、初值/单位递推、slot 序列具有明确一对一轮次关系；本轮仅支持同轮对应，不猜测任意 offset；
3. 既有语义数据关系支持跨 actor 的 producer write→consumer read，并对应同一个槽族；不能只凭同 buffer 名称，也不能把未知访问集合当确证；
4. 源同步协议对相同 barrier identity/slot/generation 建立发布→消费及消费→槽复用的关系，包括本例 TMA completion/arrive/wait 的既有语义事实。同步只靠名称相似、相同 stages 或 buffer shape 不成立；
5. 所有参与 loop 恰好进入一个联合注解，其 scope 不吞入无关 loop；全部跨 actor edge、两个容量3的 buffer token 与 state carries 在后续区域图保留。

实施时优先读取已存在 source calls/primitive protocol、access/carry/value 查询证据，不重新发明同步规则或修改共享访问分析。本模块只能发出源结构联合候选；既有 finite synchronization 和 periodic backend eligibility 仍是最终执行授权门，候选不等于完成的同步证明。若目前管线顺序无法在投影处取得所需证据，先提出局部两阶段候选/验证设计再请 reviewer 确认，不为解除循环依赖而降低条件。

现有 `resolve.py` 在 dependencies 和 pipeline buffers 前调用 periodic projection，这是明确的实施风险：不得在 projector 内递归构建完整 graph。允许局部接线或先行源事实 helper；若必须移动大量 resolve 阶段或修改 synchronization/actor_execution，本轮暂停方案升级，交主 session 协调。

## 4. 文件和范围边界

| 本轮可改 | 本轮不改 / 留待后续 |
| --- | --- |
| `partition.py` 的局部线程域/交换筛选一致性、selector axis 和 carry 可靠性 | S2 的 `access_relations.py`、访问集合 contracts/extractor/queries 及其算法 |
| `periodic_projector.py`、必要的新内部 grouping helper | `actor_execution.py`、`synchronization.py` 正在进行的 generic 前置遍历工作 |
| 必要且最小的 `resolve.py` 接线（如需先重新审阅） | 官方 TileSight、成本/缓存/资源/latency 系数、kernel 名称分类 |
| 新增 focused tests、必要小型结构 fixture、本文及验证记录 | 大范围 schema 升级、全 actor/控制流重写、任意循环/非unit carry 支持 |
| 原四 examples 的 model-only 回归 | 新 NCU/CUPTI、全仓272例扫描重跑、按实测调参 |

if/else/sibling 一致性是本轮要求，但未知访问关系不在本轮强行求精；必须在结果中标明未知/保守拒绝边界，不制造支持率。

## 5. 测试与验收矩阵

先建立失败回归，再实现；结构断言优先于 latency 数值。

| 用例 | 必须验证 |
| --- | --- |
| 单一 stage if vs 多个同条件 if | 同 actor/loop 集合、全部操作和谓词保留；同 Work、slot counts、联合 edges/tokens/finite witness；不要求原始 source ID 相同 |
| 多个同线程域 sibling fragments；对应 if/else | actor 归属、交换判据和操作有序性一致；stage guard 不产生 actor |
| 不同条件/`!=`/不同 carry 或 candidate 轴 | 不当成同一证明；不静默挑一个成功 proof |
| 两个 selector 之间更新 state；轮内两次 unit update；条件 update | 拒绝同一轮 slot 归组或明确 unsupported；状态操作未删除 |
| 两个独立循环恰好同 trip_count/stages | 没有确证的数据/同步/轮次对应时绝不联合 |
| 同 buffer 不相交访问；缺同步；barrier/slot/初值不匹配 | if/else 与 sibling 一致拒绝授权；未知有明确 reason |
| 线程域重叠/运行时条件/嵌套同名轴/变量重命名 | 前三者不误识别；绑定身份不变的重命名保持结果 |
| 一个 actor 下多个独立 loop 或多个可配对伙伴 | 不误归组，不重复/遗漏 Work；超出当前支持范围明确报告 |
| GEMM frozen high/middle facts 和 guarded CPU capture | 两个真实 loop→一个联合注解，2 slot tokens capacity3，A/B→MMA cross edges 和跨轮复用保留；FLOP/bytes/SMEM/phase Timing 不变 |
| GQA/GELU/Sum 原配置 | complete/status、Work、结构摘要及基线 latency 不回退；异常逐项解释，不修改 expected 掩盖失败 |

运行顺序：本地 focused/source-only 测试 → 既有 source binding、actor/sibling/nested partition、runtime periodic occurrence、finite/synchronization/region/backend 单测 → 隔离远端目录 guarded CPU 四 examples model-only 一次 → 可用非硬件完整 pytest 一次（四 examples 若已包含则不另跑）。先报告 targeted 结果，再跑完整 gate；昂贵重复必须先说明。记录基线和 patch diff/hash、TileSight revision、环境、命令、JUnit、耗时、失败/跳过原因。

## 6. 审阅与实施门

1. 主 session 协调另一独立 reviewer 审阅本计划，重点是：状态到达值证明是否充分、联合条件与管线阶段是否可实施、if/else/sibling 边界是否一致、未知是否保守且不会静默 complete。
2. reviewer 通过并处理意见后才写实现；有实质范围/设计变化重新审阅。保持独立 clone，不自动 cherry-pick 主工作树变更。
3. 完成回归后请另一独立 session code review 实际 diff 和原始测试证据；按 finding 修复后复核，不以测试通过代替审阅。
4. 交付补丁/文档供主 session 审阅，不 commit/push，不修改主 worktree。仍余精度差额单独保留，不据本修复声称 model 与 NCU 完全相符。
