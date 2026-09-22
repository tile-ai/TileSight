# S1c：已知编译器的全 CTA wait 后发布合同

日期：2026-09-22。状态：待独立设计审阅。实施者：主 session。
不修改扫描中的代码副本；当前45项结束后再更新下一验证批次。

## 1. 取证

固定环境 TileLang 0.1.12 的 `src/transform/thread_storage_sync.cc`：

- 58–118行 `ThreadSyncAfterWaitGroupInserter`：在 SeqStmt 中，每个识别到的
  `ptx_wait_group` 后若没有紧邻 shared storage sync，则插入同步。
- 120–159行限定可识别的语句结构；并非任意表达式或 Bind 都支持。
- 1863行起 `TileLangThreadSync` 先执行上述重写，再做存储冲突规划。
- 1903行 `tl.disable_thread_storage_sync` 为 true 时整个 pass 不生效。
- `tilelang/cuda/pipeline.py` 231–232行默认调用 shared/shared.dyn 的 ThreadSync。

当前真实 compiler 的 `installed_tilelang_digest`：
`642806107c1391b6bf2dad3bce3ea80fb1d2cbec7bcbdf79e9be2f0b2ed1fb71`。
该 fingerprint 已由 capture 基于安装的 Python、共享库及实际加载的 TileLang library 计算，
不是用户填入的版本名字。首版只登记此已核构建的合同，其他 compiler 不自动套用。

`s1b-remaining45-r1/bmm-f16-b2-8192`：中间层有完整 commit/wait；wait limits 为2、1、0，
wait 均在 sequence 的直接 child operation 中，没有线程分支，256线程全 CTA。
没有显式 storage_sync，故当前 CopyGroups 把已等待的 shared 数据仍当成未发布。
capture config 没有禁用 ThreadSync。这里的 publication 缺口是中间 tap 早于该 pass，
不是 wait_group(N) 应被解释为等待全部组。

## 2. 最小范围

仅全 CTA、固定参与集合、显式 commit/wait 的 managed-copy 路径。
分区线程、跨 actor 发布、隐式 copy commit、任意写法的 wait wrapper、本地/私有状态，
以及 storage view 尚未证明的情况，本子集不放宽，后续S3单独处理。

使用该规则需同时满足：

1. 有绑定到当前 semantic_digest 的 capture/execution_selection；compile identity 的
   target为CUDA、compiler fingerprint为已登记构建，配置未禁用 ThreadSync。
   不能只看 `tilelang_version == 0.1.12`。未知 compiler、缺 capture 维持原显式同步合同。
2. 当前 control 为官方 `ptx_wait_group`，在 semantic sequence 中的直接 child；
   提取器还必须以原 occurrence 对象核实 `SeqStmt → Evaluate → Call`：Evaluate.value
   与被解释的 Call 为同一对象，Evaluate 的原 statement parent 为 SeqStmt。
   将该精确结构写入 control.source.details 的 `direct_sequence_call`：schema、
   statement_path、sequence_path、call_identity。Bind、嵌套表达式、wrapper、缺来源均不产生此记录。
   消费查询同时核对 control.source.source_ref、control_identity 与原记录，不靠规范化树猜测。
   finite actor执行已经证明所有 full CTA 成员参加本次动作，limit在现有0..7范围。
3. CopyGroups 本次只完成已提交、被 `wait_group(N)` 覆盖的组。未提交及尚保留的N组
   绝不因此完成或发布。随后仅发布 CopyGroups.completed；pending继续阻止访问和复用。
4. 若下一个语义 child 就是现有显式 shared sync，继续原显式路径，不重复记录推断发布。

这不是 device 逐指令证据，而是已登记 compiler 的 middle-IR 完成合同，必须在报告声明。
不能声称此时直接观察到了一个物理 barrier。

## 3. 接线与解释

- 在现有语义 catalog/编译器兼容查询处集中登记规则ID、fingerprint和适用条件；不按case名选择。
- 不新建 Work、phase、opcode 或第二份字节统计。全 CTA 抽象 wait completion 同时代表
  所有参与线程完成等待及该已知 pass 所保证的共享发布；同步服务时间仍沿用零工作控制合同。
- 复用 `SyncAction.evidence_ids`、`CompletionConstraint.evidence_ids` 和
  `SourceSynchronizationPlan.assumptions`，记录原 control ID、规则ID、compile identity digest。
  原 capture JSON 提供完整配置/版本；报告已有 synchronization payload 会携带这些记录。
  若这些现有字段不能形成可查询的来源链，再补中央 typed记录，不在实现中偷偷丢掉依据。
- 原显式 wait的 done-to-start 与参与线程 frontier 不变；规则只让已完成组的 publication
  状态正确推进。所有访问版本和最终资源顺序检查照旧执行。
- `CopyGroups` 的基本 `wait(N)`/`publish()` 不改变，全CTA规则在同步解释器明确调用它们。
- transfer report 原“requires explicit publication”说明必须同时反映已采用的compiler合同，
  不继续向用户声称发布指令显式存在。保持旧记录无此推断时的原说明。

### 3.1 中央表示与旧记录兼容

在 `contracts/source/transfer_modeling.py` 增加 frozen `WaitPublicationPolicy`：
`rule_id`、`compile_identity_digest`、`eligible_control_ids`。它表示允许使用该规则，
不是已实际执行发布。`TransferModelingPlan` 新增可选 `wait_publication_policy=None`。

- 无 policy 时仍生成 v1；序列化及摘要省略新增空字段，旧 assumptions、digest 和解码保持不变。
- 有 policy 时生成 v2；cp_async selection 的 completion_protocol 明确为
  `explicit_commit_wait_compiler_or_cta_publish`；TMA 不变。仅 v2 + 非空 policy 允许该协议。
- v2 assumptions 明说“eligible full-CTA waits may use the registered compiler publication
  rule; adopted waits are identified by synchronization action evidence”，不声称每个候选都采用。
- `resolve_transfer_modeling()` 只调用一个集中 compiler-policy 查询，根据编译绑定和原
  occurrence 来源产生 policy；同步器只消费该 plan，不另查版本；cost/report 沿用同一
  resolve 与现有 plan 相等性核对。`access_transport_choices` 只选机制，不决定发布。
- 同步执行通过全 CTA、实际完成组非空、且没有紧邻显式同步检查后，才记录采用：
  action/相关 completion edge 的 evidence_ids 添加 `compiler-publication-rule:<rule_id>`、
  `compile-identity:<digest>`，action 本身已有 source_fact_id 和 iteration_coordinates。
  同步 assumptions 仅在实际采用时增加该说明。候选但未执行/未完成组时不添加采用记录。

原结构标记只有语义提取器拥有；policy 只拥有编译器及静态候选准入；同步解释器唯一拥有
实际采用决策。这两个审阅补充不扩大到分区 actor、任意 wrapper 或编译器逻辑模拟。

## 4. 验证

相同中间结构有/无已登记compiler：前者wait后合法消费，后者缺显式发布仍拒绝；
禁用ThreadSync、fingerprint不匹配、stale semantic绑定、非CUDA、非sequence直接wait、
部分线程参加均不采用。已显式sync不重复推断。
wait(N)仍保留N组；访问保留组/未提交组仍拒绝；空commit ordinal不变；零工作且零copy wait
不能增加Work；无序读写仍拒绝；payload来源与assumption可查。

使用原BMM及同类原测例先验证到正式latency；不修改参数、kernel或成本。
四examples、现有copy/同步/数据版本合同回归；实施后独立代码审阅。
