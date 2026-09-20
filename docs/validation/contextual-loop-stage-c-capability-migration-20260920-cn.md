# Stage C：persistent 正式入口测试迁移记录

日期：2026-09-20。状态：测试修改待独立审阅及主 session 统一安排的最终执行；本文不是新 public-entry PASS。

范围仅为 `tests/test_tilesight_h200_capability_contract.py::SourceOnlyEntryContractTest::test_persistent_attention_reaches_official_native_dag_path`。未修改产品、其它测试函数、S3/S4 或 fixture。合同依据为[代表 CTA 方案](../plans/max-compute-cta-20260920-cn.md)及[C 迁移方案](../plans/contextual-loop-stage-c-test-migration-20260920-cn.md)。

## 1. 已有证据与本次检查

读取仓外 `../contextual-loop-validation-20260920/max-compute-public-01/summary.json`，原始 TIR SHA256 为 `d636eb7b89fc69285fc8f0e4589133e71d4f5d0ee6d2ef5a47d0502fd397721d`。保存结果为 profile/native complete、`static_grid`、`finite_source_order`，132 条 census；选中 CTA 坐标为零。同步、计算成本、访存成本、有限建图、调度各记录调用一次。保存 latency 约 89.8418 µs 仅作为证据观察，不写成测试 expected。

本次仅执行 AST 语法检查、目标文件 `git diff --check`，以及保存 JSON 的状态/字段/计数/聚合算术检查；均通过。没有调用 profile、没有启动 pytest/full suite、没有 GPU/CUPTI。保存证据不能冒充修改后测试已执行，尤其没有替代新 test 的 composite 故障注入和 wrapper 计数断言。

## 2. 旧断言到新断言的映射

| 原监测 | 修改后的监测及边界 |
| --- | --- |
| 真实 factory → PrimFunc → `profile_source_primfunc` | 原真实 API 调用保留；新增 manifest TIR hash 检查。禁 compilation/device 上下文扩至 factory/get_tir，而不只包 profile。 |
| composite 抛错，native 仍 complete | 原 patch、一次调用、unsupported reason、profile/native complete 原样保留；不 mock 主模型返回值。 |
| `persistent_grid`、132 physical CTA、16 个 persistent classes | 新真实 `static_grid` 路线；census 恰 132 行且坐标完整覆盖语义 block-binding/launch 域，无重复。绑定 semantic/schedule/quantity/Work 身份，不制造旧 classes。 |
| logical assignment、subwork、class multiplicities 和 middle 次数 | 不在耗时 capability 再解释旧 class 表。256/512/4352 和边界独立手算由 C 的共享 S3/S4/census 测试承接，须在其审阅中核对；本函数检查 census 完整域、选择及报告聚合。 |
| `class2.*` first/last occurrence、boundary anchors | 不继续匹配旧 occurrence 命名。选中 CTA 的 census phase counts 与实际 workload-owner 实例一一对账；native timing 与全部 owner 的 `(occurrence_id, source_phase_id)` 集及数量完全相同，不能丢边界或重复 owner。L=1/2/4 的独立边界断言归 S3 小 fixture，不另建真实 CTA 图。 |
| 11 个 guarded alternatives、全局 excluded phase | 退出旧分支合并表示；检查实际选中 CTA 同步/data complete 和 instance/timing 对账。上下文互斥及未选分支覆盖由 S3/B1 定向合同承接，不将两个 parity 分支在不同 occurrence 出现误判为错误。 |
| subwork/assignment composition evidence、旧 native region | 用同一选中 CTA 的同步坐标、有限投影、data proof、来源/成本身份和 finite schedule identity 关联；不复造已退出的 persistent region。 |
| periodic best/worst、search config | 检查真实有限 candidate 恰一个、无 periodic projection、II 为 None、search_complete=False；官方 callable/revision 保留。latency 范围有限正值且有序，不锁历史或本次观测数值。 |
| kernel-body complete、digest、JSON | 保留 complete、正值、digest 确定性和 JSON 编码；新增 `selection_policy=finite_source_order_candidate`、结果 periodic II 列表为空。 |

代表策略新增合同：按所有 census 行的累计 FLOPs 最大值选择，并列坐标字典序优先；sync 坐标必须等于选中坐标。报告的 FLOPs 最小/平均/最大及逻辑读写总量与 census 聚合一致；明确同流水假设、不是最大实际 latency 证明、逻辑需求不是 DRAM traffic；不出现旧全 CTA completion summary/classes。零计算量及 bytes 不参与并列选择的独立小反例仍由代表选择单元测试覆盖。

## 3. 重复 gate 控制与最终执行建议

五个 `wraps` spy 观察真实同步、计算/访存成本、有限建图及调度函数，各要求一次；它们调用原函数、不替换返回值。测试不会为 132 个 census 行各建图或绑定成本。

建议主 session 在最终选定的依赖环境集成/全套批次中执行本函数一次，不另启动先验五分钟 public probe。本次保存证据已足够核对返回字段和数值口径，但新加入的 wrap 路径、完整安全陷阱、故障注入和修改后断言仍应由一次真实测试执行验收；若主 session 安排的全套已经包含本函数，不再另跑单测。最终执行前先独立审阅，失败不通过删除断言或改 unsupported/skip 处理。

## 4. 后续真实执行结果

上述执行建议已在本轮完成：183 的 `contextual-c-combined-01.xml` 中，本函数真实执行通过，JUnit 单项时间 334.379 秒。没有复用历史 JSON 作为返回值；禁止编译/设备、五个真实调用各一次、composite 故障隔离、选中 CTA owner 以及 payload/digest 断言全部执行通过。该批总计 60 passed、29 subtests passed、1 failed、420.38 秒，唯一失败属于 S3 测试构造，不是本函数失败。后续补测与 Stage C 独立 CODE REVIEW PASS 见 [汇总](contextual-loop-stage-c-20260920-cn.md)。没有因此重复运行成本分析，也没有宣称全仓通过。
