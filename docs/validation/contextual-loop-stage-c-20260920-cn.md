# Stage C：逐 CTA 分析后的测试迁移与问题记录

日期：2026-09-20。开始时间：北京时间 17:33:01。

本轮只修改测试及文档，不修改产品，不调整成本，不重新采集 GPU/CUPTI，不提交或推送。此前的代表 CTA 实现见 [max-compute 验证](max-compute-cta-20260920-cn.md)。本轮不是全仓扫描。

## 1. 检查对象

原先十个函数中记录的十三条失败，涉及 S3 结构三项、S4 工作量六项、正式入口一项。旧测试要求固定的 persistent class 名称、合并 phase 数及旧执行次数归属；当前正式路径改为全 CTA 轻量统计、只为最大计算量 CTA 建图。本轮保留原来监测的计数、依赖、覆盖、成本与入口职责，迁移其断言接点。

S3/S4 共享 `tests/persistent_source_fixture.py`：一次真实高层 TIR、source preparation、单次 Work、全域 census，以及一个选中 CTA 的同步和数据证明。正式入口单独执行一次真实 `profile_source`，验证实际成本/调度和公开报告；不以历史 JSON 代替调用。

## 2. 发现并纠正的测试问题

- QK 在 KV 循环中，PV 计算上一轮数据，最后一次 PV 在 KV 循环外。不能用所有矩阵乘的最近循环统一统计首尾。当前分别检查 QK 总数 68、首轮 8、末轮 8、首尾重合 2、中间 54；PV 总数 68、循环外收尾 8，并逐动作求值真实分支。
- 规范化后的循环次数表达式可能移入轴的来源信息，不能继续要求旧 `trip_count_expr_id` 非空，也不能靠 `persistent` 分类标签寻找工作分派循环。
- 新 mutation 测试最初误用 `branch_controls` 属性；实际查询字段是 `branch_controls_by_region`。这是测试实现错误，不是产品无法解析分支。
- 独立审阅指出，摘要失效只证明不能复用旧结果，不等价于九种语义变化都被正确处理。保留真实大样例的身份检查，另以实际消费的小样例承接语义责任，避免九次大图和成本调用。

## 3. 九项变化的实际消费覆盖

下列文件均在 `tests/`。这些检查不只比较摘要，也不要求合法变更必然报错。

| 原检查责任 | 实际消费测试及断言 |
| --- | --- |
| 未知 effect | `test_source_read_broadcast.py::test_unknown_effect_without_access_and_missing_axis_start`：将 operation 的 `side_effect_status` 改为 unknown，即使没有访问清单也不能取得读取复用证明。另有 `test_source_cta_memory_independence.py::test_atomic_or_unknown_effect_never_gets_independence` 检查未知 `access_kind` 不能取得独立 CTA 证明；这两个边界不能混为一谈。 |
| 缓冲槽与复用 | `test_source_pipeline_contracts.py::test_actual_slot_reuse_requires_consumer_completion`：两槽、三槽都可通过；删除真实 reader→overwrite 完成依赖，重新数据证明必须检出冲突。`test_reading_an_unwritten_third_slot_is_not_a_valid_version`：访问未写入第三槽不能取得读取版本。未使用的新 buffer 仅作为身份变化检查，不再声称它是非法第三槽。 |
| 地址变化 | `test_source_cta_memory_independence.py::test_equal_cross_cta_write_conflict`、`test_partial_overlap_is_not_mistaken_for_disjoint`：相同或部分重叠地址必须检出；`test_source_pipeline_contracts.py::test_stride_holes_are_not_a_covering_write`：稀疏地址不能伪装成覆盖写。 |
| 谓词变化 | `test_source_cta_memory_independence.py::test_predicate_relevant_serial_axis_is_enumerated_and_false_tail_skipped`：使用真实迭代谓词，排除常假访问；contextual coverage 检查缺失动作不能冒充未执行分支。 |
| clear_accum 等 payload | `test_ordered_async_access.py::test_dynamic_clear_selects_first_write_then_real_accumulator_reads`、`test_unknown_dynamic_clear_is_unresolved_not_silently_read_write`：按真实状态分别得到首轮 write、后续 read_write；未知值不能静默替代。 |
| 状态 carry / 版本关系 | `test_ordered_async_access.py::test_access_order_retains_read_versions_without_done_to_issue`、`test_different_accumulator_interval_is_not_the_same_ordered_chain`、`test_uncertain_or_different_contract_cannot_discharge_conflicts`：检验实际读取版本和异步访问顺序；不同地址/合同不能解除冲突。原 S3 显式 distance、carry identity 检查也保留。 |
| 父子结构 | `test_contextual_migration_mutations.py::test_broken_parent_child_relation_is_rejected_by_structure_validation`：先确认合法树零错误，再破坏 parent，必须返回具体节点的 `VNEXT_REGION_PARENT_MISMATCH`。 |
| 循环范围 | 同文件 `test_changed_loop_range_is_reexpanded_into_actual_work_occurrences`：一致修改上界 2→3，重建实际工作坐标从 `[0,1]` 变为 `[0,1,2]`；原 contextual 测试保留未知次数拒绝、零次及状态相关上界。 |
| 分派退出条件 | 同文件 `test_changed_assignment_guard_changes_break_and_completed_work_counts`：修改真正控制 break 的条件，完成工作 2→3、退出坐标 2→3、进入次数 3→4；不伪造退出轮工作，不终止其他 actor。 |

## 4. 实际运行记录

183 使用固定 TileOps `95ba6cae78856ec2f610535fde3d44df198d39e8`、TileLang 0.1.12 开发环境、TileSight `48e4158459bee5df830ae4ab7dda541edaa3dc4d`。禁止编译/设备访问，关闭 TileLang 缓存，`V2P_NUM_SMS=132`；仅执行源层模型分析。persistent TIR SHA256：`d636eb7b89fc69285fc8f0e4589133e71d4f5d0ee6d2ef5a47d0502fd397721d`。

- `contextual-c-combined-01.xml`：S3、S4、正式 persistent 入口及 contextual loop/coverage，**60 passed、29 subtests passed、1 failed，420.38 秒，无 skip**。唯一失败是上述新测试字段拼写。正式入口成功，真实同步、计算/访存成本、有限建图及调度各一次；源码身份、132 条 census、唯一选中 CTA 的 owner、公开报告及 composite 故障隔离均通过。
- `contextual-c-local-consumers-01.xml`：**92 passed、4 skipped，8.98 秒**。四个 skip 需要官方 TileSight，安排在远端补测，不能算已通过。
- 三个新范围/退出/结构反例及 contextual loop/coverage：**27 passed，4.11 秒**。
- `contextual-c-consumers-02.xml`：**81 passed、29 subtests passed、1 failed，86.58 秒，无 skip**。S4、三项新循环/结构反例、两槽/三槽复用及上述四项官方依赖测试都通过。唯一失败仍在 S3 新 mutation 的构造：设置表达式次数时未清除已有常量次数，dataclass 正确拒绝二者并存；修正测试为明确替换，不改产品验证。
- `contextual-c-mutations-03.xml`：最后一项 **1 passed、9 subtests passed，91.65 秒，无 skip**。重新准备一次共享真实 source，没有再次执行正式成本分析。
- 三个原 S3、六个原 S4、一个正式入口函数，已按上述分批结果全部通过；原十三条失败不再复现。这是定向迁移验收，不是新的全仓测试结论。
- 正式入口测试耗时 **334.379 秒**（combined-01 的 JUnit 单项时间，包含测试断言/序列化等）；不等同于此前单次模型分析的 317.088 秒。
- `contextual-c-effect-04.xml`：未知 operation effect 的真实消费测试 **1 passed，2.46 秒，无 skip**。
- 独立审阅补测 **42 passed、4 个官方依赖 skip，2.32 秒**；最后一项通过结果及 effect 映射补齐后，`/root/conv_single_iteration_audit` 给出 **Stage C CODE REVIEW PASS**。

XML 保存在仓库外 `../contextual-loop-validation-20260920/`；远端原件位于 `/home/ang.gao/tilesight-preview-20260920-r29R3c/`。批次时间包含测试和一次入口分析，不等于单次 kernel 预测耗时，更不是 GPU 执行时间。

## 5. 尚未关闭的问题

后续更新：用户已批准退出下述两个旧接口，新账本已统一并迁移其有效测试责任，见[账本实施验证](work-accounting-unification-20260920-cn.md)。下文保留 Stage C 收口时的历史状态，不代表当前仍保留旧接口。

旧 `build_work_multiplicity` / `validate_work_multiplicity` 在原 raw persistent 输入上仍有十项 execution-factor 闭合错误；它们不在当前正式 source 调用链，但还有公开导出及测试使用。详见 [独立调用盘点](contextual-stage-c-work-and-legacy-helper-20260920-cn.md)。本轮不删除、不偷偷修复、不以迁走失败断言声称它正确。下一步需要单独决定修复旧合同还是退出不再使用的接口。

本轮定向测试通过也不能表述为全仓、全部环境或全部 TileOps 都已通过。

本轮收口时间为北京时间 17:56，约 23 分钟（含测试修改、各批验证、文档和独立复审）。单项及整批的精确运行秒数以上面的 XML 为准。未 commit/push。
