# 第 1 步访问与工作量实现独立审阅

日期：2026-09-10。独立 session：`review_gqa_stage1_design`。

## 当前结论

**CODE PASS：第 1 步实现通过独立审阅，可进入第 2 步设计。**
无界展开状态求值的代码问题已修复，五例冻结重放 v3 已完成。
独立检查确认预测时间与逐 phase 成本未回退；两例完整 JSON 因预期的结构变化不完全相等，
差异及原始失败标记保留，见后文。不将结构变化静默改成“原输出完全一致”。
这不是新版 GQA 完整流水验收：当前没有 periodic region，异步完成关系仍待第 2 步。

## 首轮阻断及修复：区域查询提前调用完整状态求值

五例冻结重放的首个 TopK 长时间无输出。独立短诊断只执行 decode、origin 重建和
`resolve_schedule`，没有重复整个五例测试，确认时间消耗在 TileSight 之前。

`AccessRelationIndex._form` 在检查允许的表达式种类前，对任意索引调用
`WorkloadValueResolver.evaluate`。TopK 的索引涉及状态读写与条件，导致
`_form → evaluate → _read → region_disabled` 递归展开大量状态求值。
这超出了设计中“有限仿射查询”的范围。

独立诊断结果：

- TopK 仅 46 operations、120 accesses、693 expressions、87 actions；不是超大事实树。
- 对 AccessRelationIndex 内部 resolver 的调用设置只读诊断预算，20,000 次 evaluate 在
  2.3 秒内耗尽，停止点仍在 `resolve_schedule` 的 dependency projection。
- 同一进程级诊断只让区域查询使用字面量，再交给原有 `_form` 的 typed
  definition/add/sub/constant-mul/block/input 分支处理；未知状态不求值。
- 同一 TopK 的 origin 重建与解码约 0.84 秒，`resolve_schedule` 约 2.25 秒完成，152 edges。
  该诊断没有写产品代码，也不是正式修复后 gate。
- 重复 AccessUseIndex 构建在预算 profile 中约 0.75 秒，不是数分钟停滞的主要原因。

最小修正要求：区域查询不调用任意 memory-state evaluator，严格执行已批准的有限仿射合同；
不支持的状态表达式返回 unknown，保留依赖。真正计算工作量的值求解器不修改。
补充测试证明区域关系不会递归求值数据状态；修正后重跑新访问测试、本例事实检查和已计划的
冻结重放。不能用跳过 TopK 或取消验证解决问题。

修订后的 `access_relations.py` 已不再构造或调用 WorkloadValueResolver。
`_form` 仅处理 literal、definition reference、add/sub、常量乘法、block/input 符号；
memory-state 表达式返回 unknown，不改工作量值求解器。
新增测试将 WorkloadValueResolver.evaluate 替换为立即报错的函数，仍能完成合法区域查询，
并验证状态索引保持 unknown。独立运行访问测试：**11 passed，0.71 秒**。
本项代码修复通过；完整运行时间回归由 v3 重放确认。

复审 v3 已全部产出，TopK 不再停滞于区域查询；没有跳过其测试。

## 审阅范围与基线限制

本次仅审阅第 1 步申明的七个产品文件：新增 `access_relations.py`，以及
`semantic_extractor.py`、`phase_projector.py`、`dependency_projector.py`、
`vnext_schema.py`、`branch_partition.py`、`source_work.py` 的对应调用点。
同时检查 `tests/test_access_relations.py` 与历史事实重放工具。

仓库工作树原已有大量未提交工作。没有完整的第 0 步最终 src 副本，不能声称拥有完整的
逐行 Stage0→Stage1 diff。本次用前一轮审阅已读过的代码、Stage0 审阅记录、当前指定调用点
和定向测试审计，不把其他 dirty 文件算作本阶段新增实现。

## 设计合同的实现情况

| 项目 | 检查结果 |
|---|---|
| 访问位置统一查询 | action、phase origin、dependency 和 validator 使用 AccessUseIndex，不靠名称定位九个 header。 |
| 定义引用不转移执行 owner | 直接 load 遍历遇到 definition reference 停止；已有 operation owner 保持，测试覆盖较早 load 被后来 loop 引用。 |
| 绑定后 header 来源 | 具体计数移除 trip_count_expr 后，精确 occurrence identity 仍恢复相同 loop owner；不做 source_ref 前缀匹配。 |
| 共同坐标 | 仿射符号仅允许 block 坐标和外部输入身份；thread/时间轴不能因相同 ID 被消去。无法证明返回 unknown。 |
| 相交与完全覆盖 | RAW/WAR/WAW 候选、未知顺序与 frontier 使用同一关系。后写必须完全覆盖前访问才可遮蔽。 |
| 分支角色查询 | 既有并列分区的局部切片判断改用 AccessRelationIndex；没有 GQA 名称、固定访问 ID 或 shape 特例。 |
| 工作量端 | source_work 的 access-only 投影按每个 access 排除自身 header 轴，保留外层轴。提供输入值不清零真实 tensor load。 |
| 校验 | 正式 codec 未放宽；真实新 bundle 可以直接 strict decode。 |

AccessRelationIndex 对相同 CTA 内的矩形区域做有界仿射查询，而不是新增完整表达式解释器。
其常量来源是 typed literal 与允许的仿射运算，不再调用状态求值器；
无法确定的线程与时间坐标不被自动对齐。

## 独立运行的检查

本地 Python 3.14：

```text
python -m pytest -q tests/test_access_relations.py tests/test_sibling_thread_partitions.py
  tests/test_workload_values.py tests/test_atomic_execution_counts.py

56 passed, 4 skipped
```

四个 skip 是当前本地缺少依赖的测试，未伪装为 GPU 结果。
本次不重复跑全仓，也不重复进行 GPU 计时。

新增访问测试具体覆盖：常量/共同 block 基址、不同动态实例不能消去、不同及部分切片不杀死
早期 writer、完全覆盖可淘汰、header 绑定前后身份、0/7 轮内层均按 3 次外层读取得到 12 bytes、
定义引用不转移旧 load 所有权。

## 真实事实的独立复核

独立加载 `artifacts/gqa-dense-ws-20260910/stage1-work/bundle.json` 并执行 strict decode：

- 172 phases、521 dependencies；没有放宽正式 codec。
- 九个 loop-bound access 正确对应五个 loop；逐项与设计台账吻合。
- O 的两组 consumer 写访问 `access:0126` 与 `access:0237` 为 disjoint。
- Os 每组内部写读为 may_overlap 且写覆盖读；跨 consumer 的四组写读/写写比较均为 disjoint。
- `stage1-work/facts.json` 的所有已解释 operation compute facet 为 complete。

从正式工作量输出逐 operation 汇总，而不是从源码手填：

| Consumer | 形状 M/N/K | 首部 | 主循环 | 尾循环 | 收尾 | 合计 |
|---|---|---:|---:|---:|---:|---:|
| control:0008 分区，QK | 64/128/64 | 1 | 63 | 0 | 0 | 64 |
| control:0008 分区，PV | 64/64/128 | 0 | 63 | 0 | 1 | 64 |
| control:0036 分区，QK | 64/128/64 | 1 | 63 | 0 | 0 | 64 |
| control:0036 分区，PV | 64/64/128 | 0 | 63 | 0 | 1 | 64 |

单次矩阵乘 1,048,576 FLOPs；主循环每个静态 operation 投影 66,060,288 FLOPs；
四个零轮尾部矩阵乘均为 0 FLOPs。没有重复乘 128 线程。

该 facts 文件主要展示 operation Work；header access-only 的实际计数以专门 access projection
测试为依据，不能仅凭 operation facet complete 声称 header 已经过完整成本与流水分析。

## 历史重放的处理

旧 bundle 含有旧的 canonical phase origin 和旧 derived schedule，新增关系后不能直接 strict decode。
重放工具显式选项 `--reproject-access-origins` 只作为历史测试输入迁移：

1. 解码历史 facts，不接受旧 resolved schedule 为本次结果；
2. 根据当前统一查询重建 action 的来源和 schedule；
3. `resolve_schedule` 返回前执行 `require_valid_vnext_bundle`；
4. 用原有参数重算 TileSight，比较被冻结的实际输出。

这个显式迁移不等于正式入口静默 fallback。最终证据必须记录选项、源码哈希及各例的比较结果。

## 最终冻结回归的独立比对

读取 `stage1-regression-v3/manifest.json` 及五份 JSON，与
`artifacts/atomic-count-20260910/final-replay` 的原基线逐项比较；未重跑第二套五例任务。
manifest 的 160 个产品源码哈希均与审阅时当前文件一致，零失配。

| 测例 ID / 用途 | Periodic 完整输出 | Native 完整输出 | 完整时间范围（µs） |
|---|---|---|---|
| 4fa795f3ed9ca01f / TopK | 相同 | 结构变化，成本和时间相同 | 3400.388909 / 3400.388909 |
| 5d6f01d7c8f3ce50 / reduction | 相同 | 相同 | 1.369394 / 1.369394 |
| 68c498f3aa727601 / ReLU | 相同 | 相同 | 75.163833 / 75.163833 |
| 89fb6fdbc806d77f / GEMM | 相同 | 相同 | 2417.244441 / 2617.042228 |
| af789b3a82ecc22f / 旧 GQA | 相同 | 结构变化，成本和时间相同 | 563.404612 / 563.404612 |

独立结构差异检查：

- TopK：部分 phase/region 顺序调整，连带 occurrence 排序 ID、cost digest、execution plan digest
  与 topology 来源改变。按 `source_phase_id` 对齐并仅排除 occurrence 排序 ID 后，
  完整 phase Timing 记录的多重集合相同，重复次数也相同；`ordered_range_s` 完全相同。
- 旧 GQA：只有 `execution_plan_digest`、`region.topology_digest` 和
  `region.topology_disposition_ids` 三项不同；全部 phase Timing 及完整时间相同。
- 原始 manifest 对这两例的 `native_unchanged=false` 保持不变。
  旧工具的全 JSON 相等判据因结构修正而不通过，不应伪装为全字段无变化；
  本次按事先设计允许的“说明结构变化、验证工作量和时间不退化”完成独立审阅。

最终真实输入 `stage1-final-work/bundle.json` 也已独立 strict decode，仍为 172 phases / 521 dependencies。
其 SHA-256：`1a6daa2af1bde8bd3f69e6ad7b9264609891897b33069685a2c3c4eaafaee6a8`。
`stage1-final-capture/kernel.tir.txt` SHA-256 为
`b7c85cfba657ae579fec78807b59d62c786b46835298cfc9351acc8f64ed2474`，与前轮真实 TIR 相同。

## 非阻断项

- AccessUseIndex 在部分 phase 查询中重复建立，可后续优化为同一 immutable bundle 的局部共享；
  这属于效率改进，不影响本轮查询事实来源的一致性。
- 复杂别名、任意跨轮坐标对齐、所有未来 extractor occurrence 形式，不属于本次扩展目标。
- 当前通用 assessment 的 complete 只说明现有合同闭合，不能替代 async/periodic readiness。
  第 2/3 步仍须给出 ready/free、completion、槽位生命周期与周期关系。
