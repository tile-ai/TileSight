# 同步通道及有限折叠边界：独立代码审阅

日期：2026-09-22。审阅者：独立 session `/root/identity_test_fixture`。

结论：**S1b-1、S4a-1 分别限定 CODE PASS，未发现必须修改项。** 不等同于九个真实 case 正式通过，也不改变 54 项总体完成口径。

## 实际核查

对照 [独立设计审阅](../plans/middle-ir-periodic-boundaries-design-review-20260922-cn.md)，审阅 `periodic_pipeline.py` 及 `test_source_pipeline_periodic.py`、`test_periodic_slot_streams.py` 的修改，并核现有 `source_pipeline_costs.py` 消费和 `test_source_pipeline_classes.py` 的参数化故障注入。

### S1b-1

- `_proved_alignments` 保留原全部实际轴值覆盖及恒定 q-offset 条件。未重编号 slot 或 generation，仍使用真实 `generation_number`。
- `_coordinate_alignment` 优先使用原整数组成功结果；返回的 period 为 None 时，fold 沿用旧 allocation 周期。新来源通道只在旧对齐无法证明时使用。
- `_source_channels` 按 barrier identity 加 arrival/async/wait 三组来源身份集合分组，来源含 source_fact_id、actor_id、轴 ID 序列。不同来源不能因共用数组而补齐缺失代次。
- 候选 LCM 包括重复 arrival 通道，不只包含数据就绪通道；单次 startup 不能用于全轮对齐。LCM 仍只是候选，后续完整内部窗口节点/边 Counter 平移不变性检查保持不变。
- PipelineCoordinate 继续保留原 barrier identity 及 generation evidence IDs，未增删同步边。

### S4a-1

- 只把原 extra unaligned instance axis 的检测点改为 `UNALIGNED_INSTANCE_TIME_AXIS` typed capability reason。
- fold 仍先拒绝 incomplete/stale data proof，正式入口的同步/实例覆盖准入不变。缺 generation、内部平移缺边仍是普通拒绝，不改成新增 reason。
- 正式 binder 继续只捕获 `PeriodicFoldingCapabilityGap`；同文本 ValueError 不进入有限路径。已有 finite 路径、Work 实例和报告 reason 消费未改动。

旧 NS 测试补的是现有真实合同字段 source_fact_id、arrival_event_ids，产品没有添加猜测字段的 getattr 默认值。

## 独立 CPU 验证

设置 `PYTHONPATH=src;runtime/src`：

```text
python -m pytest -q tests/test_source_pipeline_periodic.py tests/test_periodic_slot_streams.py tests/test_source_pipeline_finite_candidate.py tests/test_source_pipeline_finite_costs.py --tb=short -rs
python -m pytest -q tests/test_source_pipeline_classes.py --tb=short
```

第一组 **21 passed / 13 skipped，0.86 秒**；跳过均因缺少 pinned 官方 TileSight source。第二组 **11 passed，0.89 秒**，包含新增 enum 对应的 typed 与同文本普通异常故障注入。合计 32 个独立 CPU 测试通过，跳过不计成功。

测试覆盖 packed 两通道加 startup、period=2 而非 allocation=9、不同通道各缺一轮不能互补、内部缺边不能成为边界、stale/incomplete data 在 typed reason 前拒绝，以及既有 offset、非连续槽与旧周期行为。

另做两个 `_coordinate_alignment` 层候选探针：2 槽与 3 槽来源通道产生 period=6；加入重复 arrival-only 四槽来源后候选 LCM=12。该探针只核候选周期计算，不冒充同步协议或完整 fold 验证。

## 验收边界

九个真实保存件的正式入口、latency、II 缺失说明、有限 scope 及耗时，由主 session 的 183 验证记录单独给出。此处没有复跑官方有限成本、GPU、NCU 或 CUPTI。

如果真实输入仍缺对齐通道、完整周期窗口或有限成本，不得因为本次代码审阅通过而登记为 native complete。有限路径成功也不应标为已完成周期 II 搜索。

仅新增审阅记录，未修改产品、测试，未提交或推送。
