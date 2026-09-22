# S4b 最重 CTA 与官方 grid 组合：独立代码审阅

日期：2026-09-22。审阅者：独立 session `/root/identity_test_fixture`。

结论：**限定 CODE PASS，未发现阻断项。** 对照 [设计审阅](../plans/middle-ir-nonuniform-grid-design-review-20260922-cn.md)，核查 `source_pipeline_classes.py`、`source_pipeline_grid.py` 及 contextual/classes/finite-costs 三份测试新增内容；另读取未修改的 scheduler 类型分派，确认新返回类型的完整消费路径。

## 路由与组合核查

1. 分组的 `status=complete`、`block_invariant_declared_work_quantities` 检查仍先执行。grid 数量不匹配及非 singleton cluster 仍直接拒绝，不会转代表路线。仅在其后，因多驻留或多波次调用 contextual binder；没有捕获普通异常或按错误文本兜底。
2. contextual binder 只删除旧 residency=1/grid≤SM 的限制。observed inputs、非 singleton cluster、有限 block 域、grid 数量相等、4096 CTA 预算、跨 CTA 独立性和完整 census 等检查不变。选中代表的同步、覆盖、访问、Work 实例对账和有限图仍由既有 binder 校验。
3. 返回类型不是伪装的分组结果：新分支直接返回 `OfficialPipelineCosts`。`schedule_official_source_pipeline` 按实际类型分派，因此进入既有 finite 调度，产生 `OfficialPipelineSchedule`；grid 也不会误走 `PartitionedPipelineSchedule` 的逐 class 最大值汇总。
4. 原单驻留单波次仍返回真实 `PartitionedPipelineCosts`，保留此前逐 class 的组合方式。本次没有改该旧成功路径。
5. grid 产品改动只有假设/报告字段。既有 `model_native` 接线仍把代表有限完成时间和全部逐资源 service 放入一次 CTA summary，传原 grid 与 residency，并使用官方 `resource_bound`。没有手乘波次或重复缩放成本。对每个明确分析候选调用一次官方组合。
6. 报告明确区分代表选择与 grid 组合近似。普查 minimum/mean/maximum FLOPs 和总读写量继续来自全部 CTA rows，不被代表量覆盖；旧 single-wave 限定文字已移除。

## 测试与证据

独立本地执行：

```text
PYTHONPATH=src;runtime/src
python -m pytest -q tests/test_contextual_pipeline_costs.py tests/test_source_pipeline_classes.py tests/test_source_pipeline_finite_costs.py tests/test_cta_work_census.py --tb=short -rs
63 passed, 3 skipped, 8.62s
```

3 项 skip 为本地缺固定官方 TileSight，包含新增真实 grid 接口测试，不能计作本地通过。静态核对该测试保留实际官方调用：2 SM、residency=2、grid=9，代表 latency=10us、tensor service=6us、cuda service=3us；检验官方结果34us、调用一次、Timing 未缩放，以及平均 FLOPs=5、最大=9和全局读量36保持真实普查口径。

主会话报告远端相关批次78项通过，4项旧 cost-entry fixture 因缺 bundle 在既有 device 校验入口失败；本审阅不将其计为产品成功，也不授权绕过校验。该 fixture 补齐及后续远端重跑由主会话单独记录。

五个原配置正式 `s4b-five-r1` 当时仍运行，尚不能据本 CODE PASS 登记它们 complete。本次审阅没有修改产品、测试或远端文件，没有执行 GPU 采集。

## 后续合同补证

主会话报告已给四个旧 cost-entry 测试补合法 KernelPlan/bundle，未绕过 device 校验或删除成本拒绝断言；固定远端重跑 **98/98 passed，9.77 秒**。这关闭上述旧 fixture 批次失败，不替代 S0d 四 examples 与原五项正式结果的独立状态记录。
