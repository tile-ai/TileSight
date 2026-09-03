# TileOps 全仓模型误差修正方案 v3 独立审阅记录

日期：2026-09-04

对象：[系统修正方案 v3](tileops-model-cupti-formal-remediation-v3-cn.md)

最终结论：`DESIGN PASS`

## 首轮必须修改项

独立审阅确认，原始 `minimal_observable_store` microbenchmark 同时含 shared store/load 和 global
store。直接将其完整 CUPTI activity 拟合值加到 TileSight body 会重复计算 store/service。首轮还
发现：诊断报告混淆 total work units 与 active work units；分类合并了不同 request context；CSV
存在 Windows 重复换行；target 和产物确定性 Gate 不完整。

## 修改结果

- 历史 wave artifact 明确改释为 raw minimal-skeleton activity surface，不允许作为纯 boundary
  部署；
- 正式识别改为：

  ```text
  admission_surface = CUPTI_zero_semantic_work_activity

  interaction_residual
    = CUPTI_observable_skeleton
    - TileSight_scheduled_skeleton_body
    - admission_surface
  ```

- admission 的形态决定唯一 owner；interaction residual 只检查可加性，非零时回查 phase cost 或
  非加性交互，不能成为新常数；
- phase、small-tile、kernel launch、adapter residual 和 host dispatch 建立互斥 owner 合同；
- 分开记录 launched physical CTAs、logical work units、active work units/physical CTAs per wave；
- persistent 内部 work loop 留在 CTA DAG body，设备项只按 launched CTA 计算一次；
- 诊断分类只使用 native-selected top contexts，并明确它们是下一项证据而非根因；
- 增加 H200/SKU、sm_90a、132 SM、1500/3201 MHz 校验；
- CSV 增加 stable identity 和 diagnostic/formal eligibility，修复重复换行；JSON/CSV/Markdown 均
  可由测试确定性重算。

## 最终复核

- 正式计数保持 134/5/129；raw-skeleton 筛查保持 102/65/37/32；
- 129 个超限案例全部逐项留档；
- 未发现 kernel/family-name cost 路由；
- 未发现 calibration 与正式验收数据泄漏；
- P0–P6 使用逐点 ±25% Gate，覆盖 134 个正式点、primitive 留出集和 workload 3×3 未见尺度；
- 定向测试 16 项通过，Ruff 通过。

审阅结论：成本因果关系、接口所有权、physical/logical/persistent 边界与实施 Gate 已闭合，可开始
P1。
