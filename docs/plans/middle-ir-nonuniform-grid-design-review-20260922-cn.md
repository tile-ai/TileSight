# S4b 最重 CTA 与官方 grid 组合：独立设计审阅

日期：2026-09-22。审阅者：独立 session `/root/identity_test_fixture`。

结论：**限定 DESIGN PASS，可实施。** 完整阅读 [方案](middle-ir-nonuniform-grid-design-20260922-cn.md)，核对 `source_pipeline_costs` 的两种非均匀路由、`source_pipeline_classes` 的准入与代表绑定，以及 `source_pipeline_grid` 的现有官方组合接口。

## 批准范围

- 沿用已经明确的近似：所有 CTA 使用最大计算量代表的完整有限 Timing，并假设流水形态相同。不声称计算量最大必定耗时最大，亦不将结果叫作严格最坏延迟。
- contextual 路由仅移除 residency=1 与 grid 不超过 SM 的旧组合限制。实际 grid 与 block 域相等、4096 普查预算、完整 census、跨 CTA 内存独立性、单 kernel、singleton cluster 等检查保留；既有 observed inputs 不支持边界不因本批放宽。
- 分组路径只在分组及 Work 证明完整之后，因多波或多驻留改走上述代表路径。单波单驻留原路径保留；不能把任意分组失败都当成代表路径的入口。
- 只有选中代表构建同步、数据、有限 DAG 与成本；继续核其正式 occurrence 与轻量 census 一致。不恢复逐 CTA 大图，也不因“相同流水假设”跳过选中图的依赖证明。
- 现有 grid 接口已将 CTA 完成 latency 和逐资源 service 放进 summary Timing，再把原 grid、residency 交给 `model_native`，采用 `wave_policy=native`、`multi_cta_policy=resource_bound`。本批复用该口径，不再手动乘波数或二次缩放成本。

现有 grid 函数对明确的 schedule candidate 各自调用官方组合；方案中的“一次”应理解为每个输出候选只组合一次，不叠加一轮手工波次组合，也不要求删去既有不同分析候选。

## 验收重点

用 grid 超过 SM 且 residency 大于 1 的可手算 fixture，同时核对：全 CTA census 完整；只选一个代表并建一次图/成本；传给官方 summary 的 latency、每种资源 service、原 grid 和 residency 不变；每个候选只调用一次官方 grid。保留共享/atomic 独立性未证明、未知数量和 cluster 协作等拒绝。

报告需要将“最大计算量选择策略”和“全部 grid work unit 采用代表 Timing 的组合假设”分别写明。实际最小/平均/最大 Work 与总读写量保留真实普查数，不能用代表值重写这些统计。去除仅适用于旧路径的 single-wave 描述，但保留 resource_bound 非构造性、尾波复用名义成本等现有限制。

原单波结果及四 examples 不回退；五个原参数正式终态、耗时另记，越过准入后仍有证明失败的不计 complete。本次仅设计审阅，未修改产品；实施后须独立代码审阅。
