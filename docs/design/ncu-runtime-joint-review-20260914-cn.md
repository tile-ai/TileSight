# 独立设计审阅

Reviewer session: ncu_runtime_joint_integration/design_review，2026-09-14。
结论：设计通过；没有其他阻塞项。

两项阻塞修订已写入设计：joint 必须通过 profile_source_file 重建真实 SourceDAG 并
核验源/context/launch 身份；现场联合 gate 至少一个 A/B 观测被正式 binder 采用，
全部 report-only 不算通过。另采纳两个隔离安装环境的建议。

审阅确认：依赖方向、单 launch、单位与缺失、需求层反馈、总量守恒和单 owner、
异质 context、六问题证据界限及现场失败处理均满足设计约束。

现场增量复核通过：跨进程 manifest 使用稳定源码/入口/PrimFunc/规范 IR/输入摘要，
单次 binder 使用实际完整 bundle/context digest；先验证旧观测身份再构造本次输入。
prepare 改为仅 frontend/values，不依赖成本。验证范围为同源跨进程、输入/源变化拒绝和
binder context 拒绝，不扩大修改全部 stable_id。
