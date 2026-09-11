# 正式重构进度

工作副本 `tilesight-for-tilelang-refactor-20260911`，分支 `refactor/central-contracts-20260911`。冻结基线提交/tag：`2357b7691f130e8fe62515c1b67d3db6470d9521` / `refactor-baseline-20260911`。

| 阶段 | 真实状态 | 证据与剩余工作 |
|---|---|---|
| M0 | 完成，独立PASS | [review-m0.md](review-m0.md)：13 tracked + 27 untracked、469源hash，47定向tests、8组oracle、172-phase GQA roundtrip |
| M1 | 完成，独立PASS | [review-m1.md](review-m1.md)：contracts、work/source/结果/报告类型、vNext按域schema和codec已落地；纯校验与model后置校验分离。独立68 tests/69 subtests与另19 tests通过，277 dataclass注解和484定义体对账，8组存档及172-phase图全等价。阶段提交使用 `refactor: centralize data contracts and split model validation` |
| M2 | 完成，独立PASS | [review-m2.md](review-m2.md)：frontend/semantics迁移、mapping schema与catalog/registry分离；67surface及五摘要不变。8oracle/GQA、98 tests/16 skipped、129定义体及22冷进程身份检查通过。阶段提交使用 `refactor: separate frontend semantic catalogs and registries` |
| M3 | 完成，独立PASS | [review-m3.md](review-m3.md)：55模型模块与纯cache/模型证据归位；独立82 tests/3 skipped，589定义体、两包185导出身份、80注解核对，8oracle/GQA与真实GQA Work/operation逐值PASS。阶段提交使用 `refactor: organize model graphs work and TileSight backends` |
| M4 | 完成，独立PASS | [review-m4.md](review-m4.md)：report纯数据依赖、结构/严格校验分离；独立90 tests/20 subtests、8oracle与AST/兼容namespace对账通过。阶段提交使用 `refactor: separate data-only report rendering and validation` |
| M5 | 完成，独立PASS | [review-m5.md](review-m5.md)：tools九模块、身份/CUPTI中心定义、runtime合同/占位及报告接线落地；独立110 tests/18subtests、另24生产来源tests、8oracle及AST对账通过；历史manifest拒绝单列保留。阶段提交使用 `refactor: organize tools and reserve runtime data interfaces` |
| M6 | 未开始 | 中文README及团队迁移文档、旧文档处置与wheel验收待推进 |

前次会话在M1中断，当时只有基础迁移落地，schema子任务被中断，work子任务无可见代码。恢复时重新核对工作树和测试，`check_baseline.py --with-gqa` 的8组oracle与172-phase GQA完整roundtrip通过；fixture和固定NCU目录均无diff。这一检查证明当前部分迁移尚未改变存档行为，不代表M1完成。

`experiment/cta-dependency-composition`是共享Git对象库的独立worktree，其GELU/CTA实验未合入本分支。本轮始终以2357b769为行为基线，主目录、远端扫描、GPU与固定NCU部署不修改。

M2已完成catalog诊断scanner旧新canonical符号对账和限定测试。后续M3若继续移动factory，需同步派生别名；M5修正stagef producer清单及历史inventory工具对已删除 `contracts.py` 的实际文件引用。不刷新历史manifest，不宣称中间阶段全部旧工具可运行。
