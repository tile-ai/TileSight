# S3a：线程分区中的空 copy commit

2026-09-22，主 session 实施，待独立设计审阅。

## 事实

固定54项中 Conv2D/3D、Grouped Conv2D/3D、W4A16 decode/dense 当前在
`cp_async_partitioned_thread_domain_unsupported` 终止。保存的实际中间语义中，
这些例子没有 managed-copy，也没有被识别的 async-scope copy；commit 前是普通
elementwise/搬运工作，之后仍有显式 TMA 和 mbarrier/`ptx_cp_async_barrier_noinc`。
不能因出现 commit 就把前面的工作自动改成 cp.async；中间层词表已有的机制不改变。

同步解释器目前将 `cp_async_issue` 与 `cp_async_commit_group` 一起要求 generic actor。
这把空 commit 也挡住了。commit 是提交当前线程自身的队列，不要求全 CTA；空队列
仍有提交序号，但不能产生 copy completion、publication 或访存工作。

## 最小修改

仅从 `cp_async_commit_group` 的检查中移除 generic actor 限制。
保留实际 participants == actor members 检查、无参数检查、隐式/显式混用拒绝。
每个 actor 自己持有 CopyGroups，空提交仍调用现有 commit()，不清 pending、不发布。
本步不开放分区 `cp_async_issue`、`wait_group`，也不增加编译器部分线程发布规则。
因而在当前支持集下，分区 commit 只能提交空 managed 队列：若之前出现 managed issue，
仍会在它出现时被拒绝。后续有新 issue 合同，必须另行审阅。

显式 mbarrier、TMA、noinc 的原完成关系、线程计数、访问版本及 periodic 验证全部保留。
没有登记的 async-scope 不能据此认为已解析；若新反例出现其真实缺口，独立记录继续修复。

## 验证

- 两个不重叠 actor 各有 commit：有限同步完整，两个独立零工作动作，没有 copy 完成边。
- 少数线程执行、错误参数、非空 managed issue 仍拒绝；原空 commit 的 wait(N) 序号测试不变。
- 六项原测例走正式入口，记录新的实际终态，不把越过 commit 当作端到端通过。
- 现有 managed copy / named barrier / TMA / 原线程分区合同测试；独立代码审阅。
