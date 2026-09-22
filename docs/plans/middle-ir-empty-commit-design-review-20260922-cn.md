# S3a 分区空 copy commit：独立设计审阅

日期：2026-09-22。审阅者：独立 session `/root/identity_test_fixture`。

结论：**限定 DESIGN PASS，可实施。** 仅解除分区 actor 的空 `cp_async_commit_group` 限制，不批准分区 copy issue、wait 或 publication。

完整阅读 [S3a 方案](middle-ir-empty-commit-design-20260922-cn.md)，核对同步解释器的 actor 私有 CopyGroups、protocol 准入、空 commit 序号、混合协议拒绝与末尾 unfinished 检查。

## 判断依据

- 当前 issue 和 commit 合并要求 generic actor，确实误把没有 managed copy 的空 commit 拒绝。拆开检查而只解除 commit 的 actor 限制，范围明确。
- 每个 execute_actor 自有 CopyGroups；commit 只将当前 uncommitted 列表作为一组入队并清空该列表。空组保留序号，但没有 copy completion 或目标地址，不能产生读写工作、完成或 publication。
- 分区 `cp_async_issue` 和 `cp_async_wait_group` 仍在原位置拒绝。隐式 copy 协议与显式 commit 混用也仍拒绝。因此当前新准入不会暗中接受真实非空 managed 队列。
- 参与者必须等于该 actor 全部 members 的检查以及 commit 无参数检查继续保留。这里的均匀 actor commit 不被错误提升成全 CTA barrier。
- TMA、mbarrier/noinc、访问版本及后续周期证明不改；空 commit 本身不是前面普通操作采用 cp.async 的证据。

## 实施与验收边界

原方案测试足够：两个独立分区各空 commit，零 Work 且无 copy completion 边；少数线程、错误参数、非空 issue、implicit/explicit 混用继续拒绝；既有空 commit 的 wait(N) ordinal 回归不变。

六个真实 Conv/W4 case 必须分别走正式入口记录终态。越过 commit 只说明这个准入缺口关闭，不能当成所有 async-scope、noinc 或端到端 latency 均已证明。若出现新的真实非空队列协议，应另行设计，不追加在本次小改中。

本次只读设计与代码、保存审阅记录，未修改产品，未执行 GPU 测试或提交。实现后仍需独立代码审阅。
