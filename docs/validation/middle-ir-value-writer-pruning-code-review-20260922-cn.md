# S5a 候选 writer 筛选：独立代码审阅

日期：2026-09-22。审阅者：独立 session `/root/identity_test_fixture`。

结论：**限定 CODE PASS，无产品阻断。** 对照 [设计审阅](../plans/middle-ir-value-writer-pruning-design-review-20260922-cn.md) 核对 `resolver.py::_read` 的完整差异及 `test_value_writer_pruning.py`。

产品只有两个现有检查的重排：直接 reaching writer 先排除不满足 preorder 的候选；跨轮分支先确认共同循环，再求 writer guard。没有更换候选排序、值规则、支配检查、地址匹配或缓存。共同循环中的未来 writer 仍被检查，未禁用时仍返回 `loop_carried_state`；此前但禁用的 writer 仍跳过。

新 5 项测试不仅检查返回值，也通过 guard 求值监视验证不相关 writer 不触发递归，同循环 future writer 仍被访问一次。

## 独立验证与旧断言迁移

```text
PYTHONPATH=src;runtime/src
python -m pytest -q tests/test_value_writer_pruning.py tests/test_workload_values.py tests/test_source_finite_state.py tests/test_contextual_cta_partition.py --tb=short
52 passed, 3 skipped, 1 failed, 7.85s
```

唯一失败是旧 `test_source_entry_work_is_proved_or_rejected_without_inventing_actor_state[True]` 的错误文本：实际仍为 incomplete，但返回 `contextual_work_quantity_differs_from_static:entry.argument.size[0]`，不再是 `contextual_entry_work_requires_execution_context:phase:entry`。

审阅者从 `git show HEAD:.../resolver.py` 取原 `_read`，仅在临时 Python 进程中替换后重跑该测试，独立复现相同失败，没有写回产品。因而此失败不是 S5a 的筛选重排所致。

已核对前置区域合同及 `_prove_work`：该 generic 前置现在由原 walk 生成真实 action 和 before-state，不再是没有执行上下文的补入口。其动态 quantity 与静态 Work 不符，因此应由统一数量合同拒绝。批准**只将此负例的精确错误断言改为上述新错误**，仍要求 incomplete，保留静态正例和既有 checked_occurrences；不是接受未知 Work 或绕过证明。

主会话另报 183 `s5a-contracts-r1.xml` 为 41/41 通过、5.85 秒。此为主会话环境证据，不与本地测试相加。NSA topk 正式运行当时仍在进行；不得据此 CODE PASS 宣称 topk 完成。
