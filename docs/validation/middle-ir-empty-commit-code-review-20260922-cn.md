# S3a 分区空 commit：独立代码审阅

日期：2026-09-22。审阅者：独立 session `/root/identity_test_fixture`。

结论：**限定 CODE PASS，未发现阻断项。** 审阅范围仅同步解释器对 `cp_async_commit_group` 的 actor 准入小改及 `tests/test_partition_empty_commit.py`。

## 核查结果

与 [已通过设计](../plans/middle-ir-empty-commit-design-review-20260922-cn.md) 一致：

- 原 issue/commit 合并分支中，generic 限制现在只用于 issue。分区 managed issue 仍拒绝，分区 wait 的独立拒绝不变。
- commit 仍必须无参数，实际参与者仍必须等于 actor 的全部 members，隐式/显式 commit 混用仍拒绝。
- 各 actor 的 CopyGroups 独立；空 commit 只保留空组 ordinal，不完成或发布任何 copy，不改 TMA/mbarrier/noinc 合同。
- 新正例验证两个 actor 各一个空 commit：同步完整，原 generations 完全相同，只增加四个 action 生命周期端点，且没有 cp_async completion/publication 约束。
- 错参和分区 wait 负例保持拒绝。产品变更没有加入 kernel 名称特例或扩大到非空 copy 协议。

## 独立 CPU 验证

设置 `PYTHONPATH=src;runtime/src`：

```text
python -m pytest -q tests/test_partition_empty_commit.py tests/test_source_synchronization.py tests/test_managed_copy_groups.py tests/test_transfer_modeling.py tests/test_compiler_wait_publication.py --tb=short -rs
```

结果：**63 passed，13 skipped，7.25 秒**。跳过项依赖 TileLang 或 pinned 官方 TileSight；其中新增真实分区 managed issue 负例本地无法执行，应由主 session 的 183 环境补验，不计入本地通过数。

六个真实 Conv/W4 case 的正式 profile 当时仍在 `s3a-six-r1`，本次不提前记录成功。越过空 commit 准入不等于后续访问和周期证明完成。

本次仅新增审阅记录，未编辑产品/测试，未启动 GPU/NCU/CUPTI，未提交或推送。

## 后续测试口径复核与真实状态

主 session 澄清原真实 TIR 小分支不是已识别的 WS partition，而是 generic actor 只参与一半线程，因此其预期应是更早的 `unsupported_partial_actor_action`。最终测试保留此准确拒绝，并另用真实中央合同 fixture 构造分区 managed issue，明确验证 `cp_async_partitioned_thread_domain_unsupported`，没有放松产品检查。

独立复核最终测试并执行该文件：**4 passed / 1 TileLang dependency skip，1.26 秒**。新增纯 CPU 分区 issue 反例通过。

主 session 的 183 合同批次为 **74/74 passed**。六个真实 Conv/W4 case 已越过空 commit，但仍有 **5 个 access-proof 失败、1 个 sync 失败，0 个新增 complete**；不能把本次小改算成六项端到端成功。产品没有为这些后续错误追加放宽。
