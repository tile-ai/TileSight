# S1c 编译器 wait 发布合同：独立代码审阅

日期：2026-09-22。审阅者：独立 session `/root/identity_test_fixture`。

结论：**限定 CODE PASS，未发现必须修改项。** 只针对已登记 compiler、原始直接 SeqStmt/Evaluate/Call、全 CTA managed commit/wait 的发布合同。真实 TIR 集成测试及正式 BMM 结果由主 session 的 183 批次单独记录。

## 核查范围

对照 [已通过设计](../plans/middle-ir-wait-publication-design-review-20260922-cn.md)，审阅：

- `contracts/source/transfer_modeling.py` 和同步 payload 的新增 policy 编解码。
- `model/semantics/catalog/wait_publication.py`。
- `extract.py::_control_source`、`frontend/occurrence.py::StatementCursor` 的原位置关系。
- `graph/transfer_requests.py` 和同步解释器本次 wait/publication 接线。
- `tests/test_compiler_wait_publication.py`，以及现有 managed-copy、transfer 和同步合同。

工作树中此前已审阅的 generic prelude 修改不属于本轮新增发布修改，不重复计作 S1c。

## 审阅结论

1. **原结构证据正确。** StatementCursor 为每个直接子 statement 添加 `.stmt[index]`，所以本次取最近父路径能够定位真实 statement parent；不是根据规范化 region 猜原结构。进一步要求 parent 为 SeqStmt、statement 为 Evaluate、value 为 Call 且 Evaluate.value.same_as(value)。Bind、wrapper、嵌套表达式不取得该标记。
2. **编译准入集中。** 查询同时核当前 semantic_digest、登记安装 fingerprint、CUDA target 和未禁用 ThreadSync；再核原结构 marker 与 control identity/path。紧邻显式 shared sync 保留原路径。未知/缺失身份不采用规则。
3. **候选与采用分开。** WaitPublicationPolicy 是静态候选；同步器只消费 resolve_transfer_modeling 的同一 plan。在 generic 全 CTA、实际参与集合一致、显式 commit、无隐式 commit 混用且 completed 非空时才采用。
4. **wait(N) 与 publication 分离。** wait 先按既有 CopyGroups 规则释放对应已提交组，返回值用于原 group-wait 边；实际 publication 遍历全部 CopyGroups.completed，添加有明确 compiler 依据的发布边后调用 publish。pending 和 uncommitted 不被 publish 清除，访问/复用检查仍有效。
5. **证据与说明一致。** 只有实际采用的 wait action 和相关 completion edge 添加固定 rule/digest evidence；同步 assumptions 也仅在实际采用后增加。没有新 Work、phase、字节统计或物理 barrier 观测声明。
6. **中央协议与旧记录兼容。** v1 plan 的空新增字段从自身 payload/digest 中省略，保持旧 assumptions；v2 才使用 compiler-or-CTA publication 协议和 policy。from_payload 重建中央 frozen policy，同步嵌套 payload 也处理旧 v1 字段缺省。既有 cost 与 sync 的 plan 相等性检查继续保留。

## 独立 CPU 验证

设置 `PYTHONPATH=src;runtime/src`：

```text
python -m pytest -q tests/test_compiler_wait_publication.py tests/test_transfer_modeling.py tests/test_managed_copy_groups.py tests/test_source_synchronization.py --tb=short -rs
```

结果：**60 passed，12 skipped，6.88 秒**。跳过项依赖本地未安装的 TileLang 或 pinned 官方 TileSight，不计为通过。

本地通过项包括固定旧 v1 payload/digest 对照、v2 JSON 往返、协议/policy 不一致拒绝、原对象 direct-call 检查、unknown/disabled/stale/非 CUDA/缺原结构准入拒绝，以及现有 CopyGroups/synchronization 合同。真实 TIR wait(N) 及 publication 五项在本地依赖跳过，应使用主 session 183 结果补充，不以本地结果冒充已经执行。

## 边界

不批准分区 actor、跨 actor 发布、隐式 commit、任意 wait wrapper 或未经证明的 storage view。source-only 未登记构建保持旧显式发布要求。

这里的 v1 摘要兼容结论指 TransferModelingPlan 的公开 payload/digest，不声称新增 dataclass 字段不会改变任意外层对象的通用 content_digest。旧跨层证明仍须按现有来源校验规则消费。

本次仅写审阅记录，未修改产品或测试，未启动 GPU/NCU/CUPTI，未提交或推送。

## 183 集成补证与中央 codec 限定复核

主 session 返回：首轮 91 passed / 4 failed，失败来自 WaitPublicationPolicy 尚未注册到 SourceSynchronizationPlan 中央 decoder；补上类型注册及 v1 嵌套空字段兼容后，`s1c-contracts-r2.xml` 为 **95/95 passed，7.99 秒**。本地跳过的真实 TIR publication 五项已在该批次覆盖，不能再记成未验证。

独立复核 `contracts/source/synchronization.py` 最终 diff：导入并注册 WaitPublicationPolicy；v1 transfer 嵌套 payload 不输出新增空字段，回读时仅对 v1 补 None；其它同步类型与校验不变。与本次已审阅的中央 policy 表示一致，无新增阻断，CODE PASS 维持。

主 session 另报告 `s1c-three-r1` 的 BMM、DH segment boundary scan、unmapped basic GEMM 三项正式 complete。四 examples 当时仍在另一批次执行，本记录不提前认定它们已通过。上述远端数量与耗时引自主 session 结果，本审阅未重复执行。

后续主 session 补报：S1c 四 examples 已全部 complete，数值与 `s2-access-public-r1` 精确相同。至此该四例回归不再处于待定；此项仍为主 session 的远端验证证据，非独立重复运行。
