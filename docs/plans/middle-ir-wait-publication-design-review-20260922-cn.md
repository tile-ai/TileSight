# S1c wait 后发布合同：独立设计审阅

日期：2026-09-22。审阅者：独立 session `/root/identity_test_fixture`。

最新结论：**限定 DESIGN PASS，可以实施。** 第二轮已补齐 R1/R2，复审结论见文末。以下首轮意见保留为审阅历史；不要求扩大到 partition actor、通用编译器模拟或新的同步框架。

完整阅读 [S1c 方案](middle-ir-wait-publication-design-20260922-cn.md)，核对 capture identity、execution selection、语义提取、CopyGroups、同步解释器、transfer 中央合同及消费者。固定编译器源码行为依据主 session 文档取证；本次未独立重跑编译器或 GPU。

## 已认可的边界

- 明确登记 installed compiler fingerprint、CUDA target、有效 pass config，比只按版本字符串决定可靠。当前 capture 会合并 PrimFunc/builder/request 配置并拒绝冲突，未指定选项有固定 compiler defaults 来源。
- 必须对照当前 semantic_digest 和同 capture 的 execution_selection，未知/缺失/stale 不能采用。
- 只在全 CTA 实际参与成员一致、managed 显式 commit/wait 下扩充 publication。`CopyGroups.wait(N)` 已经只完成相应已提交组；随后 `publish()` 只清 completed，不会清 pending/uncommitted，适合复用。
- 不按 kernel 分类，不更改字节数、Work、phase 或 wait limit，不将 compiler 合同称为直接观察的物理 barrier。
- 显式紧邻 sync 保留原路径；partial actor、未证明 view、隐式 commit 等继续拒绝。

## R1：原语句结构不能只用规范化 region 判断

方案已说明 compiler 只识别特定语句形式、不接受任意 Bind/wrapper，但准入条件目前写成 semantic sequence 的直接 child。

`model/semantics/extract.py` 会为控制 Call 建立 operation region；表达式/定义处理可能在不同原语句中发现 Call。规范化后的 control region 直接挂在 sequence，不能单独证明原节点正是该 compiler pass 所识别的语句。

最小补充：明确用现有 snapshot occurrence 的 node_type/parent/field 路径核对直接 `Call → Evaluate → SeqStmt`，或在原结构仍可见时保存相同含义的中央 source.details 证据。首版只接受这个已确认形式即可；不要求实现 compiler 支持的全部 wrapper。

测试应给出 Call 名称、semantic region 形式相同但原始 Bind/嵌套表达式不同的拒绝例，防止只靠规范化树误放行。缺原结构来源明确不采用。

## R2：transfer 中央合同需要明确兼容接线

当前 `TransferModelingSelection.__post_init__` 对 cp_async 强制 `completion_protocol="explicit_commit_wait_cta_publish"`。`TransferModelingPlan.assumptions` 固定写 explicit wait/publication，并且 `payload()/from_payload()` 对 assumptions 精确校验。

因此只在同步 assumptions 追加文字，或仅在 HTML 改说明，会留下中央协议与实际采用条件不一致；直接全局改旧 assumptions 则会使旧 payload 回读失败。

最小补充：在设计中选定明确的数据表示和默认兼容方式，例如可选 publication basis/规则字段、缺省保持旧显式规则；或同等简单的集中、版本兼容方案。明确以下三点即可：

1. `resolve_transfer_modeling`、同步解释器和 cost 一致性检查使用同一 compiler-policy 查询，不能分别猜规则。
2. policy 允许推断与某次 wait 实际采用推断是不同状态。实际采用记录仍可复用 SyncAction/CompletionConstraint 的 evidence_ids 和同步 assumptions，但规则 ID、compile identity digest、原 control ID 的编码和查询方式必须固定。
3. 旧记录缺省行为、旧 assumptions 回读保持不变；新记录报告不能继续声称“显式发布已出现”。

不强制另建大 typed 证据体系；现有字段若有明确可查询的编码约定就足够。需要解决的是中央 schema/decoder 和实际消费者一致性，而非增加展示文案。

## 下一步

补齐 R1/R2 的具体 owner/字段/查询规则后限定复审即可；原方案 wait(N)、pending、partial、stale、未知 compiler 和显式 sync 反例足够。当前不授权产品实现，不影响已在运行的固定 45 项扫描副本。

## 第二轮限定复审：DESIGN PASS

已完整阅读方案新增的 §2 原 occurrence 准入及 §3.1 中央表示，R1/R2 已得到具体回应：

- R1：由提取器用原对象确认 `SeqStmt → Evaluate → Call`，Evaluate.value 与当前 Call 相同，保存带 schema/path/call identity 的 direct_sequence_call 记录。消费者核对原 control source_ref/identity；Bind、嵌套表达式、wrapper、缺证据不生成该标记。不再仅凭规范化 region 推断 compiler 行为。
- R2：中央 frozen WaitPublicationPolicy 持有 rule_id、compile_identity_digest、eligible_control_ids；它是静态候选，不是实际采用。resolve_transfer_modeling 唯一查询编译合同，sync 唯一决定动态采用，cost/report 消费同一 plan。
- 无 policy 保持 v1，空新增字段从旧序列化和摘要中省略；有 policy 使用 v2 和明确 compiler-or-CTA publication 协议。旧 assumptions 不全局改写，避免破坏旧 payload 的严格回读。
- 实际采用写入 action/completion edge 的固定 evidence 标签；control ID 和迭代坐标由现有 action 提供，只有实际采用时才新增同步 assumptions。该来源链足够，不需要另造一套动态同步记录。

实现核查点仍限于本方案：使用完整 `CopyGroups.completed` 判断待发布组，不把 wait 本次新返回的 completion 列表误当成全部已完成组；publish 不完成 pending/uncommitted。旧 v1 的 payload、digest、from_payload 应以固定旧样本验证；新 v2 完成 JSON 往返和协议/policy 一致性校验。

本次没有发现需要进一步设计的阻断项，授权限定实施及后续独立代码审阅。已结束的 45 项扫描与九项正式结果属于主 session 的独立验证批次，本审阅不改写其统计或状态。
