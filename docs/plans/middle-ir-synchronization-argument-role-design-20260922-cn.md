# S4c：同步属性与工作量参数的分类一致性

2026-09-22，主会话，待独立审阅。

现有词表已将 no_implicit_async_commit_wait、emit_arrive、leader_scope_threads
编码为 synchronization_attribute。这些属性影响提交/到达/参与范围，不表示操作的
元素数或字节数。_WorkConditions 仍使用旧角色清单，导致 general-prefill 在 census
前拒绝；cta_execution 也把非读写参数一律归入 Work roots，责任划分不一致。

## 修改边界

- Work preconditions 将 synchronization_attribute 与 synchronization 同类处理：
  不作为工作量数量根。保留 semantic payload，因此 semantic/census digest 仍追踪属性变化。
- cta_execution 的同步参数检查同时处理这两种角色，表达式来源/状态/CTA依赖仍在
  同步检查中验证，不能把未解的同步量默认为静态工作量。
- catalog 的属性取值验证、transfer selection 和 sync 状态机不变，不能绕过属性
  所要求的发布或 barrier 关系；unknown role 仍拒绝。绝不改 copy 次数或字节数。
- 不做按 kernel 分类或参数名称猜测；这是词表已定义的参数角色在消费者间的统一。

## 验收

同一可手算 CTA fixture 加静态同步属性，工作量/计数保持一致；属性变化改变来源摘要。
未知角色仍拒绝；表达式同步属性依赖 block 时仍报同步依赖问题。
真实 general-prefill 原测例正式 prepare/profile，记录后续失败也不冒充成功。
现有 census、contextual partition、transfer/sync 合同无回归，实施后独立代码审阅。
