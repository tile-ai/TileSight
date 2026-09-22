# S4c 同步属性与 Work 参数分类：独立设计审阅

日期：2026-09-22。审阅者：独立 session `/root/identity_test_fixture`。

结论：**限定 DESIGN PASS，可实施。** 完整读取 [方案](middle-ir-synchronization-argument-role-design-20260922-cn.md)，核对 catalog/async_copy.py、catalog/tma.py、contextual_cta.py::_WorkConditions、cta_execution.py 的根收集，以及 census 对 `_WorkConditions` 的复用。

当前目录确实已经把 no_implicit_async_commit_wait、emit_arrive、leader_scope_threads 登记为 `synchronization_attribute`，且分别验证布尔字面量、正的 warp 倍数字面量。它们不是搬运元素数或字节数；leader_scope_threads 控制提交/选举参与域，也不能因此把 tile 搬运量再乘参与线程数。

批准只做两处角色消费一致性修正：

- `_WorkConditions` 将该已登记 role 与 synchronization 同类排除，不当成未知 Work 参数，也不解释为数量。
- `cta_execution` 将该 role 的表达式根送入既有 synchronization 检查，保留缺来源、状态及 block 依赖检查；不再进入 Work roots。

未知 role 继续拒绝。extent、访问 shape、predicate 等真实 Work 根不受影响。catalog 取值验证、transfer selection 和同步状态机不改变；尤其属性导致的显式 commit/wait、arrival 和 leader 域仍须证明。semantic payload 保留，属性变化继续改变来源身份，不能把排除数量分析变成删除语义记录。

最小测试应验证合法静态属性加入后 census 计数/数量相同而 semantic/census 身份变化；未知 role 拒绝；同步属性的 block-dependent 根由同步检查拒绝。目录目前只生成字面量，表达式根反例是在检查消费者边界，不能据此宣称开放新的动态属性语法。

真实 general-prefill 的后续失败或终态另记。本次仅设计审阅，未修改产品；实施后独立代码审阅。
